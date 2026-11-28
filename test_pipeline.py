"""Pipeline behavior tests use explicit test doubles, never production fallback models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lane_detector.cli import build_parser, main
from lane_detector.config import AppConfig, ModelConfig
from lane_detector.evaluation.comparison import compare_records
from lane_detector.media import H264Writer, VideoReader, read_image, write_image
from lane_detector.pipeline import ProcessingResult, SceneCutDetector, process_media
from lane_detector.types import Lane


def lane(x: float = 0.7) -> Lane:
    rows = np.linspace(0.45, 0.98, 24)
    return Lane(np.column_stack((np.full_like(rows, x), rows)), model_score=0.95, sharpness=0.9)


def implausible_lane() -> Lane:
    """A high-score but geometrically oscillatory raw prediction."""
    rows = np.linspace(0.45, 0.98, 24)
    columns = np.where(np.arange(len(rows)) % 2, 0.25, 0.75)
    return Lane(np.column_stack((columns, rows)), model_score=0.95, sharpness=0.9)


class ScriptedDetector:
    """An explicit test fixture that supplies deterministic lane observations."""

    device = "test-fixture"

    def __init__(self, observations: list[list[Lane]]) -> None:
        self.observations = iter(observations)

    def predict(self, frame: np.ndarray) -> list[Lane]:
        return [item.clone() for item in next(self.observations)]


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_image_outputs_have_original_size_and_raw_records(tmp_path: Path) -> None:
    input_path = tmp_path / "road_道路.png"
    image = np.full((180, 320, 3), 70, np.uint8)
    write_image(input_path, image)
    progress = []
    result = process_media(input_path, tmp_path / "results", ScriptedDetector([[lane()]]), progress=lambda a, b: progress.append((a, b)))
    assert read_image(result.output_path).shape == image.shape
    assert not np.array_equal(read_image(result.output_path), image)
    records = read_records(result.records_path)
    assert len(records) == 1
    assert records[0]["raw_lanes"][0]["status"] == "observed"
    assert records[0]["lanes"][0]["status"] == "observed"
    assert records[0]["backend"] == result.summary["backend"] == "ufldv2"
    assert records[0]["prediction_unit"] == result.summary["prediction_unit"] == "lanes"
    assert result.summary["frame_count"] == 1
    assert result.summary["estimated_lane_count"] == 0
    assert result.summary["source_fps"] is None
    assert result.summary["processing_fps"] > 0
    assert result.summary_path.is_file()
    assert (result.summary_path.parent / "timings.csv").is_file()
    assert progress == [(1, 1)]


def test_separate_jobs_do_not_share_tracker_state(tmp_path: Path) -> None:
    input_path = tmp_path / "image.png"
    write_image(input_path, np.zeros((100, 160, 3), np.uint8))
    detector = ScriptedDetector([[lane()], []])
    first = process_media(input_path, tmp_path / "results", detector)
    second = process_media(input_path, tmp_path / "results", detector)
    assert first.output_path != second.output_path
    assert read_records(second.records_path)[0]["lanes"] == []


def test_media_validation_and_job_cleanup(tmp_path: Path) -> None:
    detector = ScriptedDetector([])
    with pytest.raises(FileNotFoundError, match="Input file"):
        process_media(tmp_path / "missing.mp4", tmp_path / "results", detector)
    broken = tmp_path / "broken.png"
    broken.write_text("not an image")
    with pytest.raises(ValueError, match="decode"):
        process_media(broken, tmp_path / "results", detector)
    broken_video = tmp_path / "broken.mp4"
    broken_video.write_text("not a video")
    with pytest.raises(ValueError, match="open video"):
        process_media(broken_video, tmp_path / "results", detector)
    assert not list((tmp_path / "results").glob("*"))


def test_scene_reset_on_abrupt_change_and_resolution() -> None:
    detector = SceneCutDetector()
    dark = np.zeros((100, 160, 3), np.uint8)
    assert not detector.update(dark)
    assert not detector.update(dark.copy())
    assert detector.update(np.full_like(dark, 255))
    assert detector.update(np.zeros((120, 160, 3), np.uint8))


def test_video_pipeline_encodes_and_expires_missing_lanes(tmp_path: Path) -> None:
    input_path = tmp_path / "short.mp4"
    frame = np.full((180, 320, 3), 80, np.uint8)
    with H264Writer(input_path, 320, 180, 20) as writer:
        for _ in range(10):
            writer.write(frame)
    observations = [[lane()], [lane()], [], [], [], [], [], [], [lane()], [lane()]]
    result = process_media(input_path, tmp_path / "results", ScriptedDetector(observations))
    records = read_records(result.records_path)
    assert len(records) == 10
    assert any(item["status"] == "estimated" for item in records[3]["lanes"])
    assert records[7]["lanes"] == []  # last observation at .05 s; frame 7 is .35 s
    assert records[8]["lanes"][0]["status"] == "observed"
    with VideoReader(result.output_path) as reader:
        decoded = list(reader)
        assert reader.fps == pytest.approx(20)
    assert len(decoded) == 10
    assert decoded[0][2].shape == frame.shape
    assert result.summary["frame_count"] == 10
    assert result.summary["estimated_lane_count"] > 0
    assert result.summary["source_fps"] == pytest.approx(20)
    assert result.summary["duration_seconds"] == pytest.approx(0.5, abs=0.02)


def test_comparison_replays_same_raw_data_and_respects_scene_cut(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    original = []
    for index, (observations, cut) in enumerate([([lane(.70)], False), ([lane(.71)], False), ([], True), ([], False)]):
        original.append({"frame_index": index, "timestamp": index / 30, "width": 320, "height": 180,
                         "scene_cut": cut, "raw_lanes": [item.to_dict() for item in observations], "lanes": [], "inference_ms": 10.0})
    records_path.write_text("".join(json.dumps(item) + "\n" for item in original), encoding="utf-8")
    report = compare_records(records_path, tmp_path / "comparison", AppConfig())
    assert set(report["modes"]) == {"raw", "fixed", "adaptive"}
    assert report["backends"] == report["prediction_units"] == report["input_profiles"] == ["unknown"]
    for mode, path in report["records_paths"].items():
        replayed = read_records(Path(path))
        assert [item["raw_lanes"] for item in replayed] == [item["raw_lanes"] for item in original]
        assert replayed[2]["lanes"] == []
        assert replayed[0]["backend"] == replayed[0]["prediction_unit"] == "unknown"
        assert report["modes"][mode]["frame_count"] == 4
    assert Path(report["summary_path"]).is_file()
    assert Path(report["csv_path"]).is_file()
    assert "accuracy" in " ".join(report["notes"])


def test_comparison_rejects_malformed_records_without_partial_exports(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    records_path.write_text('{"timestamp": 0}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        compare_records(records_path, tmp_path / "comparison")
    assert not list((tmp_path / "comparison").glob("*.jsonl"))


@pytest.mark.parametrize("filename", ["raw.jsonl", "fixed.jsonl", "adaptive.jsonl", "comparison.json", "comparison.csv"])
def test_comparison_never_overwrites_its_input(tmp_path: Path, filename: str) -> None:
    source = tmp_path / filename
    contents = "input must remain intact\n"
    source.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite the input"):
        compare_records(source, tmp_path)
    assert source.read_text(encoding="utf-8") == contents


def test_cli_parser_supports_processing_and_cached_comparison() -> None:
    parser = build_parser()
    processing = parser.parse_args(["process", "road.mp4", "--mode", "raw", "--device", "cpu"])
    assert processing.mode == "raw"
    comparison = parser.parse_args(["compare", "records.jsonl"])
    assert comparison.records == Path("records.jsonl")


@pytest.mark.parametrize("profile", ["dashcam", "full_road"])
def test_cli_parser_supports_input_profiles(profile: str) -> None:
    processing = build_parser().parse_args(["process", "road.png", "--input-profile", profile])
    assert processing.input_profile == profile


@pytest.mark.parametrize("mode", ["raw", "fixed", "adaptive"])
def test_adaptive_rejects_bad_curves_without_changing_cached_raw_predictions(tmp_path: Path, mode: str) -> None:
    input_path = tmp_path / "road.png"
    image = np.full((180, 320, 3), 70, np.uint8)
    write_image(input_path, image)
    bad = implausible_lane()
    config = AppConfig(model=ModelConfig(input_profile="full_road"))
    result = process_media(input_path, tmp_path / "results", ScriptedDetector([[bad]]), config=config, mode=mode)
    record = read_records(result.records_path)[0]
    assert record["raw_lanes"] == [bad.to_dict()]
    assert record["input_profile"] == result.summary["input_profile"] == "full_road"
    if mode == "adaptive":
        assert record["lanes"] == []
        assert record["rejected_lane_count"] == result.summary["rejected_lane_count"] == 1
        assert record["rejected_lanes"][0]["lane_index"] == 0
        assert record["rejected_lanes"][0]["reasons"]
        assert "curve_ratio" in record["rejected_lanes"][0]["metrics"]
        assert result.summary["empty_frame_count"] == 1
        assert np.array_equal(read_image(result.output_path), image)
        assert any("No reliable lane" in note for note in result.summary["notes"])
    else:
        assert record["lanes"]
        assert record["rejected_lane_count"] == result.summary["rejected_lane_count"] == 0
        assert record["rejected_lanes"] == []


def test_replay_recalculates_rejections_and_preserves_cached_input_profile(tmp_path: Path) -> None:
    records_path = tmp_path / "records.jsonl"
    bad = implausible_lane()
    source = {"frame_index": 0, "timestamp": 0.0, "width": 320, "height": 180,
              "scene_cut": False, "raw_lanes": [bad.to_dict()], "lanes": [], "inference_ms": 10.0,
              "input_profile": "full_road", "rejected_lane_count": 99, "rejected_lanes": [{"outdated": True}]}
    records_path.write_text(json.dumps(source) + "\n", encoding="utf-8")
    # Replay configuration uses dashcam, but preprocessing was already performed
    # with full_road. Metadata must describe the cached inference, not this config.
    report = compare_records(records_path, tmp_path / "comparison", AppConfig())
    assert report["input_profiles"] == ["full_road"]
    for mode, path in report["records_paths"].items():
        replay = read_records(Path(path))[0]
        assert replay["raw_lanes"] == source["raw_lanes"]
        assert replay["input_profile"] == "full_road"
        expected = 1 if mode == "adaptive" else 0
        assert replay["rejected_lane_count"] == report["modes"][mode]["rejected_lane_count"] == expected
        if mode == "adaptive":
            assert replay["lanes"] == []
            assert replay["rejected_lanes"][0]["lane_index"] == 0
        else:
            assert replay["lanes"]
            assert replay["rejected_lanes"] == []


def test_processing_and_replay_preserve_actual_detector_backend_metadata(tmp_path: Path) -> None:
    class SegmentationDetector(ScriptedDetector):
        backend_name = "yolopv2"
        prediction_unit = "lane marking segments"

    input_path = tmp_path / "road.png"
    write_image(input_path, np.full((180, 320, 3), 70, np.uint8))
    # Metadata must describe the actual injected detector, even if the caller's
    # configuration still carries UFLD-specific defaults.
    config = AppConfig(model=ModelConfig(input_profile="full_road"))
    result = process_media(input_path, tmp_path / "results", SegmentationDetector([[lane()]]), config=config)
    record = read_records(result.records_path)[0]
    for metadata in (record, result.summary):
        assert metadata["backend"] == "yolopv2"
        assert metadata["prediction_unit"] == "lane marking segments"
        assert metadata["input_profile"] == "full_image"
    report = compare_records(result.records_path, tmp_path / "comparison", config)
    assert report["backends"] == ["yolopv2"]
    assert report["prediction_units"] == ["lane marking segments"]
    assert report["input_profiles"] == ["full_image"]
    for path in report["records_paths"].values():
        replay = read_records(Path(path))[0]
        assert replay["backend"] == record["backend"]
        assert replay["prediction_unit"] == record["prediction_unit"]
        assert replay["input_profile"] == record["input_profile"]


@pytest.mark.parametrize(
    "configured_backend,configured_weights,arguments,expected_backend,expected_weights",
    [
        ("ufldv2", "weights/custom-ufld.pth", [], "ufldv2", "weights/custom-ufld.pth"),
        ("ufldv2", "weights/custom-ufld.pth", ["--backend", "ufldv2"], "ufldv2", "weights/custom-ufld.pth"),
        ("ufldv2", "weights/custom-ufld.pth", ["--backend", "yolopv2"], "yolopv2", "weights/yolopv2.pt"),
        ("yolopv2", "weights/custom-yolop.pt", ["--backend", "ufldv2"], "ufldv2", "weights/culane_res18.pth"),
        ("yolopv2", "weights/custom-yolop.pt", ["--backend", "yolopv2"], "yolopv2", "weights/custom-yolop.pt"),
        ("ufldv2", "weights/custom-ufld.pth", ["--backend", "yolopv2", "--weights", "explicit.pt"], "yolopv2", "explicit.pt"),
        ("yolopv2", "weights/custom-yolop.pt", ["--weights", "explicit.pt"], "yolopv2", "explicit.pt"),
    ],
)
def test_cli_selects_backend_checkpoint_without_overriding_explicit_weights(
    monkeypatch: pytest.MonkeyPatch,
    configured_backend: str,
    configured_weights: str,
    arguments: list[str],
    expected_backend: str,
    expected_weights: str,
) -> None:
    import lane_detector.config as config_module
    import lane_detector.models.factory as factory_module
    import lane_detector.pipeline as pipeline_module

    configuration = AppConfig(model=ModelConfig(backend=configured_backend, weights=configured_weights))
    monkeypatch.setattr(config_module, "load_config", lambda path: configuration)
    selected = []

    def fake_factory(settings: ModelConfig) -> ScriptedDetector:
        selected.append(settings)
        return ScriptedDetector([])

    monkeypatch.setattr(factory_module, "create_detector", fake_factory)
    monkeypatch.setattr(
        pipeline_module, "process_media",
        lambda *args, **kwargs: ProcessingResult(Path("annotated.png"), Path("records.jsonl"), Path("summary.json"), {}),
    )
    assert main(["process", "unused.png", *arguments]) == 0
    assert len(selected) == 1
    assert selected[0].backend == expected_backend
    assert selected[0].weights == expected_weights


def test_cli_rejects_explicit_ufld_input_profile_for_yolopv2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["process", "unused.png", "--backend", "yolopv2", "--input-profile", "full_road"]) == 1
    assert "applies only to the ufldv2 backend" in capsys.readouterr().err
