"""Interface checks with explicit UI fixtures; no detector is loaded."""

from collections.abc import Generator
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from lane_detector.config import AppConfig, ModelConfig
from lane_detector.pipeline import ProcessingResult


APP = Path(__file__).resolve().parents[1] / "app.py"
YOLOP_LABEL = "YOLOPv2 — road-photo segmentation"
UFLD_LABEL = "UFLD v2 — dashcam lanes"


def test_app_starts_without_loading_a_checkpoint():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not app.exception
    assert any(title.value == "Road lane detection" for title in app.title)
    assert app.button(key="process").disabled
    assert len(app.metric) == 0  # No invented results before processing.
    assert app.radio(key="backend").value == YOLOP_LABEL
    assert not any(widget.key == "input_profile" for widget in app.radio)


def test_missing_weights_show_setup_and_disable_processing():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.text_input(key="weights_yolopv2").set_value("weights/definitely_missing_checkpoint.pth").run()
    assert not app.exception
    assert app.button(key="process").disabled
    assert any("Checkpoint not found" in message.value for message in app.info)
    assert any("download_weights.py" in code.value for code in app.code)
    assert any("--backend yolopv2" in code.value for code in app.code)


def test_method_changes_preserve_an_usable_empty_workspace():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.radio(key="method").set_value("Original detector").run()
    assert not app.exception
    assert app.slider(key="gap").disabled
    app.radio(key="method").set_value("Adaptive refinement").run()
    assert not app.exception
    assert not app.slider(key="gap").disabled


def test_experimental_input_framing_is_explicit():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.radio(key="backend").set_value(UFLD_LABEL).run()
    assert app.radio(key="input_profile").value == "Dashcam"
    app.radio(key="input_profile").set_value("Full road image (experimental)").run()
    assert not app.exception
    assert any("It can still fail" in caption.value for caption in app.caption)


def test_backends_keep_separate_checkpoint_paths():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    assert app.text_input(key="weights_yolopv2").value == "weights/yolopv2.pt"
    app.text_input(key="weights_yolopv2").set_value("weights/custom_road_segmentation.pt").run()
    app.radio(key="backend").set_value(UFLD_LABEL).run()
    assert not app.exception
    assert app.text_input(key="weights_ufldv2").value == "weights/culane_res18.pth"
    app.text_input(key="weights_ufldv2").set_value("weights/custom_ufld.pth").run()
    app.radio(key="backend").set_value(YOLOP_LABEL).run()
    assert not app.exception
    assert app.text_input(key="weights_yolopv2").value == "weights/custom_road_segmentation.pt"
    app.radio(key="backend").set_value(UFLD_LABEL).run()
    assert app.text_input(key="weights_ufldv2").value == "weights/custom_ufld.pth"


@contextmanager
def completed_job(backend: str, *, cached_prediction: bool = False) -> Generator[dict, None, None]:
    """Provide a completed-job UI fixture, optionally with explicit test cache data."""
    directory = APP.parent / "outputs" / "ui-test-fixtures" / uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / "source.png"
    overlay = directory / "annotated.png"
    records = directory / "records.jsonl"
    summary_file = directory / "summary.json"
    timings = directory / "timings.csv"
    created = [source, overlay, records, summary_file, timings]
    try:
        Image.new("RGB", (32, 24), color=(90, 90, 90)).save(source)
        Image.new("RGB", (32, 24), color=(95, 110, 100)).save(overlay)
        if cached_prediction:
            # This cache is a deterministic test fixture, not detector output.
            observation = {
                "points": [[0.7, 0.45], [0.7, 0.7], [0.7, 0.95]],
                "model_score": 0.95, "sharpness": 0.9, "reliability": 0.9,
                "track_id": None, "status": "observed",
            }
            record = {
                "frame_index": 0, "timestamp": 0.0, "width": 32, "height": 24,
                "raw_lanes": [observation], "lanes": [observation], "scene_cut": False,
                "inference_ms": 1.0, "backend": backend,
                "input_profile": "full_image" if backend == "yolopv2" else "dashcam",
                "prediction_unit": "lane marking segments" if backend == "yolopv2" else "lanes",
            }
            records.write_text(json.dumps(record) + "\n", encoding="utf-8")
        else:
            records.write_text("", encoding="utf-8")
        timings.write_text("frame_index,inference_ms\n0,1.0\n", encoding="utf-8")
        summary = {
            "media_type": "image", "mode": "adaptive", "backend": backend,
            "input_profile": "full_image" if backend == "yolopv2" else "dashcam",
            "prediction_unit": "lane_marking_segments" if backend == "yolopv2" else "lane_instances",
            "device": "cpu", "frame_count": 1, "processing_fps": 1.0,
            "observed_lane_count": int(cached_prediction), "estimated_lane_count": 0,
            "rejected_lane_count": 0 if cached_prediction else 2, "scene_cut_count": 0,
            "timings_path": str(timings), "notes": [],
        }
        summary_file.write_text(json.dumps(summary), encoding="utf-8")
        result = ProcessingResult(overlay, records, summary_file, summary)
        yield {
            "result": result, "name": "road.png", "mode": "adaptive",
            "config": AppConfig(model=ModelConfig(backend=backend)), "directory": str(directory),
            "input_path": str(source), "media_type": "image",
        }
    finally:
        # Only individually remove the files this fixture created in its unique directory.
        comparison_dir = directory / "comparison"
        if comparison_dir.is_dir():
            for name in ("raw.jsonl", "fixed.jsonl", "adaptive.jsonl", "comparison.json", "comparison.csv"):
                (comparison_dir / name).unlink(missing_ok=True)
            comparison_dir.rmdir()
        for path in created:
            path.unlink(missing_ok=True)
        directory.rmdir()


@pytest.mark.parametrize("backend", ["ufldv2", "yolopv2"])
def test_completed_result_explains_rejected_and_missing_lanes(backend):
    """Render completed-job state and preserve its captured model settings."""
    with completed_job(backend) as job:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["last_job"] = job
        app.session_state["results_view"] = "Exports"
        app.run()
        assert not app.exception
        assert any("No reliable lanes detected" in warning.value for warning in app.warning)
        assert any("Rejected predictions: 2" in info.value for info in app.info)
        assert app.download_button(key="timings_download")
        assert app.download_button(key="result_download")
        if backend == "ufldv2":
            app.radio(key="backend").set_value(UFLD_LABEL).run()
            app.radio(key="input_profile").set_value("Full road image (experimental)").run()
            assert not app.exception
            assert any(
                "road.png" in caption.value and "dashcam" in caption.value
                for caption in app.caption
            )
            app.radio(key="backend").set_value(YOLOP_LABEL).run()
            assert any(
                "road.png" in caption.value and "UFLD v2" in caption.value
                for caption in app.caption
            )
        else:
            app.radio(key="backend").set_value(UFLD_LABEL).run()
            assert any(
                "road.png" in caption.value and "YOLOPv2" in caption.value
                and "full image" in caption.value for caption in app.caption
            )
        app.radio(key="method").set_value("Original detector").run()
        assert not app.exception
        assert any("No reliable lanes detected" in warning.value for warning in app.warning)


def test_uploaded_image_previews_before_any_model_is_constructed(monkeypatch: pytest.MonkeyPatch):
    import lane_detector.models.factory as factory

    def unexpected_detector_construction(*args, **kwargs):
        pytest.fail("Selecting an input must not construct a detector before Detect lanes is clicked.")

    monkeypatch.setattr(factory, "create_detector", unexpected_detector_construction)
    png = BytesIO()
    Image.new("RGB", (40, 30), color=(90, 110, 95)).save(png, format="PNG")
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    checkpoint_value = app.text_input(key="weights_yolopv2").value
    assert checkpoint_value is not None
    checkpoint = Path(checkpoint_value).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = APP.parent / checkpoint
    checkpoint_ready = checkpoint.is_file() and checkpoint.stat().st_size > 0
    app.file_uploader(key="road_file").upload("selected-road.png", png.getvalue(), "image/png").run()
    assert not app.exception
    assert len(app.image) == 1
    assert len(app.metric) == 0
    assert app.session_state.get("last_job") is None
    assert app.button(key="process").disabled == (not checkpoint_ready)
    assert any("selected-road.png" in caption.value for caption in app.caption)
    app.text_input(key="weights_yolopv2").set_value("weights/definitely_missing_checkpoint.pth").run()
    assert not app.exception
    assert len(app.image) == 1
    assert app.button(key="process").disabled


@pytest.mark.parametrize("backend", ["ufldv2", "yolopv2"])
def test_result_preview_layout_and_lazy_export_navigation(backend):
    with completed_job(backend) as job:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["last_job"] = job
        app.run()
        assert not app.exception
        assert app.segmented_control(key="preview_mode").value == "Side by side"
        assert len(app.image) == 2
        originals = [image.value for image in app.image]
        assert app.download_button(key="result_download")
        assert not any(button.key == "timings_download" for button in app.download_button)
        unit_label = "Observed segments" if backend == "yolopv2" else "Observed lane instances"
        assert any(metric.label == unit_label for metric in app.metric)

        app.segmented_control(key="preview_mode").set_value("Overlay only").run()
        assert not app.exception
        assert len(app.image) == 1
        assert app.image[0].value == originals[1]
        app.segmented_control(key="preview_mode").set_value("Original only").run()
        assert not app.exception
        assert len(app.image) == 1
        assert app.image[0].value == originals[0]

        app.session_state["results_view"] = "Exports"
        app.run()
        assert not app.exception
        for key in ("result_download", "records_download", "summary_download", "timings_download"):
            assert app.download_button(key=key)
        assert not any(widget.key == "preview_mode" for widget in app.segmented_control)
        assert len(app.image) == 0
        app.session_state["results_view"] = "Overview"
        app.run()
        assert not app.exception
        assert app.segmented_control(key="preview_mode").value == "Original only"
        assert len(app.image) == 1
        assert app.image[0].value == originals[0]


def test_comparison_tab_replays_cached_records_without_loading_detector(monkeypatch: pytest.MonkeyPatch):
    import lane_detector.models.factory as factory

    def unexpected_detector_construction(*args, **kwargs):
        pytest.fail("A cached method comparison must not construct a detector.")

    monkeypatch.setattr(factory, "create_detector", unexpected_detector_construction)
    with completed_job("yolopv2", cached_prediction=True) as job:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["last_job"] = job
        app.session_state["results_view"] = "Compare methods"
        app.run()
        assert not app.exception
        assert len(app.dataframe) == 0
        app.button(key="compare").click().run()
        assert not app.exception
        assert not app.error
        assert len(app.dataframe) == 1
        assert set(app.dataframe[0].value["Method"]) == {
            "Original detector", "Fixed smoothing", "Adaptive refinement",
        }
        report = app.session_state["comparison"]
        assert set(report["modes"]) == {"raw", "fixed", "adaptive"}
        assert report["backends"] == ["yolopv2"]
        assert app.download_button(key="comparison_csv")
        assert app.download_button(key="comparison_json")
        app.session_state["results_view"] = "Overview"
        app.run()
        assert not app.exception
        assert len(app.dataframe) == 0
        assert len(app.image) == 2
        assert app.session_state["comparison"]["summary_path"] == report["summary_path"]
