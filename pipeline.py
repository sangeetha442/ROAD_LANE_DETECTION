"""Shared incremental processing used by the web app and command line."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol
from uuid import uuid4

import cv2
import numpy as np

from lane_detector.config import AppConfig
from lane_detector.media import H264Writer, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, VideoReader, read_image, write_image
from lane_detector.rendering import render_lanes
from lane_detector.temporal.quality import assess_lane
from lane_detector.temporal.tracking import VideoRefiner
from lane_detector.types import Lane


class Detector(Protocol):
    device: str

    def predict(self, frame: np.ndarray) -> list[Lane]: ...


@dataclass(frozen=True)
class ProcessingResult:
    output_path: Path
    records_path: Path
    summary_path: Path
    summary: dict


class SceneCutDetector:
    """A lightweight appearance-change heuristic; not a learned cut detector."""

    def __init__(self, threshold: float = 0.45) -> None:
        self.threshold = threshold
        self._previous: np.ndarray | None = None
        self._shape: tuple[int, ...] | None = None

    def update(self, frame: np.ndarray) -> bool:
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54))
        previous, shape = self._previous, self._shape
        self._previous, self._shape = small, frame.shape
        if previous is None:
            return False
        if shape != frame.shape:
            return True
        mean_change = float(np.mean(np.abs(small.astype(float) - previous.astype(float))) / 255)
        histograms = []
        for image in (small, previous):
            histogram = cv2.calcHist([image], [0], None, [32], [0, 256])
            histograms.append(cv2.normalize(histogram, histogram, norm_type=cv2.NORM_L1))
        histogram_change = cv2.compareHist(histograms[0], histograms[1], cv2.HISTCMP_BHATTACHARYYA)
        return mean_change >= self.threshold or (mean_change > 0.08 and histogram_change >= self.threshold)


def _new_run_directory(output_dir: str | Path, stem: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_dir = Path(output_dir) / f"{stem}_{timestamp}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def process_media(
    input_path: str | Path,
    output_dir: str | Path,
    detector: Detector,
    config: AppConfig | None = None,
    mode: str = "adaptive",
    progress: Callable[[int, int], None] | None = None,
) -> ProcessingResult:
    """Process one file with fresh temporal state, saving reusable raw detections.

    Processing FPS excludes checkpoint loading but includes decoding, inference,
    refinement, rendering, and output encoding. Source FPS is a separate value.
    """
    if mode not in {"raw", "fixed", "adaptive"}:
        raise ValueError("Mode must be raw, fixed, or adaptive.")
    config = config or AppConfig()
    backend = str(getattr(detector, "backend_name", config.model.backend))
    prediction_unit = str(getattr(detector, "prediction_unit", "lanes"))
    input_profile = "full_image" if backend == "yolopv2" else config.model.input_profile
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    suffix = input_path.suffix.lower()
    is_image = suffix in IMAGE_EXTENSIONS
    if not is_image and suffix not in VIDEO_EXTENSIONS:
        raise ValueError("Unsupported media extension. Use PNG/JPEG/WebP or MP4/AVI/MOV/MKV/WebM.")
    # Decode before creating outputs so a malformed image leaves no empty run.
    image = read_image(input_path) if is_image else None
    run_dir = _new_run_directory(output_dir, input_path.stem)
    output_path = run_dir / ("annotated.png" if is_image else "annotated.mp4")
    records_path, summary_path = run_dir / "records.jsonl", run_dir / "summary.json"
    timings_path = run_dir / "timings.csv"
    refiner = VideoRefiner(config.temporal, mode=mode)
    scene_detector = SceneCutDetector(config.temporal.scene_cut_threshold)
    inference_seconds = 0.0
    frame_count = observed_count = estimated_count = empty_count = cut_count = rejected_count = 0
    width = height = 0
    last_timestamp = 0.0
    source_fps: float | None = None
    notes = [
        "Reliability is a heuristic, not a probability of correctness.",
        "No detection accuracy is reported without labeled ground truth.",
        "Processing FPS excludes checkpoint loading.",
    ]
    started = perf_counter()

    def process_frame(index: int, timestamp: float, frame: np.ndarray, records, timings) -> np.ndarray:
        nonlocal inference_seconds, frame_count, observed_count, estimated_count, empty_count
        nonlocal width, height, last_timestamp, cut_count, rejected_count
        height, width = frame.shape[:2]
        scene_cut = scene_detector.update(frame)
        if scene_cut:
            refiner.reset()
            cut_count += 1
        inference_started = perf_counter()
        raw_lanes = detector.predict(frame)
        inference_ms = (perf_counter() - inference_started) * 1000
        inference_seconds += inference_ms / 1000
        raw_records = [lane.to_dict() for lane in raw_lanes]
        rejected_lanes = []
        if mode == "adaptive":
            for lane_index, lane in enumerate(raw_lanes):
                assessment = assess_lane(lane, config.temporal)
                if not assessment.accepted:
                    rejected_lanes.append({"lane_index": lane_index, **assessment.to_dict()})
        # The refiner owns quality filtering. Preserve raw model outputs for replay.
        lanes = refiner.update(raw_lanes, timestamp)
        observed = sum(lane.status != "estimated" for lane in lanes)
        estimated = len(lanes) - observed
        record = {
            "frame_index": index, "timestamp": timestamp, "width": width, "height": height,
            "scene_cut": scene_cut, "raw_lanes": raw_records,
            "lanes": [lane.to_dict() for lane in lanes], "inference_ms": inference_ms,
            "backend": backend, "prediction_unit": prediction_unit, "input_profile": input_profile,
            "rejected_lane_count": len(rejected_lanes), "rejected_lanes": rejected_lanes,
        }
        records.write(json.dumps(record, allow_nan=False) + "\n")
        timings.writerow([index, timestamp, inference_ms, len(raw_lanes), observed, estimated, int(scene_cut), len(rejected_lanes)])
        frame_count += 1
        observed_count += observed
        estimated_count += estimated
        empty_count += int(not lanes)
        rejected_count += len(rejected_lanes)
        last_timestamp = timestamp
        return render_lanes(frame, lanes, min_reliability=config.temporal.min_reliability)

    try:
        with records_path.open("w", encoding="utf-8") as records, timings_path.open("w", newline="", encoding="utf-8") as timing_file:
            timings = csv.writer(timing_file)
            timings.writerow(["frame_index", "timestamp", "inference_ms", "raw_lane_count", "observed_lane_count", "estimated_lane_count", "scene_cut", "rejected_lane_count"])
            if image is not None:
                write_image(output_path, process_frame(0, 0.0, image, records, timings))
                if progress:
                    progress(1, 1)
            else:
                with VideoReader(input_path) as reader:
                    source_fps = reader.fps
                    if reader.fps_is_fallback:
                        notes.append("Source FPS was missing or invalid; export and fallback timestamps use 30 FPS.")
                    iterator = iter(reader)
                    first_index, first_timestamp, first_frame = next(iterator)
                    first_height, first_width = first_frame.shape[:2]
                    with H264Writer(output_path, first_width, first_height, reader.fps) as writer:
                        writer.write(process_frame(first_index, first_timestamp, first_frame, records, timings))
                        if progress:
                            progress(1, reader.frame_count)
                        for index, timestamp, frame in iterator:
                            writer.write(process_frame(index, timestamp, frame, records, timings))
                            if progress:
                                progress(index + 1, reader.frame_count)
                        if reader.ended_before_reported_count:
                            notes.append(
                                f"Decoded {reader.decoded_frame_count} frames although the container reported "
                                f"{reader.frame_count}. The source may be truncated or its metadata inaccurate; "
                                "the output contains only the decoded frames."
                            )
                        if writer.pixel_format == "yuv444p":
                            notes.append("Odd input dimensions were preserved using H.264 4:4:4; some browsers may require downloading the video.")
                    notes.append("Export is constant-frame-rate H.264 video without audio; tracking expiry uses source media timestamps.")
        elapsed = perf_counter() - started
        if rejected_count:
            notes.append(
                f"Adaptive quality checks rejected {rejected_count} raw lane observations. "
                "The original predictions and rejection reasons remain in records.jsonl."
            )
        if mode == "adaptive" and observed_count == 0:
            notes.append(
                "No reliable lane observations were accepted. Check the camera viewpoint and input profile, "
                "and inspect the raw predictions before using the result."
            )
        if empty_count:
            notes.append(f"No lane overlay was emitted in {empty_count} frames because no usable observed or retained lanes were available.")
        summary = {
            "media_type": "image" if is_image else "video", "mode": mode,
            "backend": backend, "prediction_unit": prediction_unit, "input_profile": input_profile,
            "frame_count": frame_count, "source_fps": source_fps, "width": width, "height": height,
            "duration_seconds": last_timestamp + (1 / source_fps if source_fps else 0),
            "elapsed_seconds": elapsed, "inference_seconds": inference_seconds,
            "inference_fps": frame_count / inference_seconds if inference_seconds > 0 else 0.0,
            "processing_fps": frame_count / elapsed if elapsed > 0 else 0.0,
            "observed_lane_count": observed_count, "estimated_lane_count": estimated_count,
            "empty_frame_count": empty_count, "scene_cut_count": cut_count,
            "rejected_lane_count": rejected_count,
            "device": str(getattr(detector, "device", "unknown")),
            "input_path": str(input_path.resolve()), "output_path": str(output_path.resolve()),
            "records_path": str(records_path.resolve()), "timings_path": str(timings_path.resolve()),
            "notes": notes,
        }
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        return ProcessingResult(output_path, records_path, summary_path, summary)
    except Exception:
        # Only files created inside this unique job are removed; never user inputs.
        for path in (output_path, records_path, summary_path, timings_path):
            path.unlink(missing_ok=True)
        run_dir.rmdir()
        raise
