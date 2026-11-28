"""Draw observed and estimated lanes without altering model inputs."""

from __future__ import annotations

import cv2
import numpy as np

from lane_detector.types import Lane

OBSERVED_COLOR = (180, 215, 20)  # OpenCV BGR: teal
ESTIMATED_COLOR = (0, 185, 255)  # amber
LOW_RELIABILITY_COLOR = (160, 160, 160)


def _dashed_polyline(frame: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    """Maintain a continuous dash phase across the whole piecewise curve."""
    distance = 0.0
    dash, period = 12.0, 20.0
    for start, end in zip(points[:-1], points[1:]):
        delta = end.astype(float) - start
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            continue
        position = 0.0
        while position < length:
            phase = distance % period
            step = min(length - position, (dash if phase < dash else period) - phase)
            if step < 1e-6:
                step = min(length - position, 1e-3)
            if phase < dash:
                a = np.rint(start + delta * (position / length)).astype(int)
                b = np.rint(start + delta * ((position + step) / length)).astype(int)
                cv2.line(frame, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)
            position += step
            distance += step


def render_lanes(frame: np.ndarray, lanes: list[Lane], *, min_reliability: float = 0.2) -> np.ndarray:
    """Return a BGR copy. R is a heuristic reliability score, not accuracy."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, round(width / 320))
    for lane in lanes:
        points = np.asarray(lane.points)
        if len(points) < 2 or not np.isfinite(points).all():
            continue
        pixels = np.rint(np.clip(points, 0, 1) * (width - 1, height - 1)).astype(np.int32)
        estimated = lane.status == "estimated"
        color = ESTIMATED_COLOR if estimated else OBSERVED_COLOR
        if not estimated and lane.reliability < min_reliability:
            color = LOW_RELIABILITY_COLOR
        if estimated:
            _dashed_polyline(canvas, pixels, color, thickness)
        else:
            cv2.polylines(canvas, [pixels], False, color, thickness, cv2.LINE_AA)
        anchor = pixels[len(pixels) // 2]
        identity = f"L{lane.track_id}" if lane.track_id is not None else "Lane"
        label = f"{identity} R {lane.reliability:.2f}" + (" estimated" if estimated else "")
        scale = max(0.4, min(width / 1600, 0.65))
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x = max(0, min(int(anchor[0]) + 5, width - text_width - 8))
        y = max(text_height + 5, min(int(anchor[1]), height - baseline - 5))
        cv2.rectangle(canvas, (x, y - text_height - 4), (x + text_width + 6, y + baseline + 3), (20, 27, 32), -1)
        cv2.putText(canvas, label, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return canvas
