"""File-based image/video I/O, including browser-compatible H.264 export."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})


def read_image(path: str | Path) -> np.ndarray:
    """Read a BGR image; fromfile also supports Unicode filenames on Windows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {path}")
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError(f"Cannot decode image: {path}. Try a valid PNG or JPEG.")
    return frame


def write_image(path: str | Path, frame: np.ndarray) -> None:
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".png", frame)
    if not ok:
        raise RuntimeError(f"Cannot encode output image: {path}")
    path.write_bytes(encoded.tobytes())


class VideoReader:
    """Incremental decoding with monotonic media timestamps, never wall time."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Input video does not exist: {self.path}")
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"Cannot open video: {self.path}. The file or codec may be unsupported.")
        raw_fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.fps_is_fallback = not (math.isfinite(raw_fps) and raw_fps > 0)
        self.fps = 30.0 if self.fps_is_fallback else raw_fps
        raw_count = float(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = max(0, int(raw_count)) if math.isfinite(raw_count) else 0
        self.decoded_frame_count = 0
        self.ended_before_reported_count = False

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.capture.release()

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        index, previous = 0, -1.0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            milliseconds = float(self.capture.get(cv2.CAP_PROP_POS_MSEC))
            timestamp = milliseconds / 1000.0
            if not math.isfinite(timestamp) or timestamp <= previous or timestamp < 0:
                timestamp = max(index / self.fps, previous + 1 / self.fps)
            if index == 0:
                timestamp = 0.0
            previous = timestamp
            self.decoded_frame_count = index + 1
            yield index, timestamp, frame
            index += 1
        self.ended_before_reported_count = 0 < index < self.frame_count
        if index == 0:
            raise ValueError(f"Video contains no decodable frames: {self.path}")


class H264Writer:
    """Stream BGR frames to bundled FFmpeg and check its exit status."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float) -> None:
        import imageio_ffmpeg

        self.path = Path(path)
        self.size = (width, height)
        self._closed = False
        self._error = tempfile.TemporaryFile()
        # 4:2:0 requires even dimensions. Preserve odd-sized inputs with 4:4:4.
        self.pixel_format = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", self.pixel_format, "-movflags", "+faststart", str(self.path),
        ]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._error,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            self._error.close()
            raise RuntimeError("Cannot start FFmpeg. Reinstall imageio-ffmpeg.") from exc

    def __enter__(self) -> H264Writer:
        return self

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Video writer is already closed.")
        if frame.shape != (self.size[1], self.size[0], 3) or frame.dtype != np.uint8:
            raise ValueError("Video dimensions changed. Split the source into clips with a constant resolution.")
        try:
            assert self._process.stdin is not None
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            try:
                self.close()
            except RuntimeError as encoder_exc:
                raise encoder_exc from exc
            raise RuntimeError("FFmpeg stopped accepting video frames.") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._process.stdin is not None:
                try:
                    self._process.stdin.close()
                except OSError:
                    pass
            try:
                code = self._process.wait(timeout=30)
            except subprocess.TimeoutExpired as exc:
                self._process.kill()
                self._process.wait(timeout=5)
                raise RuntimeError("FFmpeg did not finish writing the video within 30 seconds.") from exc
            self._error.seek(0)
            detail = self._error.read().decode("utf-8", errors="replace").strip()
            if code:
                raise RuntimeError(f"H.264 video encoding failed: {detail or f'FFmpeg exit code {code}'}")
        finally:
            self._error.close()

    def __exit__(self, exc_type: object, *_: object) -> None:
        try:
            self.close()
        except RuntimeError:
            if exc_type is None:
                raise
