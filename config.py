"""Validated application settings; thresholds are experimental defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import tomllib


@dataclass(frozen=True)
class ModelConfig:
    weights: str = ""
    device: str = "auto"
    exist_threshold: float = 0.5
    input_profile: str = "dashcam"
    backend: str = "ufldv2"
    segmentation_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")
        _unit("exist_threshold", self.exist_threshold, positive=True)
        if self.backend not in {"ufldv2", "yolopv2"}:
            raise ValueError("backend must be ufldv2 or yolopv2.")
        if not self.weights:
            filename = "culane_res18.pth" if self.backend == "ufldv2" else "yolopv2.pt"
            object.__setattr__(self, "weights", f"weights/{filename}")
        _unit("segmentation_threshold", self.segmentation_threshold, positive=True)
        if self.input_profile not in {"dashcam", "full_road"}:
            raise ValueError("input_profile must be dashcam or full_road.")


@dataclass(frozen=True)
class TemporalConfig:
    max_gap_seconds: float = 0.25
    match_distance: float = 0.055
    min_overlap: float = 0.12
    fixed_alpha: float = 0.35
    min_alpha: float = 0.15
    max_alpha: float = 0.9
    min_reliability: float = 0.2
    scene_cut_threshold: float = 0.45
    reset_after_seconds: float = 0.75
    max_curve_ratio: float = 2.5
    max_short_step: float = 0.1

    def __post_init__(self) -> None:
        for name in ("max_gap_seconds", "reset_after_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        for name in ("match_distance", "min_overlap", "fixed_alpha", "min_alpha",
                     "max_alpha", "min_reliability", "scene_cut_threshold", "max_short_step"):
            _unit(name, getattr(self, name), positive=name in {"match_distance", "min_overlap", "max_short_step"})
        if not math.isfinite(self.max_curve_ratio) or self.max_curve_ratio < 1:
            raise ValueError("max_curve_ratio must be finite and at least 1.")
        if self.min_alpha > self.max_alpha:
            raise ValueError("min_alpha must not exceed max_alpha.")
        if self.reset_after_seconds < self.max_gap_seconds:
            raise ValueError("reset_after_seconds must be at least max_gap_seconds.")


def _unit(name: str, value: float, positive: bool = False) -> None:
    if not math.isfinite(value) or not (0 <= value <= 1) or (positive and value == 0):
        raise ValueError(f"{name} must be {'greater than 0 and ' if positive else ''}at most 1.")


@dataclass(frozen=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load TOML; relative checkpoint paths are relative to the working directory."""
    if path is None:
        return AppConfig()
    with Path(path).open("rb") as handle:
        data = tomllib.load(handle)
    unknown = set(data) - {"model", "temporal"}
    if unknown:
        raise ValueError(f"Unknown config sections: {', '.join(sorted(unknown))}")
    try:
        return AppConfig(ModelConfig(**data.get("model", {})),
                         TemporalConfig(**data.get("temporal", {})))
    except TypeError as exc:
        raise ValueError(f"Unknown or invalid configuration setting: {exc}") from exc
