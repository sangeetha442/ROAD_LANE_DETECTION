"""Data shared by inference, temporal refinement, and result exports."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass
class Lane:
    """A curve in normalized ORIGINAL-image coordinates, not crop coordinates.

    model_score and sharpness describe model outputs. reliability is a heuristic,
    not a calibrated probability of being correct. Estimated curves are always
    explicitly distinguished from current observations.
    """

    points: np.ndarray
    model_score: float = 1.0
    sharpness: float = 1.0
    reliability: float = 1.0
    track_id: int | None = None
    status: str = "observed"

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float32).reshape(-1, 2).copy()
        if not np.isfinite(self.points).all():
            raise ValueError("Lane points must be finite.")
        if ((self.points < 0) | (self.points > 1)).any():
            raise ValueError("Lane points must be normalized to [0, 1].")
        for name in ("model_score", "sharpness", "reliability"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
            setattr(self, name, value)
        if self.status not in {"observed", "estimated"}:
            raise ValueError("Lane status must be 'observed' or 'estimated'.")

    def clone(self, **changes: Any) -> Lane:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": self.points.tolist(),
            "model_score": self.model_score,
            "sharpness": self.sharpness,
            "reliability": self.reliability,
            "track_id": self.track_id,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Lane:
        return cls(**data)
