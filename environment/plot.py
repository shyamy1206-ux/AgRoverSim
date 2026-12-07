"""Plot geometry, AB-line, crop rows, headlands, and standing-crop canopy state."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from core.types import OperatingMode


@dataclass(frozen=True)
class CanopyParams:
    """Standing-crop physical dimensions affecting ultrasonic, IR, and camera sensors."""

    height_m: float
    width_m: float
    occlusion_prob: float


CANOPY_STAGES: dict[str, CanopyParams] = {
    "none": CanopyParams(height_m=0.0, width_m=0.0, occlusion_prob=0.0),
    "seedling": CanopyParams(height_m=0.12, width_m=0.10, occlusion_prob=0.08),
    "vegetative": CanopyParams(height_m=0.45, width_m=0.28, occlusion_prob=0.25),
    "canopy_closure": CanopyParams(height_m=0.90, width_m=0.48, occlusion_prob=0.55),
}


class PlotGeometry:
    """Defines field boundaries, headlands, AB-line, and boustrophedon row centerlines."""

    def __init__(
        self,
        length_m: float,
        width_m: float,
        headland_m: float,
        row_spacing_m: float,
        mode: OperatingMode,
        canopy_stage: str = "none",
        ab_origin_x_m: float = 2.5,
        ab_origin_y_m: float = 1.0,
        ab_heading_rad: float = 0.0,
    ) -> None:
        self.length_m = float(length_m)
        self.width_m = float(width_m)
        self.headland_m = float(headland_m)
        self.row_spacing_m = float(row_spacing_m)
        self.mode = mode
        self.canopy = CANOPY_STAGES.get(canopy_stage, CANOPY_STAGES["none"])
        self.ab_origin_x_m = float(ab_origin_x_m)
        self.ab_origin_y_m = float(ab_origin_y_m)
        self.ab_heading_rad = float(ab_heading_rad)

        # Compute number of full passes fitting inside usable field width (excluding side margins)
        usable_width = max(row_spacing_m, self.width_m - 2.0 * self.ab_origin_y_m)
        self.num_rows = max(1, int(math.floor(usable_width / self.row_spacing_m)) + 1)

        # Track whether each row has already been planted (used for bare-soil furrow sensing)
        self.planted_rows: set[int] = set()
        if self.mode == OperatingMode.MONITORING:
            # In monitoring mode, all crop rows already exist.
            self.planted_rows = set(range(self.num_rows))

    @property
    def row_start_x_m(self) -> float:
        """X coordinate where planting/monitoring begins past the entry headland."""
        return self.headland_m

    @property
    def row_end_x_m(self) -> float:
        """X coordinate where planting/monitoring ends before the far headland."""
        return self.length_m - self.headland_m

    def row_y_m(self, row_idx: int) -> float:
        """Ideal lateral Y coordinate of row index `row_idx` in plot frame."""
        return self.ab_origin_y_m + row_idx * self.row_spacing_m

    def nearest_row_offset(self, x_m: float, y_m: float) -> tuple[int, float]:
        """Return (nearest_row_idx, signed lateral offset y - y_row) in meters."""
        # Transform world (x, y) into AB-line local frame (s_along, d_perp)
        dx = x_m - self.ab_origin_x_m
        dy = y_m - self.ab_origin_y_m
        c = math.cos(self.ab_heading_rad)
        s = math.sin(self.ab_heading_rad)
        d_perp = -s * dx + c * dy
        row_idx = int(np.clip(round(d_perp / self.row_spacing_m), 0, self.num_rows - 1))
        offset_m = d_perp - row_idx * self.row_spacing_m
        return row_idx, float(offset_m)

    def mark_row_planted(self, row_idx: int) -> None:
        """Record that pass `row_idx` now has an opened/closed furrow ridge."""
        if 0 <= row_idx < self.num_rows:
            self.planted_rows.add(row_idx)
