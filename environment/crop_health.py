"""Spatial crop health (NDVI vigor, nutrient/disease hotspots, moisture stress) model."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from environment._filters import gaussian_filter_2d


@dataclass(frozen=True)
class CropHealthHotspot:
    """Localized stressed crop patch placed along standing crop rows."""

    x_m: float
    y_m: float
    radius_m: float
    ndvi_drop: float
    cause: str


class CropHealthField:
    """2D gridded crop vigor (NDVI 0-1) coupled with soil moisture extremes and disease spots."""

    def __init__(
        self,
        length_m: float,
        width_m: float,
        headland_m: float,
        row_spacing_m: float,
        ab_origin_y_m: float,
        num_rows: int,
        rng: np.random.Generator,
        grid_res_m: float = 0.25,
        hotspot_count: int = 5,
    ) -> None:
        self.length_m = float(length_m)
        self.width_m = float(width_m)
        self.res_m = float(grid_res_m)
        self.nx = int(math.ceil(self.length_m / self.res_m)) + 1
        self.ny = int(math.ceil(self.width_m / self.res_m)) + 1

        # Healthy vegetative crop baseline NDVI (~0.76 - 0.86)
        raw = rng.normal(0.0, 1.0, size=(self.nx, self.ny))
        smooth = gaussian_filter_2d(raw, sigma=max(1.0, 2.0 / self.res_m))
        smooth /= max(1e-6, float(np.std(smooth)))
        self.ndvi_grid = np.clip(0.81 + 0.03 * smooth, 0.68, 0.92)

        xs = np.linspace(0.0, self.length_m, self.nx)
        ys = np.linspace(0.0, self.width_m, self.ny)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")

        causes = ("LEAF_DISEASE", "CHLOROSIS_NITROGEN", "PEST_DEFOLIATION")
        self.hotspots: list[CropHealthHotspot] = []
        max_row = min(max(1, num_rows), 6)
        for idx in range(int(hotspot_count)):
            row_idx = int(idx % max_row)
            hx = float(rng.uniform(headland_m + 3.0, max(headland_m + 4.0, self.length_m - headland_m - 3.0)))
            hy = float(ab_origin_y_m + row_idx * row_spacing_m + rng.uniform(-0.12, 0.12))
            hr = float(rng.uniform(1.1, 2.0))
            drop = float(rng.uniform(0.32, 0.48))
            cause = causes[idx % len(causes)]
            self.hotspots.append(CropHealthHotspot(hx, hy, hr, drop, cause))
            patch = drop * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2.0 * (hr * 0.55) ** 2))
            self.ndvi_grid = np.clip(self.ndvi_grid - patch, 0.15, 0.92)

    def query(self, x_m: float, y_m: float, soil_moisture: float) -> tuple[float, str, str]:
        """Return (true_ndvi, severity_label, cause) at (x_m, y_m)."""
        ix = int(np.clip(round(x_m / self.res_m), 0, self.nx - 1))
        iy = int(np.clip(round(y_m / self.res_m), 0, self.ny - 1))
        ndvi = float(self.ndvi_grid[ix, iy])

        # Couple root-zone water stress into canopy vigor
        cause = "NONE"
        if soil_moisture < 0.13:
            ndvi = max(0.18, ndvi - 0.24)
            cause = "DROUGHT_STRESS"
        elif soil_moisture > 0.34:
            ndvi = max(0.18, ndvi - 0.22)
            cause = "WATERLOGGED_ROOT_STRESS"

        # Attribute nearest canopy disease/nutrient hotspot if NDVI is depressed
        best_dist = float("inf")
        best_cause = cause
        for hs in self.hotspots:
            d = math.hypot(x_m - hs.x_m, y_m - hs.y_m)
            if d < hs.radius_m * 1.15 and d < best_dist:
                best_dist = d
                best_cause = hs.cause

        if ndvi < 0.45:
            return ndvi, "SEVERE", best_cause if best_cause != "NONE" else "SEVERE_CANOPY_LOSS"
        if ndvi < 0.60:
            return ndvi, "MILD", best_cause if best_cause != "NONE" else "CANOPY_YELLOWING"
        return ndvi, "HEALTHY", "NONE"
