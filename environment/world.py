"""Unified Environment facade combining PlotGeometry, TerrainMap, SoilField, and WeatherModel."""

from __future__ import annotations

import numpy as np
from configs.loader import SimConfig
from core.rng import SeedManager
from core.types import OperatingMode
from environment.crop_health import CropHealthField
from environment.plot import PlotGeometry
from environment.soil import LocalSoilProps, SoilField
from environment.terrain import TerrainMap
from environment.weather import WeatherModel


class Environment:
    """Complete deterministic agricultural field environment."""

    def __init__(self, cfg: SimConfig, seed_mgr: SeedManager) -> None:
        sc = cfg.scenario
        mode = OperatingMode(sc["mode"])
        row_spacing = float(cfg.seed_spec["row_spacing_m"])

        self.plot = PlotGeometry(
            length_m=float(sc["plot_length_m"]),
            width_m=float(sc["plot_width_m"]),
            headland_m=float(sc["headland_m"]),
            row_spacing_m=row_spacing,
            mode=mode,
            canopy_stage=str(sc.get("canopy_stage", "none")),
        )
        self.terrain = TerrainMap(
            length_m=self.plot.length_m,
            width_m=self.plot.width_m,
            slope_x_deg=float(sc["slope_x_deg"]),
            slope_y_deg=float(sc["slope_y_deg"]),
            roughness_m=float(sc["roughness_m"]),
            row_spacing_m=row_spacing,
            ab_origin_y_m=self.plot.ab_origin_y_m,
            rock_count=int(sc.get("rock_count", 3)),
            rng=seed_mgr.stream("env_terrain"),
            ridge_amplitude_m=0.025 if mode == OperatingMode.MONITORING else 0.012,
        )
        self.soil = SoilField(
            soil_cfg=cfg.soil,
            length_m=self.plot.length_m,
            width_m=self.plot.width_m,
            rng=seed_mgr.stream("env_soil"),
        )
        self.weather = WeatherModel(
            season=str(sc["season"]),
            rng=seed_mgr.stream("env_weather"),
            sky_visibility=float(sc.get("sky_visibility", 0.90)),
            rain_start_s=float(sc.get("rain_start_s", -1.0)),
            rain_rate_mm_hr=float(sc.get("rain_rate_mm_hr", 0.0)),
        )
        self.weed_density = float(sc.get("weed_density", 0.05))
        self.rng_weeds = seed_mgr.stream("env_weeds")
        self.crop_health: CropHealthField | None = None
        if mode == OperatingMode.MONITORING:
            self.crop_health = CropHealthField(
                length_m=self.plot.length_m,
                width_m=self.plot.width_m,
                headland_m=self.plot.headland_m,
                row_spacing_m=row_spacing,
                ab_origin_y_m=self.plot.ab_origin_y_m,
                num_rows=self.plot.num_rows,
                rng=seed_mgr.stream("env_crop_health"),
            )

    def step(self, t_s: float, dt_s: float) -> None:
        """Advance time-dependent environment states (rain infiltration)."""
        if self.weather.is_raining(t_s):
            self.soil.step_rain(dt_s, self.weather.rain_rate_mm_hr)

    def soil_at(self, x_m: float, y_m: float) -> LocalSoilProps:
        """Query local soil parameters at (x_m, y_m)."""
        return self.soil.query(x_m, y_m)

    def height_at(self, x_m: float, y_m: float) -> float:
        """Query terrain elevation z(x, y)."""
        return self.terrain.height_at(x_m, y_m)

    def gradient_at(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Query terrain slope (dz/dx, dz/dy)."""
        return self.terrain.gradient_at(x_m, y_m)

    def crop_health_at(self, x_m: float, y_m: float) -> tuple[float, str, str]:
        """Query local crop NDVI, severity ('HEALTHY'/'MILD'/'SEVERE'), and stress cause."""
        if self.crop_health is None:
            return 1.0, "HEALTHY", "NONE"
        local_soil = self.soil.query(x_m, y_m)
        return self.crop_health.query(x_m, y_m, local_soil.moisture)
