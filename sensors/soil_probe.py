"""Capacitive soil-moisture probe + DS18B20 temperature sensor with calibration lag."""

from __future__ import annotations

import numpy as np
from core.types import PlantState
from environment.world import Environment
from sensors.base import RateScheduler


class SoilProbeSensor:
    """Root-zone capacitive moisture and DS18B20 temperature probe (1-2 Hz)."""

    def __init__(
        self,
        rng: np.random.Generator,
        rate_hz: float = 2.0,
        soil_cal_offset: float = 0.015,
    ) -> None:
        self.rng = rng
        self.scheduler = RateScheduler(rate_hz)
        self.soil_cal_offset = float(soil_cal_offset)
        self._filtered_temp_c = 25.0
        self.fault_dropout = False

    def sample(self, plant: PlantState, env: Environment) -> tuple[bool, float, float]:
        """Return (valid, measured_moisture, measured_soil_temp_c)."""
        if not self.scheduler.ready(plant.t_s):
            return False, 0.0, 0.0
        if self.fault_dropout:
            return False, 0.0, 0.0

        local_soil = env.soil_at(plant.x_m, plant.y_m)
        # Soil dielectric constant varies slightly with clay/organic content -> calibration offset
        m_meas = float(
            np.clip(
                local_soil.moisture + self.soil_cal_offset + self.rng.normal(0.0, 0.012),
                0.0,
                0.60,
            )
        )
        # DS18B20 thermal lag (tau ~ 4 s in soil)
        true_soil_temp = env.weather.ambient_temp_c - 3.5 * local_soil.moisture
        self._filtered_temp_c += 0.12 * (true_soil_temp - self._filtered_temp_c)
        t_meas = self._filtered_temp_c + float(self.rng.normal(0.0, 0.25))
        return True, m_meas, t_meas
