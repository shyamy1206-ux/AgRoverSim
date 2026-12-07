"""Ultrasonic, IR, and mechanical whisker row-following / obstacle sensors (10-20 Hz)."""

from __future__ import annotations

import math
import numpy as np
from core.types import OperatingMode, PlantState
from environment.world import Environment
from sensors.base import RateScheduler


class RangeSensorArray:
    """Models side/downward furrow or crop-row edge ultrasonic/IR/whisker sensing."""

    def __init__(
        self,
        rng: np.random.Generator,
        sensor_type: str = "ultrasonic",
        rate_hz: float = 15.0,
        dropout_rate: float = 0.04,
        false_echo_rate: float = 0.03,
    ) -> None:
        self.rng = rng
        self.sensor_type = sensor_type.lower()
        self.scheduler = RateScheduler(rate_hz)
        self.dropout_rate = float(dropout_rate)
        self.false_echo_rate = float(false_echo_rate)
        self.fault_dropout = False

    def sample(
        self,
        plant: PlantState,
        env: Environment,
        target_row_idx: int,
    ) -> tuple[bool, float | None, float | None, float | None]:
        """Return (valid, row_offset_m, range_left_m, range_right_m).

        In MONITORING mode, lateral ultrasonic/IR senses the standing crop stems on either side.
        In PLANTING mode (bare soil), there are NO crop stems! It can only sense a previously
        opened furrow/ridge (if target_row_idx > 0 and adjacent row was already planted);
        on pass 0 (bare soil), row-relative range sensing returns None (Risk #2).
        """
        if not self.scheduler.ready(plant.t_s):
            return False, None, None, None
        if self.fault_dropout:
            return False, None, None, None

        row_spacing = env.plot.row_spacing_m
        ideal_y = env.plot.row_y_m(target_row_idx)
        true_offset = plant.y_m - ideal_y

        # Check if a physical lateral reference feature exists (crop row or prior furrow)
        has_crop = env.plot.mode == OperatingMode.MONITORING
        has_prev_furrow = (target_row_idx - 1) in env.plot.planted_rows or (target_row_idx + 1) in env.plot.planted_rows
        if not has_crop and not has_prev_furrow:
            # Bare soil pass 0: no furrow/crop reference for ultrasonic/IR!
            return True, None, None, None

        # Environmental dropout sources: weeds, dust, canopy gaps, IR sunlight glare, soft soil echoes
        eff_drop = self.dropout_rate + 0.12 * env.weed_density
        if has_crop:
            eff_drop += 0.5 * env.plot.canopy.occlusion_prob
        else:
            # Bare-soil furrow ridge is subtle -> higher soft-target dropout for cheap HC-SR04
            eff_drop += 0.14 if self.sensor_type == "ultrasonic" else 0.06

        if self.sensor_type == "ir" and env.weather.sun_elevation_deg(plant.t_s) > 25.0:
            eff_drop += 0.18  # IR sunlight interference

        if self.rng.random() < min(0.85, eff_drop):
            return True, None, None, None

        # False echo from weeds or large clods
        if self.rng.random() < (self.false_echo_rate + 0.18 * env.weed_density):
            false_off = float(self.rng.uniform(-0.22, 0.22))
            return True, false_off, row_spacing * 0.5 - false_off, row_spacing * 0.5 + false_off

        # Speed-of-sound temperature bias if firmware assumes 20 C (343 m/s):
        # c(T) = 331.3 + 0.606 * T_C => fractional scale error = c_assumed / c(T) - 1
        c_true = 331.3 + 0.606 * env.weather.ambient_temp_c
        temp_scale = 343.2 / c_true if "ultrasonic" in self.sensor_type else 1.0

        noise_std = 0.012 if has_crop else 0.022
        if self.sensor_type == "waterproof_ultrasonic":
            noise_std *= 0.85
        elif self.sensor_type == "whisker":
            noise_std = 0.018

        meas_offset = true_offset * temp_scale + float(self.rng.normal(0.0, noise_std))
        # Clamp to beam/furrow sensing corridor
        if abs(meas_offset) > 0.35 * row_spacing:
            return True, None, None, None

        r_left = 0.5 * row_spacing - meas_offset
        r_right = 0.5 * row_spacing + meas_offset
        return True, meas_offset, r_left, r_right
