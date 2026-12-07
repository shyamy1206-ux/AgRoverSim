"""Wheel encoder sensor model (100 Hz): measures wheel rotation, corrupted by slip & mud."""

from __future__ import annotations

import math
import numpy as np
from core.types import PlantState
from sensors.base import RateScheduler


class WheelEncoderSensor:
    """Quadrature hall-effect wheel encoders on left and right sides."""

    def __init__(
        self,
        rng: np.random.Generator,
        wheel_radius_m: float,
        cpr_output: float = 704.0,
        rate_hz: float = 100.0,
        scale_err_left: float = 0.0,
        scale_err_right: float = 0.0,
        missed_tick_prob: float = 0.002,
    ) -> None:
        self.rng = rng
        self.wheel_radius_m = float(wheel_radius_m)
        self.cpr_output = float(cpr_output)
        self.scheduler = RateScheduler(rate_hz)
        self.scale_err_left = float(scale_err_left)
        self.scale_err_right = float(scale_err_right)
        self.missed_tick_prob = float(missed_tick_prob)

        self._rem_left = 0.0
        self._rem_right = 0.0
        self._last_t = 0.0
        self.fault_dropout = False

    def sample(self, plant: PlantState) -> tuple[bool, int, int, float, float]:
        """Return (valid, ticks_left, ticks_right, vel_left_m_s, vel_right_m_s)."""
        if not self.scheduler.ready(plant.t_s):
            return False, 0, 0, 0.0, 0.0

        dt = max(1e-4, plant.t_s - self._last_t)
        self._last_t = plant.t_s
        if self.fault_dropout or not plant.wheels:
            return False, 0, 0, 0.0, 0.0

        # Driven left wheels (RL is index 2, FL is index 0) and right wheels (RR=3, FR=1)
        left_omegas = [w.omega_rad_s for w in plant.wheels if w.is_driven and w.name.endswith("L")]
        right_omegas = [w.omega_rad_s for w in plant.wheels if w.is_driven and w.name.endswith("R")]
        omega_l = sum(left_omegas) / max(1, len(left_omegas))
        omega_r = sum(right_omegas) / max(1, len(right_omegas))

        # True wheel revolutions in dt plus calibration diameter error
        revs_l = (omega_l * dt) / (2.0 * math.pi) * (1.0 + self.scale_err_left)
        revs_r = (omega_r * dt) / (2.0 * math.pi) * (1.0 + self.scale_err_right)

        raw_ticks_l = revs_l * self.cpr_output + self._rem_left
        raw_ticks_r = revs_r * self.cpr_output + self._rem_right

        ticks_l = int(round(raw_ticks_l))
        ticks_r = int(round(raw_ticks_r))
        self._rem_left = raw_ticks_l - ticks_l
        self._rem_right = raw_ticks_r - ticks_r

        # Mud or EMI occasionally drops counts
        if ticks_l != 0 and self.rng.random() < self.missed_tick_prob:
            ticks_l = int(ticks_l * 0.7)
        if ticks_r != 0 and self.rng.random() < self.missed_tick_prob:
            ticks_r = int(ticks_r * 0.7)

        m_per_tick = (2.0 * math.pi * self.wheel_radius_m) / self.cpr_output
        vel_l = (ticks_l * m_per_tick) / dt
        vel_r = (ticks_r * m_per_tick) / dt
        return True, ticks_l, ticks_r, vel_l, vel_r
