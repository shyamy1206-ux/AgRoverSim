"""Furrow-opener tine draft force, press-wheel rolling resistance, and NEMA 17 + TMC2209 power."""

from __future__ import annotations

import math
from environment.soil import LocalSoilProps


class SeederActuator:
    """Models mechanical draft forces and electrical power draw of the seeder mechanism."""

    def __init__(
        self,
        tine_width_m: float = 0.025,
        tine_depth_m: float = 0.030,
        press_wheel_load_n: float = 18.0,
        press_wheel_crr: float = 0.10,
        stepper_holding_w: float = 4.5,
        stepper_running_w: float = 11.5,
    ) -> None:
        self.tine_width_m = float(tine_width_m)
        self.default_tine_depth_m = float(tine_depth_m)
        self.press_wheel_load_n = float(press_wheel_load_n)
        self.press_wheel_crr = float(press_wheel_crr)
        self.stepper_holding_w = float(stepper_holding_w)
        self.stepper_running_w = float(stepper_running_w)

    def compute_draft_force_n(
        self,
        soil: LocalSoilProps,
        tine_deployed: bool,
        tine_depth_m: float,
        speed_m_s: float,
        rock_hit: bool = False,
    ) -> float:
        """Compute longitudinal draft force [N] from furrow opener tine and rear press wheel.

        Uses simplified ASABE/soil-cutting draft equation for a narrow vertical tine:
          F_tine = w * d * (c * N_c + 0.5 * gamma * d * N_gamma + rho * v^2 * N_v)
        where gamma = bulk_density * g, and N_c, N_gamma increase with friction angle phi.
        """
        if not tine_deployed or tine_depth_m <= 0.0 or abs(speed_m_s) < 0.005:
            return 0.0

        d = float(tine_depth_m)
        w = self.tine_width_m
        phi = soil.friction_rad
        # Terzaghi-style passive earth pressure factors for narrow blade
        n_c = 1.8 / max(0.3, math.cos(phi))
        n_gamma = math.tan(math.pi / 4.0 + phi / 2.0) ** 2
        gamma = soil.bulk_density_kg_m3 * 9.80665

        f_cohesion = soil.cohesion_pa * w * d * n_c
        f_gravity = 0.5 * gamma * (d ** 2) * w * n_gamma
        f_dynamic = 0.8 * soil.bulk_density_kg_m3 * (speed_m_s ** 2) * w * d

        f_tine = f_cohesion + f_gravity + f_dynamic
        # Rear press wheel rolling drag (higher in sticky soil)
        f_press = self.press_wheel_load_n * (self.press_wheel_crr + 0.12 * soil.stickiness)

        f_total = (f_tine + f_press) * math.tanh(speed_m_s / 0.03)
        if rock_hit:
            # Impulsive snag resisting motion smoothly through zero without sign-flip bounce
            f_total += 75.0 * math.tanh(speed_m_s / 0.10)
        return float(f_total)

    def compute_stepper_power_w(self, stepper_rate_hz: float, tine_deployed: bool) -> float:
        """Return NEMA 17 + TMC2209 electrical power draw [W]."""
        if not tine_deployed:
            return 0.5  # Idle stealthChop standby
        if abs(stepper_rate_hz) > 1.0:
            return self.stepper_running_w
        return self.stepper_holding_w
