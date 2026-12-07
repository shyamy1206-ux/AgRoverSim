"""Optional 20-30 W solar panel with PWM vs MPPT controller and environmental derating."""

from __future__ import annotations


class SolarPanel:
    """Simulates a roof-mounted PV panel charging the 12.8 V LiFePO4 pack."""

    def __init__(
        self,
        rated_w: float = 25.0,
        controller_type: str = "mppt",
        temp_coeff_per_c: float = -0.004,
    ) -> None:
        self.rated_w = float(rated_w)
        self.controller_type = controller_type.lower()
        self.temp_coeff_per_c = float(temp_coeff_per_c)

    def output_power_w(
        self,
        irradiance_w_m2: float,
        ambient_temp_c: float,
        dust_index: float,
        shade_factor: float = 1.0,
        is_moving: bool = True,
    ) -> float:
        """Compute net DC charging power [W] delivered to the battery bus.

        Equation:
          P_solar = P_rated * (G / 1000) * eta_ctrl * (1 + alpha*(T_cell - 25))
                    * (1 - dust_loss) * shade_factor
        When driving, pitch/roll oscillation & intermittent crop/operator shadows add ~10% loss;
        PWM charges at ~74% of MPPT because V_mp (~18 V) is clamped to V_batt (~13.2 V).
        """
        if self.rated_w <= 0.0 or irradiance_w_m2 <= 5.0:
            return 0.0

        # Cell temperature rises above ambient proportional to irradiance (NOCT-like)
        t_cell_c = ambient_temp_c + 0.032 * irradiance_w_m2
        temp_derate = max(0.60, 1.0 + self.temp_coeff_per_c * (t_cell_c - 25.0))
        dust_derate = max(0.65, 1.0 - 0.30 * dust_index)
        motion_factor = 0.90 if is_moving else 1.0

        eta_ctrl = 0.93 if self.controller_type == "mppt" else 0.74
        p_out = (
            self.rated_w
            * (irradiance_w_m2 / 1000.0)
            * eta_ctrl
            * temp_derate
            * dust_derate
            * shade_factor
            * motion_factor
        )
        return float(max(0.0, p_out))
