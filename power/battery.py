"""4S LiFePO4 battery pack + BMS under-voltage / over-current protection."""

from __future__ import annotations

import numpy as np


# Empirical 4S LiFePO4 open-circuit voltage curve vs SoC (flat ~13.1 V plateau)
_SOC_POINTS = np.array([0.00, 0.05, 0.10, 0.20, 0.50, 0.80, 0.92, 1.00], dtype=float)
_OCV_POINTS = np.array([10.40, 11.80, 12.60, 12.95, 13.12, 13.24, 13.38, 13.60], dtype=float)


class LiFePO4Battery:
    """4S LiFePO4 battery with SoC Coulomb counting, internal resistance sag, and BMS cutoffs."""

    def __init__(
        self,
        capacity_ah: float = 12.0,
        r_int_25c_ohm: float = 0.045,
        initial_soc: float = 1.0,
        uvlo_v: float = 10.2,
        ocp_a: float = 35.0,
        ambient_temp_c: float = 25.0,
    ) -> None:
        self.capacity_ah = float(capacity_ah)
        self.r_int_25c_ohm = float(r_int_25c_ohm)
        self.soc = float(np.clip(initial_soc, 0.0, 1.0))
        self.uvlo_v = float(uvlo_v)
        self.ocp_a = float(ocp_a)
        self.temp_c = float(ambient_temp_c)
        self.bms_cutoff = False
        self.ocp_timer_s = 0.0

    def ocv_v(self) -> float:
        """Interpolate 4S LiFePO4 open-circuit voltage from current state of charge."""
        return float(np.interp(self.soc, _SOC_POINTS, _OCV_POINTS))

    def internal_resistance_ohm(self) -> float:
        """Compute temperature- and SoC-dependent internal resistance [Ohm].

        Resistance rises in cold weather (<15 C) and near empty (<15% SoC).
        """
        temp_factor = 1.0 + 0.018 * max(0.0, 20.0 - self.temp_c)
        low_soc_factor = 1.0 + 1.5 * max(0.0, 0.15 - self.soc) / 0.15
        return self.r_int_25c_ohm * temp_factor * low_soc_factor

    def step(self, dt_s: float, i_net_a: float, ambient_temp_c: float) -> tuple[float, bool]:
        """Update SoC and terminal voltage; i_net_a > 0 is discharge, < 0 is charge.

        Equations:
          d(SoC)/dt = -I_net / (3600 * Q_Ah)
          V_term    = V_ocv(SoC) - I_net * R_int(T, SoC)
        """
        if self.bms_cutoff:
            return 0.0, True

        # Coulomb counting
        self.soc = float(np.clip(self.soc - (i_net_a * dt_s) / (3600.0 * self.capacity_ah), 0.0, 1.0))
        r_eff = self.internal_resistance_ohm()
        v_ocv = self.ocv_v()
        v_term = v_ocv - i_net_a * r_eff

        # Battery self-heating I^2 * R_int
        p_heat = (i_net_a ** 2) * r_eff
        self.temp_c += dt_s * (p_heat - (self.temp_c - ambient_temp_c) / 2.5) / 900.0

        # BMS under-voltage or sustained over-current cutoff
        if i_net_a > self.ocp_a:
            self.ocp_timer_s += dt_s
        else:
            self.ocp_timer_s = max(0.0, self.ocp_timer_s - dt_s)

        if v_term <= self.uvlo_v or self.soc <= 0.005 or self.ocp_timer_s >= 1.5:
            self.bms_cutoff = True
            return 0.0, True

        return float(v_term), False
