"""Sealed IP65 enclosure and compute board (Pi 4 / Pi 5 / ESP32-S3) thermal model."""

from __future__ import annotations


class EnclosureThermalModel:
    """Lumped thermal network for IP65 electronics enclosure and CPU die temperature."""

    def __init__(
        self,
        compute_board: str = "pi4",
        ip_rating: int = 65,
        ambient_temp_c: float = 25.0,
    ) -> None:
        self.compute_board = compute_board.lower()
        self.ip_rating = int(ip_rating)
        # Sealed IP65 has higher thermal resistance than vented IP54
        self.r_th_enc_k_w = 1.95 if self.ip_rating >= 65 else 1.35
        self.c_th_enc_j_k = 650.0
        self.enclosure_temp_c = float(ambient_temp_c) + 2.0
        self.cpu_temp_c = float(ambient_temp_c) + 12.0

        # Thermal limits (Raspberry Pi throttles at 80 C, hard-throttles at 85 C)
        self.throttle_temp_c = 80.0 if "pi" in self.compute_board else 105.0
        self.is_throttled = False

    def step(
        self,
        dt_s: float,
        p_internal_w: float,
        p_cpu_w: float,
        irradiance_w_m2: float,
        ambient_temp_c: float,
        wind_m_s: float,
    ) -> tuple[float, float, bool]:
        """Advance enclosure and CPU temperatures; return (T_enc, T_cpu, throttled).

        Solar heating on top lid (~0.06 m^2 effective absorbed area, reduced if solar panel shades it)
        plus internal electronics heat vs wind-assisted convective cooling.
        """
        # Wind reduces external convective resistance slightly
        r_eff = self.r_th_enc_k_w / (1.0 + 0.08 * min(6.0, wind_m_s))
        p_solar_lid_w = 0.028 * irradiance_w_m2  # Absorbed solar heat load on enclosure lid

        p_cool = (self.enclosure_temp_c - ambient_temp_c) / r_eff
        self.enclosure_temp_c += dt_s * (p_internal_w + p_solar_lid_w - p_cool) / self.c_th_enc_j_k

        # CPU die sits above enclosure air via heatsink/passive thermal resistance
        r_cpu = 4.2 if self.compute_board == "pi5" else (4.8 if self.compute_board == "pi4" else 12.0)
        c_cpu = 28.0
        p_cpu_cool = (self.cpu_temp_c - self.enclosure_temp_c) / r_cpu
        self.cpu_temp_c += dt_s * (p_cpu_w - p_cpu_cool) / c_cpu

        self.is_throttled = self.cpu_temp_c >= self.throttle_temp_c
        return self.enclosure_temp_c, self.cpu_temp_c, self.is_throttled
