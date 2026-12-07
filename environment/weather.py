"""Seasonal weather, solar irradiance, dust, wind, and GNSS sky visibility."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class SeasonPreset:
    """Nominal ambient weather conditions for Indian smallholder seasons."""

    ambient_temp_c: float
    humidity_frac: float
    wind_m_s: float
    dust_index: float        # [0-1] affects camera glare/occlusion and solar panel soiling
    peak_irradiance_w_m2: float
    cloud_attenuation: float  # [0-1] 1 = clear sky, 0.25 = heavy overcast


SEASON_PRESETS: dict[str, SeasonPreset] = {
    "winter": SeasonPreset(
        ambient_temp_c=22.0,
        humidity_frac=0.45,
        wind_m_s=2.0,
        dust_index=0.15,
        peak_irradiance_w_m2=820.0,
        cloud_attenuation=0.92,
    ),
    "monsoon": SeasonPreset(
        ambient_temp_c=29.0,
        humidity_frac=0.88,
        wind_m_s=4.5,
        dust_index=0.05,
        peak_irradiance_w_m2=880.0,
        cloud_attenuation=0.35,
    ),
    "summer": SeasonPreset(
        ambient_temp_c=43.0,
        humidity_frac=0.22,
        wind_m_s=3.5,
        dust_index=0.55,
        peak_irradiance_w_m2=980.0,
        cloud_attenuation=0.95,
    ),
}


class WeatherModel:
    """Time-varying ambient weather, irradiance, and rain event generator."""

    def __init__(
        self,
        season: str,
        rng: np.random.Generator,
        sky_visibility: float = 0.90,
        rain_start_s: float = -1.0,
        rain_rate_mm_hr: float = 0.0,
        start_hour: float = 9.5,
    ) -> None:
        preset = SEASON_PRESETS.get(season, SEASON_PRESETS["winter"])
        self.season = season
        self.rng = rng
        self.ambient_temp_c = preset.ambient_temp_c + float(rng.normal(0.0, 1.0))
        self.humidity_frac = float(np.clip(preset.humidity_frac + rng.normal(0.0, 0.03), 0.1, 0.99))
        self.wind_m_s = max(0.0, preset.wind_m_s + float(rng.normal(0.0, 0.5)))
        self.dust_index = float(np.clip(preset.dust_index, 0.0, 1.0))
        self.peak_irradiance_w_m2 = preset.peak_irradiance_w_m2
        self.cloud_attenuation = preset.cloud_attenuation
        self.sky_visibility = float(np.clip(sky_visibility, 0.2, 1.0))
        self.rain_start_s = float(rain_start_s)
        self.rain_rate_mm_hr = float(rain_rate_mm_hr)
        self.start_hour = float(start_hour)

    def solar_irradiance_w_m2(self, t_s: float) -> float:
        """Compute instantaneous effective solar irradiance [W/m^2] on a horizontal panel.

        Uses a half-sine diurnal solar elevation curve between 06:00 and 18:00 local time,
        scaled by seasonal cloud attenuation and rain darkening.
        """
        hour = self.start_hour + t_s / 3600.0
        if hour <= 6.0 or hour >= 18.0:
            return 0.0
        # Solar elevation sin(alpha) approximated by sin(pi * (hour - 6) / 12)
        sin_elev = math.sin(math.pi * (hour - 6.0) / 12.0)
        rain_factor = 0.35 if self.is_raining(t_s) else 1.0
        return float(
            max(0.0, self.peak_irradiance_w_m2 * sin_elev * self.cloud_attenuation * rain_factor)
        )

    def sun_elevation_deg(self, t_s: float) -> float:
        """Approximate solar elevation angle [deg] for camera glare modeling."""
        hour = self.start_hour + t_s / 3600.0
        if hour <= 6.0 or hour >= 18.0:
            return 0.0
        return 75.0 * math.sin(math.pi * (hour - 6.0) / 12.0)

    def is_raining(self, t_s: float) -> bool:
        """Return True if a rain event is active at simulation time t_s."""
        return self.rain_start_s >= 0.0 and t_s >= self.rain_start_s and self.rain_rate_mm_hr > 0.0

    def local_sky_visibility(self, x_m: float, y_m: float, length_m: float, width_m: float) -> float:
        """Edge-of-field hedges/trees degrade GNSS sky visibility near plot borders."""
        edge_dist = min(x_m, length_m - x_m, y_m, width_m - y_m)
        hedge_penalty = 0.30 * math.exp(-max(0.0, edge_dist) / 3.0)
        return float(np.clip(self.sky_visibility - hedge_penalty, 0.20, 1.0))
