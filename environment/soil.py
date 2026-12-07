"""Spatially and temporally varying Bekker + Mohr-Coulomb soil property field."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from environment._filters import gaussian_filter_2d as gaussian_filter


@dataclass(frozen=True)
class LocalSoilProps:
    """Instantaneous soil terramechanics properties under a wheel or probe."""

    k_c: float              # Bekker cohesive modulus [N/m^(n+1)]
    k_phi: float            # Bekker frictional modulus [N/m^(n+2)]
    n: float                # Sinkage exponent [-]
    cohesion_pa: float      # Mohr-Coulomb cohesion c [Pa]
    friction_rad: float     # Internal friction angle phi [rad]
    shear_k_m: float        # Janosi-Hanamoto shear deformation modulus K [m]
    bulk_density_kg_m3: float
    moisture: float         # Volumetric water content [0-1]
    stickiness: float       # Mud adhesion propensity [0-1]
    rolling_res_base: float


class SoilField:
    """2D spatially varying soil moisture & strength field with mid-run rain infiltration."""

    def __init__(
        self,
        soil_cfg: dict[str, Any],
        length_m: float,
        width_m: float,
        rng: np.random.Generator,
        grid_res_m: float = 0.25,
        wet_patches: int = 2,
    ) -> None:
        self.cfg = soil_cfg
        self.length_m = float(length_m)
        self.width_m = float(width_m)
        self.res_m = float(grid_res_m)
        self.nx = int(math.ceil(self.length_m / self.res_m)) + 1
        self.ny = int(math.ceil(self.width_m / self.res_m)) + 1

        self.moisture_nom = float(soil_cfg["moisture_nom"])
        self.moisture_sat = float(soil_cfg["moisture_sat"])

        # Spatial moisture heterogeneity (~3 m correlation length)
        raw_m = rng.normal(0.0, 1.0, size=(self.nx, self.ny))
        smooth_m = gaussian_filter(raw_m, sigma=max(1.0, 2.5 / self.res_m))
        smooth_m /= max(1e-6, float(np.std(smooth_m)))
        self.moisture_grid = np.clip(
            self.moisture_nom + 0.035 * smooth_m, 0.03, self.moisture_sat
        )

        # Add localized wet depression patches (high bogging risk zones)
        xs = np.linspace(0.0, self.length_m, self.nx)
        ys = np.linspace(0.0, self.width_m, self.ny)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        for _ in range(wet_patches):
            px = float(rng.uniform(4.0, max(5.0, self.length_m - 4.0)))
            py = float(rng.uniform(2.0, max(3.0, self.width_m - 2.0)))
            pr = float(rng.uniform(1.2, 2.5))
            patch = 0.10 * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * pr ** 2))
            self.moisture_grid = np.clip(self.moisture_grid + patch, 0.03, self.moisture_sat)

        # Spatial soil compaction/strength multiplier (0.85 to 1.15)
        raw_s = rng.normal(0.0, 1.0, size=(self.nx, self.ny))
        smooth_s = gaussian_filter(raw_s, sigma=max(1.0, 2.0 / self.res_m))
        smooth_s /= max(1e-6, float(np.std(smooth_s)))
        self.strength_mult_grid = np.clip(1.0 + 0.10 * smooth_s, 0.75, 1.30)

        self.rain_accum_moisture = 0.0

    def step_rain(self, dt_s: float, rain_rate_mm_hr: float) -> None:
        """Increase surface moisture during rain events.

        Approximates top 10 cm soil wetting: 10 mm rain adds ~0.08 volumetric water content
        until saturation is approached.
        """
        if rain_rate_mm_hr <= 0.0:
            return
        d_rain_mm = rain_rate_mm_hr * (dt_s / 3600.0)
        d_theta = d_rain_mm / 120.0
        self.rain_accum_moisture = min(0.30, self.rain_accum_moisture + d_theta)

    def _sample(self, grid: np.ndarray, x_m: float, y_m: float) -> float:
        ix = int(np.clip(round(x_m / self.res_m), 0, self.nx - 1))
        iy = int(np.clip(round(y_m / self.res_m), 0, self.ny - 1))
        return float(grid[ix, iy])

    def query(self, x_m: float, y_m: float) -> LocalSoilProps:
        """Return moisture-adjusted Bekker and Mohr-Coulomb parameters at (x_m, y_m)."""
        theta = min(
            self.moisture_sat,
            self._sample(self.moisture_grid, x_m, y_m) + self.rain_accum_moisture,
        )
        s_mult = self._sample(self.strength_mult_grid, x_m, y_m)

        # Saturation ratio relative to nominal moisture: >0 means wetter than nominal
        sat_span = max(0.05, self.moisture_sat - self.moisture_nom)
        wetness_excess = max(0.0, (theta - self.moisture_nom) / sat_span)
        wetness_norm = float(np.clip(theta / self.moisture_sat, 0.0, 1.0))

        # Bearing moduli kc, kphi drop exponentially as soil approaches saturation:
        # k_eff = k_nom * exp(-1.6 * wetness_excess) * strength_mult
        bearing_decay = math.exp(-1.6 * wetness_excess) * s_mult
        k_c = float(self.cfg["k_c_n_m_n1"]) * bearing_decay
        k_phi = float(self.cfg["k_phi_n_m_n2"]) * bearing_decay

        # Friction angle phi drops linearly with excess pore-water pressure near saturation
        phi_deg = float(self.cfg["friction_deg"]) * (1.0 - 0.55 * wetness_excess)
        phi_rad = math.radians(max(4.0, phi_deg))

        # Cohesion rises slightly at intermediate moisture then collapses near saturation
        c_base = float(self.cfg["cohesion_pa"]) * s_mult
        cohesion_pa = c_base * max(0.25, 1.0 - 0.65 * (wetness_excess ** 1.5))

        # Stickiness increases sharply in wet clay/mud
        stickiness = float(
            np.clip(float(self.cfg["stickiness"]) + 0.50 * wetness_excess, 0.0, 1.0)
        )
        # Shear modulus K increases (softer, requires more slip to build thrust)
        shear_k = float(self.cfg["shear_k_m"]) * (1.0 + 0.60 * wetness_excess)

        return LocalSoilProps(
            k_c=k_c,
            k_phi=k_phi,
            n=float(self.cfg["n_sinkage"]),
            cohesion_pa=cohesion_pa,
            friction_rad=phi_rad,
            shear_k_m=shear_k,
            bulk_density_kg_m3=float(self.cfg["bulk_density_kg_m3"]) + 1000.0 * wetness_norm * 0.25,
            moisture=theta,
            stickiness=stickiness,
            rolling_res_base=float(self.cfg["rolling_res_base"]) * (1.0 + 1.2 * wetness_excess),
        )
