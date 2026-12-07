"""GNSS models: u-blox NEO-M8N (2.5 m CEP Gauss-Markov), Phone BT GPS, and RTK reference."""

from __future__ import annotations

import math
import numpy as np
from core.types import PlantState
from environment.world import Environment
from sensors.base import LatencyQueue, RateScheduler


class GNSSSensor:
    """Time-correlated GNSS receiver with multipath, sky-visibility degradation, and outages."""

    def __init__(
        self,
        rng: np.random.Generator,
        gnss_type: str = "neo_m8n",
        rate_hz: float = 1.0,
        cep_override_m: float | None = None,
    ) -> None:
        self.rng = rng
        self.gnss_type = gnss_type.lower()

        if self.gnss_type == "rtk_ref":
            self.cep_m = 0.02
            self.tau_corr_s = 5.0
            self.rate_hz = 5.0
            latency_s = 0.04
        elif self.gnss_type == "phone_bt":
            self.cep_m = 3.8
            self.tau_corr_s = 45.0
            self.rate_hz = 1.0
            latency_s = 0.25  # Bluetooth serial relay delay
        else:
            # u-blox NEO-M8N standard
            self.cep_m = 2.5
            self.tau_corr_s = 40.0
            self.rate_hz = float(rate_hz)
            latency_s = 0.12

        if cep_override_m is not None:
            self.cep_m = float(cep_override_m)

        # Convert 50% CEP to isotropic 2D Gaussian sigma: CEP = 1.1774 * sigma
        self.sigma_xy = self.cep_m / 1.1774
        self.scheduler = RateScheduler(self.rate_hz)
        self.queue: LatencyQueue[tuple[float, float, float]] = LatencyQueue(latency_s=latency_s)

        # Gauss-Markov correlated bias state (x, y)
        self.gm_bias = rng.normal(0.0, self.sigma_xy * 0.7, size=2)
        self.fault_outage = False
        self._last_t = 0.0

    def sample(self, plant: PlantState, env: Environment) -> tuple[bool, float, float, float]:
        """Return (valid, x_meas_m, y_meas_m, hdop)."""
        if self.gnss_type == "none":
            return False, 0.0, 0.0, 99.0

        if self.scheduler.ready(plant.t_s):
            dt = max(1e-3, plant.t_s - self._last_t)
            self._last_t = plant.t_s

            sky_vis = env.weather.local_sky_visibility(
                plant.x_m, plant.y_m, env.plot.length_m, env.plot.width_m
            )
            # Phone BT has occasional packet drops; low sky visibility increases outage risk
            bt_drop = (self.gnss_type == "phone_bt") and (self.rng.random() < 0.08)
            sky_drop = self.rng.random() > min(0.995, sky_vis + 0.15)
            if not (self.fault_outage or bt_drop or sky_drop):
                # 1st-order Gauss-Markov drift update: b_{k+1} = a * b_k + sqrt(1 - a^2) * sigma * w_k
                a = math.exp(-dt / self.tau_corr_s)
                sigma_drive = self.sigma_xy * 0.85 / max(0.35, sky_vis)
                self.gm_bias = a * self.gm_bias + math.sqrt(max(0.0, 1.0 - a * a)) * sigma_drive * self.rng.normal(0.0, 1.0, size=2)

                # Multipath jump near hedges/trees when sky_vis < 0.75
                multipath = np.zeros(2)
                if sky_vis < 0.75 and self.gnss_type != "rtk_ref" and self.rng.random() < 0.12:
                    multipath = self.rng.normal(0.0, 2.2, size=2)

                white = self.rng.normal(0.0, self.sigma_xy * 0.35, size=2)
                x_m = plant.x_m + float(self.gm_bias[0] + multipath[0] + white[0])
                y_m = plant.y_m + float(self.gm_bias[1] + multipath[1] + white[1])
                hdop = 0.9 / max(0.25, sky_vis)
                self.queue.push(plant.t_s, (x_m, y_m, hdop))

        ready = self.queue.pop_ready(plant.t_s)
        if ready is None:
            return False, 0.0, 0.0, 99.0
        return True, ready[0], ready[1], ready[2]
