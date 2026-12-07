"""Statistical camera row-detector model (Pi Camera v3 / OV2640) with board latency."""

from __future__ import annotations

import math
import numpy as np
from core.types import OperatingMode, PlantState
from environment.world import Environment
from sensors.base import LatencyQueue, RateScheduler


class CameraRowSensor:
    """Statistical Excess-Green / furrow-line row detector without full image rendering."""

    def __init__(
        self,
        rng: np.random.Generator,
        camera_type: str = "pi_cam_v3",
        compute_board: str = "pi4",
        rate_hz: float = 10.0,
        base_detect_prob: float = 0.92,
    ) -> None:
        self.rng = rng
        self.camera_type = camera_type.lower()
        self.compute_board = compute_board.lower()
        self.base_detect_prob = float(base_detect_prob)

        # Processing latency per board (Pi 5 ~60 ms, Pi 4 ~130 ms, ESP32-S3 ~240 ms)
        if self.compute_board == "pi5":
            latency_s = 0.060
        elif self.compute_board == "esp32_s3":
            latency_s = 0.240
        else:
            latency_s = 0.130

        self.scheduler = RateScheduler(rate_hz)
        self.queue: LatencyQueue[tuple[float, float, float, bool]] = LatencyQueue(latency_s=latency_s)
        self.fault_glare_or_blur = False

    def sample(
        self,
        plant: PlantState,
        env: Environment,
        target_row_idx: int,
    ) -> tuple[bool, float | None, float | None, float, bool]:
        """Return (valid, row_offset_m, heading_err_rad, confidence, wrong_row)."""
        if self.camera_type == "none":
            return False, None, None, 0.0, False

        if self.scheduler.ready(plant.t_s):
            has_crop = env.plot.mode == OperatingMode.MONITORING
            has_furrow = (target_row_idx - 1) in env.plot.planted_rows or (target_row_idx + 1) in env.plot.planted_rows

            if not has_crop and not has_furrow:
                # Bare soil pass 0: no visible planted furrow or crop row yet
                self.queue.push(plant.t_s, (0.0, 0.0, 0.0, False))
            else:
                sun_deg = env.weather.sun_elevation_deg(plant.t_s)
                low_sun_pen = 0.22 if sun_deg < 15.0 else 0.0
                dust_pen = 0.25 * env.weather.dust_index
                blur_pen = max(0.0, 0.35 * (abs(plant.vx_body_m_s) - 0.55))
                weed_pen = 0.30 * env.weed_density
                canopy_pen = 0.20 if env.plot.canopy.occlusion_prob > 0.45 else 0.0
                bare_soil_pen = 0.18 if not has_crop else 0.0
                ov_pen = 0.18 if self.camera_type in ("ov2640", "ov5640") else 0.0

                p_detect = float(
                    np.clip(
                        self.base_detect_prob
                        - low_sun_pen
                        - dust_pen
                        - blur_pen
                        - weed_pen
                        - canopy_pen
                        - bare_soil_pen
                        - ov_pen,
                        0.05,
                        0.99,
                    )
                )
                if self.fault_glare_or_blur:
                    p_detect *= 0.20

                if self.rng.random() < p_detect:
                    ideal_y = env.plot.row_y_m(target_row_idx)
                    true_off = plant.y_m - ideal_y
                    true_hdg = math.atan2(
                        math.sin(plant.yaw_rad - env.plot.ab_heading_rad),
                        math.cos(plant.yaw_rad - env.plot.ab_heading_rad),
                    )
                    # Wrong-row lock-on probability increases with large lateral offset or weeds
                    wrong_row_p = 0.015 + 0.06 * env.weed_density + (0.25 if abs(true_off) > 0.45 * env.plot.row_spacing_m else 0.0)
                    wrong_row = self.rng.random() < wrong_row_p
                    row_shift = float(self.rng.choice([-1, 1])) * env.plot.row_spacing_m if wrong_row else 0.0

                    off_noise = 0.010 if has_crop else 0.020
                    hdg_noise = math.radians(1.2 if has_crop else 2.5)
                    meas_off = true_off + row_shift + float(self.rng.normal(0.0, off_noise))
                    meas_hdg = true_hdg + float(self.rng.normal(0.0, hdg_noise))
                    conf = float(np.clip(p_detect + self.rng.normal(0.0, 0.05), 0.1, 1.0))
                    self.queue.push(plant.t_s, (meas_off, meas_hdg, conf, wrong_row))
                else:
                    self.queue.push(plant.t_s, (0.0, 0.0, 0.0, False))

        ready = self.queue.pop_ready(plant.t_s)
        if ready is None:
            return False, None, None, 0.0, False
        off, hdg, conf, wrong_row = ready
        if conf <= 0.05:
            return True, None, None, 0.0, False
        return True, off, hdg, conf, wrong_row
