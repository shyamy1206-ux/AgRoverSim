"""IMU sensor models: ICM-20948 (raw 9-axis) and BNO055 (on-chip fusion with cal-loss)."""

from __future__ import annotations

import math
import numpy as np
from core.params import GRAVITY_M_S2
from core.types import PlantState, PowerState
from sensors.base import RateScheduler


class IMUSensor:
    """Simulates gyro, accelerometer, and magnetometer with bias drift and motor EMI."""

    def __init__(
        self,
        rng: np.random.Generator,
        imu_type: str = "icm20948",
        rate_hz: float = 100.0,
        gyro_noise_std: float = 0.0026,      # ~0.015 dps/rtHz * sqrt(100 Hz)
        accel_noise_std: float = 0.04,
        mag_motor_gain_rad_per_a: float = 0.035,
        misalignment_rad: float = 0.0,
    ) -> None:
        self.rng = rng
        self.imu_type = imu_type.lower()
        self.rate_hz = float(rate_hz)
        self.scheduler = RateScheduler(rate_hz)
        self.gyro_noise_std = float(gyro_noise_std)
        self.accel_noise_std = float(accel_noise_std)
        self.mag_motor_gain_rad_per_a = float(mag_motor_gain_rad_per_a)
        self.misalignment_rad = float(misalignment_rad)

        # Turn-on bias + slow random walk bias instability
        self.gyro_bias = rng.normal(0.0, 0.004, size=3)
        self.accel_bias = rng.normal(0.0, 0.03, size=3)
        self.mag_hard_iron_rad = float(rng.uniform(-0.12, 0.12))  # ~ +/- 7 deg hard/soft iron
        self.bno_cal_lost = False
        self.fault_dropout = False
        self._last_t = 0.0

    def inject_bias_jump(self, delta_rad_s: float = 0.03) -> None:
        """Simulate shock/thermal step jump in yaw gyro bias."""
        self.gyro_bias[2] += delta_rad_s

    def sample(
        self,
        plant: PlantState,
        power: PowerState,
        ambient_temp_c: float,
    ) -> tuple[bool, np.ndarray, np.ndarray, float | None, bool]:
        """Return (valid, gyro_xyz, accel_xyz, mag_yaw_rad, mag_disturbed)."""
        if not self.scheduler.ready(plant.t_s):
            return False, np.zeros(3), np.zeros(3), None, False

        dt = max(1e-4, plant.t_s - self._last_t)
        self._last_t = plant.t_s
        if self.fault_dropout:
            return False, np.zeros(3), np.zeros(3), None, False

        # Gyro bias instability random walk + temperature drift
        self.gyro_bias += self.rng.normal(0.0, 4e-5 * math.sqrt(dt), size=3)
        temp_drift = 0.00015 * (ambient_temp_c - 25.0)

        # True body angular rates (approximate pitch/roll rates small compared to yaw rate)
        true_gyro = np.array([0.0, 0.0, plant.yaw_rate_rad_s], dtype=float)
        gyro_meas = (
            true_gyro
            + self.gyro_bias
            + np.array([0.0, 0.0, temp_drift])
            + self.rng.normal(0.0, self.gyro_noise_std, size=3)
        )

        # Accelerometer includes gravity projection + body acceleration + vibration rectification
        # Vibration amplitude scales with speed and terrain sinkage/roughness
        vib_rms = 0.35 + 1.8 * abs(plant.vx_body_m_s)
        rectification = 0.015 * (vib_rms ** 2)
        g_x = -GRAVITY_M_S2 * math.sin(plant.pitch_rad)
        g_y = -GRAVITY_M_S2 * math.sin(plant.roll_rad)
        g_z = GRAVITY_M_S2 * math.cos(plant.pitch_rad) * math.cos(plant.roll_rad)
        true_accel = np.array(
            [plant.ax_body_m_s2 - g_x, plant.ay_body_m_s2 - g_y, g_z], dtype=float
        )
        accel_meas = (
            true_accel
            + self.accel_bias
            + np.array([rectification, 0.5 * rectification, 0.0])
            + self.rng.normal(0.0, self.accel_noise_std + 0.15 * vib_rms, size=3)
        )

        # Magnetometer heading corrupted by motor lead currents (5-30 deg error)
        i_left = sum(w.motor_current_a for w in plant.wheels if w.name.endswith("L"))
        i_right = sum(w.motor_current_a for w in plant.wheels if w.name.endswith("R"))
        mag_emi = self.mag_motor_gain_rad_per_a * (i_left - i_right + 0.35 * (i_left + i_right))
        mag_disturbed = abs(mag_emi) > math.radians(4.0)

        if self.imu_type == "bno055" and self.bno_cal_lost:
            # BNO055 calibration-loss jump failure mode
            mag_emi += math.radians(25.0)
            mag_disturbed = True

        mag_yaw = (
            plant.yaw_rad
            + self.misalignment_rad
            + self.mag_hard_iron_rad
            + mag_emi
            + float(self.rng.normal(0.0, math.radians(1.5)))
        )
        mag_yaw = math.atan2(math.sin(mag_yaw), math.cos(mag_yaw))
        return True, gyro_meas, accel_meas, mag_yaw, mag_disturbed
