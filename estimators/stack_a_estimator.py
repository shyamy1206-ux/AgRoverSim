"""Stack A (Lean Reactive) state estimator: Mahony/Madgwick attitude + skid-steer odometry."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import StateEstimator
from core.types import ActuatorCommand, EstimatedState, SensorFrame


class StackAEstimator(StateEstimator):
    """Dead-reckoning estimator for ESP32-S3 (no GNSS, no onboard vision).

    - Calibrates gyro turn-on bias and magnetometer hard-iron tare during the initial
      stationary `INIT` period (or any zero-command pause).
    - Integrates bias-corrected gyro_z with gentle, tare-compensated, motor-EMI-gated
      magnetometer correction so uncalibrated iron offset never pulls heading off the AB line.
    - Filters wheel encoder velocities and applies nominal planting-slip compensation.
    """

    def __init__(
        self,
        track_width_m: float = 0.46,
        effective_track_mult: float = 1.35,
        use_mag_gated: bool = True,
        mag_gain: float = 0.004,
        vel_filter_tau_s: float = 0.0,
        planting_slip_comp: float = 0.09,
    ) -> None:
        self.track_width_m = float(track_width_m)
        self.b_eff = self.track_width_m * float(effective_track_mult)
        self.use_mag_gated = use_mag_gated
        self.mag_gain = float(mag_gain)
        self.vel_filter_tau_s = float(vel_filter_tau_s)
        self.planting_slip_comp = float(planting_slip_comp)

        self.x_m = 0.0
        self.y_m = 0.0
        self.yaw_rad = 0.0
        self.vx_m_s = 0.0
        self.yaw_rate_rad_s = 0.0
        self.gyro_bias_z = 0.0
        self.roll_est = 0.0
        self.pitch_est = 0.0
        self.slip_est = 0.0

        self._stationary_samples = 0
        self._bias_sum = 0.0
        self._mag_tare_rad: float | None = None
        self._mag_tare_samples = 0
        self._mag_sin_sum = 0.0
        self._mag_cos_sum = 0.0
        self._initial_yaw_rad = 0.0
        self._filt_vl = 0.0
        self._filt_vr = 0.0

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self.x_m = float(x_m)
        self.y_m = float(y_m)
        self.yaw_rad = float(yaw_rad)
        self._initial_yaw_rad = float(yaw_rad)
        self.vx_m_s = 0.0
        self.yaw_rate_rad_s = 0.0
        self.gyro_bias_z = 0.0
        self.roll_est = 0.0
        self.pitch_est = 0.0
        self.slip_est = 0.0

        self._stationary_samples = 0
        self._bias_sum = 0.0
        self._mag_tare_rad = None
        self._mag_tare_samples = 0
        self._mag_sin_sum = 0.0
        self._mag_cos_sum = 0.0
        self._filt_vl = 0.0
        self._filt_vr = 0.0

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def correct_row_offset(self, ideal_row_y_m: float, measured_world_offset_m: float, weight: float = 0.15) -> None:
        """Softly reconcile dead-reckoned Y with local ultrasonic/IR furrow offset."""
        y_meas = ideal_row_y_m + measured_world_offset_m
        self.y_m = (1.0 - weight) * self.y_m + weight * y_meas

    def step(self, dt_s: float, sensors: SensorFrame, cmd: ActuatorCommand) -> EstimatedState:
        """Fuse encoders and IMU into dead-reckoned pose."""
        if sensors.enc_valid:
            if self.vel_filter_tau_s > 0.0:
                alpha_v = dt_s / (dt_s + self.vel_filter_tau_s)
                self._filt_vl += alpha_v * (sensors.enc_vel_left_m_s - self._filt_vl)
                self._filt_vr += alpha_v * (sensors.enc_vel_right_m_s - self._filt_vr)
            else:
                self._filt_vl = sensors.enc_vel_left_m_s
                self._filt_vr = sensors.enc_vel_right_m_s

        v_wheel = 0.5 * (self._filt_vl + self._filt_vr)
        omega_odom = (self._filt_vr - self._filt_vl) / max(0.1, self.b_eff)

        # Apply longitudinal planting-slip compensation only when furrow tine is deployed
        s_nom = self.planting_slip_comp if (cmd.tine_deployed and abs(v_wheel) > 0.05) else 0.0
        self.slip_est = s_nom
        self.vx_m_s = v_wheel * (1.0 - s_nom)

        is_stationary = (
            abs(cmd.pwm_left) < 0.02
            and abs(cmd.pwm_right) < 0.02
            and abs(v_wheel) < 0.02
        )

        if sensors.imu_valid:
            if is_stationary and abs(float(sensors.gyro_rad_s[2])) < 0.04:
                self._stationary_samples += 1
                self._bias_sum += float(sensors.gyro_rad_s[2])
                self.gyro_bias_z = float(np.clip(self._bias_sum / self._stationary_samples, -0.03, 0.03))

                # Tare out static magnetometer hard-iron offset relative to AB-line start yaw
                if sensors.mag_yaw_rad is not None and not sensors.mag_disturbed:
                    diff = self._wrap(sensors.mag_yaw_rad - self._initial_yaw_rad)
                    self._mag_sin_sum += math.sin(diff)
                    self._mag_cos_sum += math.cos(diff)
                    self._mag_tare_samples += 1
                    self._mag_tare_rad = math.atan2(self._mag_sin_sum, self._mag_cos_sum)

            # Complementary pitch/roll from accelerometer (Mahony-style tilt estimate)
            ax, ay, az = sensors.accel_m_s2
            acc_pitch = math.atan2(-ax, math.hypot(ay, az) + 1e-6)
            acc_roll = math.atan2(ay, az + 1e-6)
            self.pitch_est = 0.96 * self.pitch_est + 0.04 * acc_pitch
            self.roll_est = 0.96 * self.roll_est + 0.04 * acc_roll

            # Yaw rate primarily from bias-corrected gyro, lightly blended with odom
            gz = float(sensors.gyro_rad_s[2]) - self.gyro_bias_z
            self.yaw_rate_rad_s = 0.95 * gz + 0.05 * omega_odom
        else:
            self.yaw_rate_rad_s = omega_odom

        # Integrate pose via midpoint kinematics
        if not is_stationary:
            yaw_mid = self.yaw_rad + 0.5 * self.yaw_rate_rad_s * dt_s
            self.x_m += self.vx_m_s * math.cos(yaw_mid) * dt_s
            self.y_m += self.vx_m_s * math.sin(yaw_mid) * dt_s
            self.yaw_rad = self._wrap(self.yaw_rad + self.yaw_rate_rad_s * dt_s)

        # Tare-compensated, motor-EMI-gated magnetometer fusion only during low-current/coasting
        # (prevents brushed-motor DC lead fields below sensor fault threshold from biasing yaw)
        low_motor_current = abs(cmd.pwm_left) < 0.08 and abs(cmd.pwm_right) < 0.08
        if (
            self.use_mag_gated
            and self._mag_tare_rad is not None
            and sensors.imu_valid
            and sensors.mag_yaw_rad is not None
            and not sensors.mag_disturbed
            and not is_stationary
            and low_motor_current
        ):
            mag_corrected = self._wrap(sensors.mag_yaw_rad - self._mag_tare_rad)
            innov = self._wrap(mag_corrected - self.yaw_rad)
            if abs(innov) < math.radians(15.0):
                self.yaw_rad = self._wrap(self.yaw_rad + self.mag_gain * innov)

        cov = np.diag([0.04 + 0.002 * sensors.t_s, 0.04 + 0.002 * sensors.t_s, 0.01])
        return EstimatedState(
            t_s=sensors.t_s,
            x_m=self.x_m,
            y_m=self.y_m,
            yaw_rad=self.yaw_rad,
            vx_m_s=self.vx_m_s,
            vy_m_s=0.0,
            yaw_rate_rad_s=self.yaw_rate_rad_s,
            slip_est=self.slip_est,
            gyro_bias_z=self.gyro_bias_z,
            covariance_xy_yaw=cov,
            healthy=True,
        )
