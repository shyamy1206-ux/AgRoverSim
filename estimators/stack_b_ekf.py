"""Stack B Error-State EKF (7-state) with Mahalanobis GNSS gating and slip-adaptive encoders."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import StateEstimator
from core.types import ActuatorCommand, EstimatedState, SensorFrame


class StackBErrorStateEKF(StateEstimator):
    """7-state EKF for Raspberry Pi 4 + ESP32.

    Nominal state:
      x = [x_m, y_m, yaw_rad, v_x, b_gz, s_L, s_R]^T
    where:
      x_m, y_m : plot position [m]
      yaw_rad  : heading [rad]
      v_x      : forward ground speed [m/s]
      b_gz     : Z-axis gyro bias [rad/s]
      s_L, s_R : left/right wheel speed scale factors (~1.0, absorb tire diameter & slip)

    Fuses:
      - Gyro + Accel (prediction + tilt/slip indicator)
      - Wheel encoders (slip-adaptive covariance)
      - Tare-compensated, motor-current-gated magnetometer
      - Low-weight GNSS with chi-square Mahalanobis gating (rejects multipath outliers)
      - Local row-offset from ultrasonic/IR and camera (with wrong-row gating)
    """

    def __init__(
        self,
        track_width_m: float = 0.46,
        effective_track_mult: float = 1.35,
        gnss_cep_m: float = 2.5,
        mag_gain_std_rad: float = 0.08,
    ) -> None:
        self.track_width_m = float(track_width_m)
        self.b_eff = self.track_width_m * float(effective_track_mult)
        self.gnss_sigma_base = float(gnss_cep_m) / 1.1774
        self.mag_std = float(mag_gain_std_rad)

        self.x = np.zeros(7, dtype=float)
        self.P = np.eye(7, dtype=float)
        self.nis = 0.0
        self.slip_est = 0.0
        self.yaw_rate_rad_s = 0.0

        self._stationary_samples = 0
        self._bias_sum = 0.0
        self._mag_tare_rad: float | None = None
        self._mag_sin_sum = 0.0
        self._mag_cos_sum = 0.0
        self._initial_yaw_rad = 0.0
        self._roll_est = 0.0
        self._pitch_est = 0.0
        self._mag_post_init_n = 0
        self._mag_cal_n = 0
        self._mag_cal_err_sum = 0.0
        self._mag_cal_isum_sum = 0.0
        self._mag_cal_idiff_sum = 0.0
        self._mag_emi_ready = False
        self._mag_emi_k = 0.0
        self._mag_cal_idiff_mean = 0.0
        self._emi_w = np.zeros(2, dtype=float)
        self._emi_P = np.diag([0.12 ** 2, 0.12 ** 2])
        self._enc_acc_dyaw = 0.0
        self._enc_acc_gyr = 0.0
        self._enc_acc_t = 0.0
        self._cam_rej_buf: list[float] = []
        self._rng_rej_buf: list[float] = []

        # Active row context set by planner/stack for row-relative measurement update
        self.active_row_y_m: float | None = None
        self.active_row_yaw_rad: float = 0.0

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self.x = np.array([x_m, y_m, yaw_rad, 0.0, 0.0, 1.0, 1.0], dtype=float)
        self._initial_yaw_rad = float(yaw_rad)
        self.P = np.diag([0.015, 0.015, 0.004, 0.05, 1e-4, 4e-4, 4e-4])
        self.nis = 0.0
        self.slip_est = 0.0
        self.yaw_rate_rad_s = 0.0

        self._stationary_samples = 0
        self._bias_sum = 0.0
        self._mag_tare_rad = None
        self._mag_sin_sum = 0.0
        self._mag_cos_sum = 0.0
        self._roll_est = 0.0
        self._pitch_est = 0.0
        self._mag_post_init_n = 0
        self._mag_cal_n = 0
        self._mag_cal_err_sum = 0.0
        self._mag_cal_isum_sum = 0.0
        self._mag_cal_idiff_sum = 0.0
        self._mag_emi_ready = False
        self._mag_emi_k = 0.0
        self._mag_cal_idiff_mean = 0.0
        self._emi_w = np.zeros(2, dtype=float)
        self._emi_P = np.diag([0.12 ** 2, 0.12 ** 2])
        self._enc_acc_dyaw = 0.0
        self._enc_acc_gyr = 0.0
        self._enc_acc_t = 0.0
        self._cam_rej_buf.clear()
        self._rng_rej_buf.clear()
        self.active_row_y_m = None
        self.active_row_yaw_rad = 0.0

    def set_row_reference(self, row_y_m: float | None, row_yaw_rad: float) -> None:
        """Supply current target row centerline Y and direction for row-relative updates."""
        if row_y_m != self.active_row_y_m:
            self._cam_rej_buf.clear()
            self._rng_rej_buf.clear()
        self.active_row_y_m = row_y_m
        self.active_row_yaw_rad = float(row_yaw_rad)

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _ekf_update(
        self,
        z_innov: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        gate_chi2: float | None = None,
        zero_attitude_gain: bool = False,
    ) -> bool:
        """Standard Joseph-form EKF measurement update with optional Mahalanobis gate."""
        S = H @ self.P @ H.T + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False

        d2 = float(z_innov.T @ S_inv @ z_innov)
        self.nis = d2
        if gate_chi2 is not None and d2 > gate_chi2:
            return False

        K = self.P @ H.T @ S_inv
        if zero_attitude_gain:
            # Coarse GNSS should bound (x, y) without corrupting low-noise gyro yaw/bias
            K[2, :] = 0.0
            K[4, :] = 0.0

        self.x = self.x + K @ z_innov
        self.x[2] = self._wrap(self.x[2])
        # Constrain wheel scale factors symmetrically (s_L + s_R == 2.0) so mean speed never drifts
        delta_s = float(np.clip(0.5 * (self.x[6] - self.x[5]), -0.10, 0.10))
        self.x[5] = 1.0 - delta_s
        self.x[6] = 1.0 + delta_s

        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def step(self, dt_s: float, sensors: SensorFrame, cmd: ActuatorCommand) -> EstimatedState:
        """Run EKF prediction (IMU + kinematics) and asynchronous measurement updates."""
        px, py, yaw, vx, b_gz, s_l, s_r = self.x

        is_stationary = (
            abs(cmd.pwm_left) < 0.02
            and abs(cmd.pwm_right) < 0.02
            and abs(vx) < 0.02
        )

        # 1. Stationary calibration during INIT / pauses (guard against non-stationary spikes)
        if sensors.imu_valid and is_stationary and abs(float(sensors.gyro_rad_s[2])) < 0.04:
            self._stationary_samples += 1
            self._bias_sum += float(sensors.gyro_rad_s[2])
            self.x[4] = float(np.clip(self._bias_sum / self._stationary_samples, -0.03, 0.03))
            b_gz = self.x[4]
            if sensors.mag_yaw_rad is not None and not sensors.mag_disturbed:
                diff = self._wrap(sensors.mag_yaw_rad - self._initial_yaw_rad)
                self._mag_sin_sum += math.sin(diff)
                self._mag_cos_sum += math.cos(diff)
                self._mag_tare_rad = math.atan2(self._mag_sin_sum, self._mag_cos_sum)

        # 2. Prediction step using bias-corrected gyro & longitudinal accel/drag model
        if sensors.imu_valid:
            omega = float(sensors.gyro_rad_s[2]) - b_gz
            acc_roll = math.atan2(float(sensors.accel_m_s2[1]), float(sensors.accel_m_s2[2]) + 1e-6)
            acc_pitch = math.atan2(
                float(sensors.accel_m_s2[0]),
                math.hypot(float(sensors.accel_m_s2[1]), float(sensors.accel_m_s2[2])) + 1e-6,
            )
            self._roll_est = 0.94 * self._roll_est + 0.06 * acc_roll
            self._pitch_est = 0.94 * self._pitch_est + 0.06 * acc_pitch
        elif sensors.enc_valid:
            omega = (s_r * sensors.enc_vel_right_m_s - s_l * sensors.enc_vel_left_m_s) / self.b_eff
        else:
            omega = 0.0
        self.yaw_rate_rad_s = omega

        # Estimate side-slope lateral crab velocity from IMU roll when driving
        vy_crab = (
            -0.20 * math.sin(self._roll_est) * max(0.25, abs(vx))
            if (not is_stationary and abs(self._roll_est) > math.radians(0.15))
            else 0.0
        )

        if not is_stationary:
            yaw_mid = yaw + 0.5 * omega * dt_s
            px_new = px + (vx * math.cos(yaw_mid) - vy_crab * math.sin(yaw_mid)) * dt_s
            py_new = py + (vx * math.sin(yaw_mid) + vy_crab * math.cos(yaw_mid)) * dt_s
            yaw_new = self._wrap(yaw + omega * dt_s)
            # Mild velocity process damping toward previous velocity
            vx_new = vx
        else:
            px_new, py_new, yaw_new, vx_new = px, py, yaw, 0.0

        self.x[0], self.x[1], self.x[2], self.x[3] = px_new, py_new, yaw_new, vx_new

        # State transition Jacobian F = d(f)/dx
        F = np.eye(7)
        if not is_stationary:
            F[0, 2] = -vx * math.sin(yaw) * dt_s
            F[0, 3] = math.cos(yaw) * dt_s
            F[1, 2] = vx * math.cos(yaw) * dt_s
            F[1, 3] = math.sin(yaw) * dt_s
            F[2, 4] = -dt_s

        # Process noise Q (continuous-time random walk scales linearly with dt_s)
        q_pos = (0.045 * max(0.15, abs(vx))) ** 2 * dt_s + (0.015 * dt_s) ** 2
        q_yaw = (0.0015 ** 2) * dt_s
        q_vx = (0.20 ** 2) * dt_s if not is_stationary else (0.02 * dt_s) ** 2
        Q = np.diag([q_pos, q_pos, q_yaw, q_vx, (3e-5 ** 2) * dt_s, 1e-7 * dt_s, 1e-7 * dt_s])
        self.P = F @ self.P @ F.T + Q

        # 3. Slip-adaptive Wheel Encoder Update
        if sensors.enc_valid and not is_stationary:
            vl_raw = sensors.enc_vel_left_m_s
            vr_raw = sensors.enc_vel_right_m_s
            v_enc = 0.5 * (s_l * vl_raw + s_r * vr_raw)
            omega_enc = (s_r * vr_raw - s_l * vl_raw) / self.b_eff

            # Slip indicator: longitudinal tine draft (~8%) + uphill pitch slip + skid turn scrub
            yaw_rate_gap = abs(omega_enc - omega)
            tine_slip_bias = 0.08 if cmd.tine_deployed else 0.015
            uphill_slip = 0.65 * max(0.0, math.sin(self._pitch_est)) if cmd.tine_deployed else 0.0
            long_slip = min(0.25, tine_slip_bias + uphill_slip)
            turn_slip = min(0.65, 0.35 * max(0.0, abs(omega) - 0.15) + 0.35 * yaw_rate_gap)
            slip_ind = min(0.85, long_slip + turn_slip)
            self.slip_est = slip_ind

            # Attenuate encoder speed during tined/uphill planting & tight skid turns; inflate R_enc
            v_meas = v_enc * (1.0 - long_slip) * (1.0 - turn_slip)
            r_v = (0.035 + 0.45 * slip_ind) ** 2
            H_v = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
            # Decouple encoder speed residuals from attitude/gyro-bias so turn slip cannot corrupt yaw
            self._ekf_update(
                np.array([v_meas - self.x[3]]),
                H_v,
                np.array([[r_v]]),
                gate_chi2=16.0,
                zero_attitude_gain=True,
            )

            # Calibrate differential wheel scale (s_R - s_L) against gyro during straight driving
            if sensors.imu_valid and abs(omega) < 0.12 and abs(v_enc) > 0.25:
                H_w = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, -vl_raw / self.b_eff, vr_raw / self.b_eff]])
                self._ekf_update(
                    np.array([omega - omega_enc]),
                    H_w,
                    np.array([[0.08 ** 2]]),
                    gate_chi2=9.0,
                    zero_attitude_gain=True,
                )

        # 4. Motor-Current-Compensated & Low-Current Gated Magnetometer Update
        low_cur = abs(cmd.pwm_left) < 0.08 and abs(cmd.pwm_right) < 0.08
        has_cur = (
            sensors.motor_current_left_a is not None
            and sensors.motor_current_right_a is not None
        )
        if (
            self._mag_tare_rad is not None
            and sensors.imu_valid
            and sensors.mag_yaw_rad is not None
            and not is_stationary
        ):
            if low_cur and not sensors.mag_disturbed:
                mag_corr = self._wrap(sensors.mag_yaw_rad - self._mag_tare_rad)
                innov_m = np.array([self._wrap(mag_corr - self.x[2])])
                H_m = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
                self._ekf_update(innov_m, H_m, np.array([[self.mag_std ** 2]]), gate_chi2=6.63)
            elif has_cur:
                self._mag_post_init_n += 1
                i_l = float(sensors.motor_current_left_a)  # type: ignore[arg-type]
                i_r = float(sensors.motor_current_right_a)  # type: ignore[arg-type]
                i_sum = i_l + i_r
                i_diff = i_l - i_r
                if not self._mag_emi_ready:
                    # Fit 2-parameter motor EMI (w_sum * i_sum + w_diff * i_diff) via 2x2 RLS
                    # after 0.6 s straight run-up while driving (>0.14 m/s) during S-turn excitation
                    if self._mag_post_init_n > 30 and abs(self.x[3]) > 0.14 and i_sum > 1.2:
                        e_mag = self._wrap(self._wrap(sensors.mag_yaw_rad - self._mag_tare_rad) - self.x[2])
                        if abs(e_mag) < math.radians(25.0):
                            phi = np.array([i_sum, i_diff], dtype=float)
                            r_rls = 0.03 ** 2
                            denom = r_rls + float(phi @ self._emi_P @ phi)
                            k_rls = (self._emi_P @ phi) / denom
                            self._emi_w = self._emi_w + k_rls * (e_mag - float(phi @ self._emi_w))
                            self._emi_P = self._emi_P - np.outer(k_rls, phi) @ self._emi_P
                            self._mag_cal_n += 1
                            self._mag_cal_idiff_sum += i_diff
                            if self._mag_cal_n >= 80:
                                self._mag_emi_k = float(self._emi_w[0])
                                self._mag_cal_idiff_mean = self._mag_cal_idiff_sum / self._mag_cal_n
                                self._mag_emi_ready = True
                elif abs(self.x[3]) > 0.25 and abs(omega) < 0.10 and i_sum > 1.0 and abs(i_diff) < 3.5:
                    emi_est = float(self._emi_w[0] * i_sum + self._emi_w[1] * i_diff)
                    mag_corr = self._wrap(sensors.mag_yaw_rad - self._mag_tare_rad - emi_est)
                    innov_val = self._wrap(mag_corr - self.x[2])
                    if abs(innov_val) < math.radians(6.0):
                        H_m = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
                        self._ekf_update(
                            np.array([innov_val]),
                            H_m,
                            np.array([[math.radians(2.5) ** 2]]),
                            gate_chi2=6.63,
                        )

        # 5. Low-weight GNSS Update with Mahalanobis Gating (bounds long-term drift)
        # Coarse 2.5 m GNSS bounds along-track X (~5.3 m sigma) while keeping lateral Y very
        # low-weight (~25 m sigma) so correlated GNSS bias never pulls an 80 s pass off the AB line.
        if sensors.gnss_valid:
            is_coarse = self.gnss_sigma_base > 0.2
            hdop = max(0.8, sensors.gnss_hdop)
            if is_coarse:
                sig_gx = self.gnss_sigma_base * hdop * 2.5
                sig_gy = 25.0 * hdop
            else:
                sig_gx = self.gnss_sigma_base * hdop
                sig_gy = self.gnss_sigma_base * hdop
            R_g = np.diag([sig_gx ** 2, sig_gy ** 2])
            H_g = np.zeros((2, 7))
            H_g[0, 0] = 1.0
            H_g[1, 1] = 1.0
            innov_g = np.array([sensors.gnss_x_m - self.x[0], sensors.gnss_y_m - self.x[1]])
            self._ekf_update(innov_g, H_g, R_g, gate_chi2=9.21, zero_attitude_gain=is_coarse)

        # 6. Local Row-Relative Update (Ultrasonic/IR and/or Camera)
        if self.active_row_y_m is not None:
            if sensors.range_valid and sensors.row_offset_range_m is not None:
                y_meas = self.active_row_y_m + sensors.row_offset_range_m
                H_r = np.zeros((1, 7))
                H_r[0, 1] = 1.0
                rng_ok = self._ekf_update(np.array([y_meas - self.x[1]]), H_r, np.array([[0.025 ** 2]]), gate_chi2=9.21)
                if rng_ok:
                    self._rng_rej_buf.clear()
                else:
                    self._rng_rej_buf.append(y_meas)
                    if len(self._rng_rej_buf) > 5:
                        self._rng_rej_buf.pop(0)
                    if len(self._rng_rej_buf) >= 4 and (max(self._rng_rej_buf) - min(self._rng_rej_buf)) < 0.12:
                        self.P[1, 1] = max(self.P[1, 1], ((y_meas - self.x[1]) ** 2) / 3.0)
                        self._ekf_update(np.array([y_meas - self.x[1]]), H_r, np.array([[0.08 ** 2]]), gate_chi2=None)
                        self._rng_rej_buf.clear()

            if (
                sensors.cam_valid
                and sensors.cam_row_offset_m is not None
                and sensors.cam_confidence > 0.25
            ):
                y_cam = self.active_row_y_m + sensors.cam_row_offset_m
                sig_y_cam = 0.015 / max(0.3, sensors.cam_confidence)
                H_c = np.zeros((1, 7))
                H_c[0, 1] = 1.0
                accepted = self._ekf_update(
                    np.array([y_cam - self.x[1]]), H_c, np.array([[sig_y_cam ** 2]]), gate_chi2=9.21
                )
                if accepted:
                    self._cam_rej_buf.clear()
                else:
                    self._cam_rej_buf.append(y_cam)
                    if len(self._cam_rej_buf) > 4:
                        self._cam_rej_buf.pop(0)
                    if len(self._cam_rej_buf) >= 3 and (max(self._cam_rej_buf) - min(self._cam_rej_buf)) < 0.18:
                        # 3+ mutually consistent detections confirm lateral shift rather than wrong-row glitch
                        self.P[1, 1] = max(self.P[1, 1], ((y_cam - self.x[1]) ** 2) / 3.0)
                        accepted = self._ekf_update(
                            np.array([y_cam - self.x[1]]),
                            H_c,
                            np.array([[max(sig_y_cam, 0.06) ** 2]]),
                            gate_chi2=None,
                        )
                        self._cam_rej_buf.clear()
                if accepted and sensors.cam_heading_err_rad is not None:
                    # Camera heading error is relative to AB-line heading (0 rad)
                    yaw_cam = self._wrap(sensors.cam_heading_err_rad)
                    # Only fuse camera heading when driving near AB heading (not mid-U-turn)
                    if abs(self._wrap(yaw_cam - self.x[2])) < math.radians(25.0):
                        H_cy = np.zeros((1, 7))
                        H_cy[0, 2] = 1.0
                        self._ekf_update(
                            np.array([self._wrap(yaw_cam - self.x[2])]),
                            H_cy,
                            np.array([[math.radians(2.5) ** 2]]),
                            gate_chi2=6.63,
                        )

        return EstimatedState(
            t_s=sensors.t_s,
            x_m=float(self.x[0]),
            y_m=float(self.x[1]),
            yaw_rad=float(self.x[2]),
            vx_m_s=float(self.x[3]),
            vy_m_s=0.0,
            yaw_rate_rad_s=float(self.yaw_rate_rad_s),
            slip_est=float(self.slip_est),
            gyro_bias_z=float(self.x[4]),
            covariance_xy_yaw=self.P[:3, :3].copy(),
            nis=float(self.nis),
            healthy=True,
        )
