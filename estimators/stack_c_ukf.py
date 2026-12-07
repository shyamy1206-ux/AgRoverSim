"""Stack C Unscented Kalman Filter (UKF) with online slip, crab, and motor-EMI estimation."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import StateEstimator
from core.types import ActuatorCommand, EstimatedState, SensorFrame


class StackCUKFEstimator(StateEstimator):
    """8-state scaled UKF: [x_m, y_m, yaw_rad, v_x, slip_eff, b_gz, s_L, s_R].

    Fuses wheel encoders (adaptive slip & speed), IMU gyro + accel tilt/pitch/roll,
    motor-current-compensated magnetometer (2x2 RLS during pre-row maneuver),
    row-relative ultrasonic/IR & vision camera offsets/headings, and GNSS/RTK.
    """

    N = 8

    def __init__(
        self,
        track_width_m: float = 0.46,
        effective_track_mult: float = 1.35,
        gnss_sigma_base_m: float = 2.5,
        init_stationary_s: float = 1.5,
        cam_std_m: float = 0.030,
        cam_hdg_std_rad: float = math.radians(2.2),
        range_std_m: float = 0.030,
        mag_std_rad: float = math.radians(2.8),
        ukf_alpha: float = 0.25,
        ukf_beta: float = 2.0,
        ukf_kappa: float = 0.0,
    ) -> None:
        self.track_width_m = float(track_width_m)
        self.b_eff = float(track_width_m) * float(effective_track_mult)
        self.gnss_sigma_base = float(gnss_sigma_base_m)
        self.init_stationary_s = float(init_stationary_s)
        self.cam_std = float(cam_std_m)
        self.cam_hdg_std = float(cam_hdg_std_rad)
        self.range_std = float(range_std_m)
        self.mag_std = float(mag_std_rad)

        # Scaled Unscented Transform weights (Wan & van der Merwe)
        n = self.N
        lam = (ukf_alpha ** 2) * (n + ukf_kappa) - n
        self._gamma = math.sqrt(max(1e-6, n + lam))
        self._wm = np.full(2 * n + 1, 0.5 / (n + lam), dtype=float)
        self._wc = np.full(2 * n + 1, 0.5 / (n + lam), dtype=float)
        self._wm[0] = lam / (n + lam)
        self._wc[0] = lam / (n + lam) + (1.0 - ukf_alpha ** 2 + ukf_beta)

        self.x = np.zeros(n, dtype=float)
        self.P = np.eye(n, dtype=float)
        self.nis = 0.0
        self.slip_est = 0.0
        self.yaw_rate_rad_s = 0.0
        self.roll_est_rad = 0.0
        self.pitch_est_rad = 0.0
        self._moisture_est = 0.15
        self._has_soil_probe = False
        self._initial_yaw_rad = 0.0

        # Initialization, tilt, and 2x2 RLS motor-EMI calibration buffers
        self._stationary_samples = 0
        self._bias_sum = 0.0
        self._mag_tare_rad: float | None = None
        self._mag_sin_sum = 0.0
        self._mag_cos_sum = 0.0
        self._mag_post_init_n = 0
        self._mag_cal_n = 0
        self._mag_cal_idiff_sum = 0.0
        self._mag_emi_ready = False
        self._mag_emi_k = 0.0
        self._mag_cal_idiff_mean = 0.0
        self._emi_w = np.zeros(2, dtype=float)
        self._emi_P = np.diag([0.12 ** 2, 0.12 ** 2])

        # Multi-sample consistency buffers for row-relative lockout recovery
        self._cam_rej_buf: list[float] = []
        self._rng_rej_buf: list[float] = []

        self.active_row_y_m: float | None = None
        self.active_row_yaw_rad: float = 0.0

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self.x = np.array([x_m, y_m, yaw_rad, 0.0, 0.05, 0.0, 1.0, 1.0], dtype=float)
        self._initial_yaw_rad = float(yaw_rad)
        self.P = np.diag([0.015, 0.015, 0.004, 0.05, 0.01, 1e-4, 4e-4, 4e-4])
        self.nis = 0.0
        self.slip_est = 0.0
        self.yaw_rate_rad_s = 0.0
        self.roll_est_rad = 0.0
        self.pitch_est_rad = 0.0
        self._moisture_est = 0.15
        self._has_soil_probe = False

        self._stationary_samples = 0
        self._bias_sum = 0.0
        self._mag_tare_rad = None
        self._mag_sin_sum = 0.0
        self._mag_cos_sum = 0.0
        self._mag_post_init_n = 0
        self._mag_cal_n = 0
        self._mag_cal_idiff_sum = 0.0
        self._mag_emi_ready = False
        self._mag_emi_k = 0.0
        self._mag_cal_idiff_mean = 0.0
        self._emi_w = np.zeros(2, dtype=float)
        self._emi_P = np.diag([0.12 ** 2, 0.12 ** 2])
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

    def _sigma_points(self) -> np.ndarray:
        """Generate 2N+1 scaled sigma points from (self.x, self.P)."""
        P_sym = 0.5 * (self.P + self.P.T)
        # Ensure strict positive definiteness via small jitter escalation if needed
        L = None
        for jitter in (1e-10, 1e-8, 1e-6, 1e-4):
            try:
                L = np.linalg.cholesky(P_sym + jitter * np.eye(self.N))
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            eigvals, eigvecs = np.linalg.eigh(P_sym)
            eigvals = np.maximum(eigvals, 1e-6)
            L = eigvecs @ np.diag(np.sqrt(eigvals))

        pts = np.empty((2 * self.N + 1, self.N), dtype=float)
        pts[0] = self.x
        scaled = self._gamma * L
        for i in range(self.N):
            pts[1 + i] = self.x + scaled[:, i]
            pts[1 + self.N + i] = self.x - scaled[:, i]
            pts[1 + i, 2] = self._wrap(pts[1 + i, 2])
            pts[1 + self.N + i, 2] = self._wrap(pts[1 + self.N + i, 2])
        return pts

    def _ukf_linear_update(
        self,
        innov: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        gate_chi2: float = 9.21,
        zero_attitude_gain: bool = False,
    ) -> bool:
        """Mahalanobis-gated measurement update in standard Joseph/Kalman form."""
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        d2 = float(innov.T @ S_inv @ innov)
        self.nis = d2
        if d2 > gate_chi2:
            return False
        K = self.P @ H.T @ S_inv
        if zero_attitude_gain:
            # Decouple slip/velocity/coarse-GNSS updates from yaw & gyro bias
            K[2, :] = 0.0
            K[5, :] = 0.0
        self.x = self.x + K @ innov
        self.x[2] = self._wrap(self.x[2])
        self.x[4] = float(np.clip(self.x[4], 0.0, 0.75))
        self.x[6] = float(np.clip(self.x[6], 0.85, 1.15))
        self.x[7] = float(np.clip(self.x[7], 0.85, 1.15))
        I_KH = np.eye(self.N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def _ukf_predict(
        self,
        dt_s: float,
        gyro_raw: float,
        roll_est: float,
        is_stationary: bool,
    ) -> None:
        """Unscented transform through nonlinear bicycle/crab kinematics."""
        pts = self._sigma_points()
        Y = np.empty_like(pts)
        has_crab = (not is_stationary) and (abs(roll_est) > math.radians(0.15))
        sin_roll = math.sin(roll_est)

        for k in range(pts.shape[0]):
            px, py, yaw, vx, slip_eff, bgz, s_l, s_r = pts[k]
            if is_stationary:
                Y[k] = np.array([px, py, yaw, 0.0, slip_eff, bgz, s_l, s_r], dtype=float)
            else:
                omega_k = gyro_raw - bgz
                yaw_mid = yaw + 0.5 * omega_k * dt_s
                v_crab = -0.207 * sin_roll * max(0.25, abs(vx)) if has_crab else 0.0
                px_new = px + (vx * math.cos(yaw_mid) - v_crab * math.sin(yaw_mid)) * dt_s
                py_new = py + (vx * math.sin(yaw_mid) + v_crab * math.cos(yaw_mid)) * dt_s
                yaw_new = self._wrap(yaw + omega_k * dt_s)
                Y[k] = np.array(
                    [px_new, py_new, yaw_new, vx, slip_eff, bgz, s_l, s_r], dtype=float
                )

        # Compute weighted mean with circular mean for yaw (index 2)
        x_pred = np.sum(self._wm[:, None] * Y, axis=0)
        s_yaw = float(np.sum(self._wm * np.sin(Y[:, 2])))
        c_yaw = float(np.sum(self._wm * np.cos(Y[:, 2])))
        x_pred[2] = math.atan2(s_yaw, c_yaw)

        vx_abs = abs(float(x_pred[3]))
        q_pos = (0.042 * max(0.15, vx_abs)) ** 2 * dt_s + (0.015 * dt_s) ** 2
        q_yaw = (0.0014 ** 2) * dt_s
        q_vx = (0.18 ** 2) * dt_s if not is_stationary else (0.02 * dt_s) ** 2
        q_slip = (0.04 ** 2) * dt_s if not is_stationary else 1e-6 * dt_s
        Q = np.diag([q_pos, q_pos, q_yaw, q_vx, q_slip, (3e-5 ** 2) * dt_s, 1e-7 * dt_s, 1e-7 * dt_s])

        P_pred = Q.copy()
        for k in range(Y.shape[0]):
            dx = Y[k] - x_pred
            dx[2] = self._wrap(dx[2])
            P_pred += self._wc[k] * np.outer(dx, dx)

        self.x = x_pred
        self.x[2] = self._wrap(self.x[2])
        self.P = 0.5 * (P_pred + P_pred.T)

    def step(self, dt_s: float, sensors: SensorFrame, cmd: ActuatorCommand) -> EstimatedState:
        """Execute one 50 Hz UKF predict + multi-sensor measurement update cycle."""
        # 1. Stationary init window: calibrate gyro bias, mag tare, and gravity roll/pitch
        is_stationary = (
            abs(cmd.pwm_left) < 0.02
            and abs(cmd.pwm_right) < 0.02
            and abs(sensors.enc_vel_left_m_s) < 0.02
            and abs(sensors.enc_vel_right_m_s) < 0.02
        )
        if is_stationary and sensors.imu_valid:
            self._stationary_samples += 1
            self._bias_sum += float(sensors.gyro_rad_s[2])
            self.x[5] = self._bias_sum / self._stationary_samples
            if self._stationary_samples >= 20:
                self.P[5, 5] = min(float(self.P[5, 5]), 0.0012 ** 2)
            if sensors.mag_yaw_rad is not None and not sensors.mag_disturbed:
                self._mag_sin_sum += math.sin(sensors.mag_yaw_rad)
                self._mag_cos_sum += math.cos(sensors.mag_yaw_rad)
                self._mag_tare_rad = self._wrap(
                    math.atan2(self._mag_sin_sum, self._mag_cos_sum) - self._initial_yaw_rad
                )

        # Estimate roll and pitch continuously from IMU specific force (g_y = -g*sin(roll) => ay = +g*sin(roll))
        if sensors.imu_valid:
            ax, ay, az = float(sensors.accel_m_s2[0]), float(sensors.accel_m_s2[1]), float(sensors.accel_m_s2[2])
            acc_roll = math.atan2(ay, max(0.5, az))
            acc_pitch = math.atan2(ax, max(0.5, math.hypot(ay, az)))
            self.roll_est_rad = 0.94 * self.roll_est_rad + 0.06 * acc_roll
            self.pitch_est_rad = 0.94 * self.pitch_est_rad + 0.06 * acc_pitch

        if sensors.soil_probe_valid:
            if not self._has_soil_probe:
                self._moisture_est = sensors.measured_moisture
                self._has_soil_probe = True
            else:
                self._moisture_est = 0.80 * self._moisture_est + 0.20 * sensors.measured_moisture

        gyro_raw = float(sensors.gyro_rad_s[2]) if sensors.imu_valid else float(self.x[5])
        if sensors.imu_valid:
            omega = gyro_raw - float(self.x[5])
        elif sensors.enc_valid:
            omega = (
                float(self.x[7]) * sensors.enc_vel_right_m_s
                - float(self.x[6]) * sensors.enc_vel_left_m_s
            ) / self.b_eff
            gyro_raw = omega + float(self.x[5])
        else:
            omega = 0.0
        self.yaw_rate_rad_s = omega

        # 2. Nonlinear UKF Sigma-Point Prediction
        self._ukf_predict(dt_s, gyro_raw=gyro_raw, roll_est=self.roll_est_rad, is_stationary=is_stationary)

        # 3. Slip-adaptive Wheel Encoder & Online Slip-State Update
        if sensors.enc_valid and not is_stationary:
            vl_raw = sensors.enc_vel_left_m_s
            vr_raw = sensors.enc_vel_right_m_s
            s_l, s_r = float(self.x[6]), float(self.x[7])
            v_enc = 0.5 * (s_l * vl_raw + s_r * vr_raw)
            omega_enc = (s_r * vr_raw - s_l * vl_raw) / self.b_eff

            yaw_rate_gap = abs(omega_enc - omega)
            tine_slip_bias = 0.08 if cmd.tine_deployed else 0.015
            wet_slip_bias = (
                min(0.45, 2.2 * max(0.0, self._moisture_est - 0.20))
                if cmd.tine_deployed
                else min(0.35, 1.6 * max(0.0, self._moisture_est - 0.20))
            )
            uphill_slip = (0.65 if cmd.tine_deployed else 0.55) * max(0.0, math.sin(self.pitch_est_rad))
            long_slip_prior = min(0.58, tine_slip_bias + wet_slip_bias + uphill_slip)
            turn_slip = min(0.65, 0.35 * max(0.0, abs(omega) - 0.15) + 0.35 * yaw_rate_gap)

            # Update slip_eff gently toward terramechanics + pitch prior (allows GNSS/accel override on clay)
            H_slip = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
            self._ukf_linear_update(
                np.array([long_slip_prior - float(self.x[4])]),
                H_slip,
                np.array([[0.09 ** 2]]),
                gate_chi2=16.0,
                zero_attitude_gain=True,
            )

            slip_eff = float(self.x[4])
            slip_ind = min(0.85, slip_eff + turn_slip)
            self.slip_est = slip_ind

            # Update velocity state x[3] directly without coupling residuals back into slip_eff
            v_meas = v_enc * (1.0 - slip_eff) * (1.0 - turn_slip)
            r_v = (0.035 + 0.45 * slip_ind) ** 2
            H_v = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
            self._ukf_linear_update(
                np.array([v_meas - float(self.x[3])]),
                H_v,
                np.array([[r_v]]),
                gate_chi2=16.0,
                zero_attitude_gain=True,
            )

            # Differential wheel scale calibration (s_R - s_L) during straight driving
            if sensors.imu_valid and abs(omega) < 0.12 and abs(v_enc) > 0.25:
                H_w = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -vl_raw / self.b_eff, vr_raw / self.b_eff]])
                if self._ukf_linear_update(
                    np.array([omega - omega_enc]),
                    H_w,
                    np.array([[0.08 ** 2]]),
                    gate_chi2=9.0,
                    zero_attitude_gain=True,
                ):
                    # Keep common-mode scale centered at 1.0 so differential calibration never double-counts slip
                    s_mean = 0.5 * (float(self.x[6]) + float(self.x[7]))
                    if s_mean > 0.5:
                        self.x[6] = float(self.x[6]) / s_mean
                        self.x[7] = float(self.x[7]) / s_mean

        # 4. Motor-Current-Compensated & Low-Current Gated Magnetometer Update
        low_cur = abs(cmd.pwm_left) < 0.02 and abs(cmd.pwm_right) < 0.02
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
                H_m = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                self._ukf_linear_update(
                    np.array([self._wrap(mag_corr - float(self.x[2]))]),
                    H_m,
                    np.array([[self.mag_std ** 2]]),
                    gate_chi2=6.63,
                )
            elif has_cur:
                self._mag_post_init_n += 1
                i_l = float(sensors.motor_current_left_a)  # type: ignore[arg-type]
                i_r = float(sensors.motor_current_right_a)  # type: ignore[arg-type]
                i_sum = i_l + i_r
                i_diff = i_l - i_r
                if not self._mag_emi_ready:
                    if self._mag_post_init_n > 30 and abs(float(self.x[3])) > 0.14 and i_sum > 1.2:
                        e_mag = self._wrap(self._wrap(sensors.mag_yaw_rad - self._mag_tare_rad) - float(self.x[2]))
                        if abs(e_mag) < math.radians(25.0):
                            phi = np.array([i_sum, i_diff], dtype=float)
                            r_rls = 0.03 ** 2
                            denom = r_rls + float(phi @ self._emi_P @ phi)
                            k_rls = (self._emi_P @ phi) / denom
                            self._emi_w = self._emi_w + k_rls * (e_mag - float(phi @ self._emi_w))
                            self._emi_P = self._emi_P - np.outer(k_rls, phi) @ self._emi_P
                            self._mag_cal_n += 1
                            self._mag_cal_idiff_sum += i_diff
                            if self._mag_cal_n >= 95:
                                self._mag_emi_k = float(self._emi_w[0])
                                self._mag_cal_idiff_mean = self._mag_cal_idiff_sum / self._mag_cal_n
                                self._mag_emi_ready = True
                elif abs(float(self.x[3])) > 0.25 and abs(omega) < 0.10 and i_sum > 1.0 and abs(i_diff) < 3.5:
                    emi_est = float(self._emi_w[0] * i_sum + self._emi_w[1] * i_diff)
                    mag_corr = self._wrap(sensors.mag_yaw_rad - self._mag_tare_rad - emi_est)
                    innov_val = self._wrap(mag_corr - float(self.x[2]))
                    if abs(innov_val) < math.radians(6.0):
                        H_m = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                        self._ukf_linear_update(
                            np.array([innov_val]),
                            H_m,
                            np.array([[math.radians(2.5) ** 2]]),
                            gate_chi2=6.63,
                        )

        # 5. GNSS / RTK Update
        if sensors.gnss_valid:
            is_coarse = self.gnss_sigma_base > 0.2
            hdop = max(0.8, sensors.gnss_hdop)
            if is_coarse:
                sig_gx = self.gnss_sigma_base * hdop * 2.5
                sig_gy = 25.0 * hdop
            else:
                sig_gx = max(0.02, self.gnss_sigma_base * hdop * 1.4)
                sig_gy = sig_gx
            innov_g = np.array([sensors.gnss_x_m - float(self.x[0]), sensors.gnss_y_m - float(self.x[1])])
            H_g = np.array([
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            R_g = np.diag([sig_gx ** 2, sig_gy ** 2])
            self._ukf_linear_update(
                innov_g,
                H_g,
                R_g,
                gate_chi2=13.82 if not is_coarse else 9.21,
                zero_attitude_gain=is_coarse,
            )

        # 6. Row-Relative Range & Vision Updates (only during active row alignment)
        if self.active_row_y_m is not None:
            if sensors.range_valid and sensors.row_offset_range_m is not None:
                y_meas_rng = self.active_row_y_m + sensors.row_offset_range_m
                innov_r = np.array([y_meas_rng - float(self.x[1])])
                H_r = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                if not self._ukf_linear_update(innov_r, H_r, np.array([[self.range_std ** 2]]), gate_chi2=9.21):
                    if abs(float(innov_r[0])) < 3.0:
                        self._rng_rej_buf.append(y_meas_rng)
                        if len(self._rng_rej_buf) >= 4 and (max(self._rng_rej_buf[-4:]) - min(self._rng_rej_buf[-4:])) < 0.12:
                            med_y = float(np.median(self._rng_rej_buf[-4:]))
                            self.P[1, 1] = max(float(self.P[1, 1]), ((med_y - float(self.x[1])) ** 2) / 3.0)
                            self._ukf_linear_update(
                                np.array([med_y - float(self.x[1])]),
                                H_r,
                                np.array([[0.08 ** 2]]),
                                gate_chi2=1e6,
                            )
                            self._rng_rej_buf.clear()
                    else:
                        self._rng_rej_buf.clear()
                else:
                    self._rng_rej_buf.clear()

            if (
                sensors.cam_valid
                and sensors.cam_row_offset_m is not None
                and not sensors.cam_wrong_row
                and sensors.cam_confidence >= 0.30
            ):
                y_meas_cam = self.active_row_y_m + sensors.cam_row_offset_m
                innov_cy = y_meas_cam - float(self.x[1])
                H_cy = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                r_cy = (self.cam_std / max(0.30, sensors.cam_confidence)) ** 2
                cam_accepted = self._ukf_linear_update(np.array([innov_cy]), H_cy, np.array([[r_cy]]), gate_chi2=9.21)
                if not cam_accepted:
                    if abs(innov_cy) < 3.0:
                        self._cam_rej_buf.append(y_meas_cam)
                        if len(self._cam_rej_buf) >= 3 and (max(self._cam_rej_buf[-3:]) - min(self._cam_rej_buf[-3:])) < 0.18:
                            med_y = float(np.median(self._cam_rej_buf[-3:]))
                            self.P[1, 1] = max(float(self.P[1, 1]), ((med_y - float(self.x[1])) ** 2) / 3.0)
                            cam_accepted = self._ukf_linear_update(
                                np.array([med_y - float(self.x[1])]),
                                H_cy,
                                np.array([[0.08 ** 2]]),
                                gate_chi2=1e6,
                            )
                            self._cam_rej_buf.clear()
                    else:
                        self._cam_rej_buf.clear()
                else:
                    self._cam_rej_buf.clear()

                # Fuse visual row heading error cleanly when camera sees furrow/crop lines
                if cam_accepted and sensors.cam_heading_err_rad is not None and sensors.cam_confidence >= 0.40:
                    yaw_meas = self._wrap(self.active_row_yaw_rad + sensors.cam_heading_err_rad)
                    innov_ch = self._wrap(yaw_meas - float(self.x[2]))
                    if abs(innov_ch) < math.radians(15.0):
                        H_ch = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
                        r_ch = (self.cam_hdg_std / max(0.45, sensors.cam_confidence)) ** 2
                        self._ukf_linear_update(np.array([innov_ch]), H_ch, np.array([[r_ch]]), gate_chi2=6.63)

        P_pose = self.P[np.ix_([0, 1, 2], [0, 1, 2])]
        return EstimatedState(
            t_s=sensors.t_s,
            x_m=float(self.x[0]),
            y_m=float(self.x[1]),
            yaw_rad=float(self.x[2]),
            vx_m_s=float(self.x[3]),
            vy_m_s=-0.207 * math.sin(self.roll_est_rad) * max(0.25, abs(float(self.x[3])))
            if (not is_stationary and abs(self.roll_est_rad) > math.radians(0.15))
            else 0.0,
            yaw_rate_rad_s=float(self.yaw_rate_rad_s),
            slip_est=float(self.slip_est),
            gyro_bias_z=float(self.x[5]),
            covariance_xy_yaw=P_pose.copy(),
            nis=float(self.nis),
        )
