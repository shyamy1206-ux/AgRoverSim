"""Stack C controller: Linear Time-Varying MPC (LTV-MPC) with side-slope crab feedforward."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import Controller
from core.types import ActuatorCommand, EstimatedState, GuidanceSetpoint, MissionPhase, SensorFrame


class StackCMPCController(Controller):
    """Dense-QP box-constrained LTV-MPC path tracker + slip-compensated wheel PI & seeder."""

    def __init__(
        self,
        track_width_m: float = 0.46,
        effective_track_mult: float = 1.35,
        horizon_steps: int = 12,
        dt_mpc_s: float = 0.06,
        kp_wheel: float = 0.58,
        ki_wheel: float = 0.95,
        vel_filter_tau_s: float = 0.07,
        max_pwm_slew_per_s: float = 2.6,
        target_seed_spacing_m: float = 0.22,
        metering_cells: int = 12,
        tine_depth_m: float = 0.03,
        drop_delay_s: float = 0.14,
    ) -> None:
        self.b_eff = float(track_width_m) * float(effective_track_mult)
        self.N = int(horizon_steps)
        self.dt_mpc = float(dt_mpc_s)
        self.kp_wheel = float(kp_wheel)
        self.ki_wheel = float(ki_wheel)
        self.vel_filter_tau_s = float(vel_filter_tau_s)
        self.max_pwm_slew_per_s = float(max_pwm_slew_per_s)
        self.target_seed_spacing_m = float(target_seed_spacing_m)
        self.steps_per_cell = 3200.0 / max(1, int(metering_cells))
        self.tine_depth_m = float(tine_depth_m)
        self.drop_delay_s = float(drop_delay_s)

        self._int_l = 0.0
        self._int_r = 0.0
        self._filt_vl = 0.0
        self._filt_vr = 0.0
        self._prev_pwm_l = 0.0
        self._prev_pwm_r = 0.0
        self._prev_omega = 0.0
        self._roll_est = 0.0
        self._v_crab_i = 0.0
        self._recovery_elapsed_s = 0.0
        self._prev_phase: MissionPhase | None = None
        self.active_recovery = False

    def reset(self) -> None:
        self._int_l = 0.0
        self._int_r = 0.0
        self._filt_vl = 0.0
        self._filt_vr = 0.0
        self._prev_pwm_l = 0.0
        self._prev_pwm_r = 0.0
        self._prev_omega = 0.0
        self._roll_est = 0.0
        self._v_crab_i = 0.0
        self._recovery_elapsed_s = 0.0
        self._prev_phase = None
        self.active_recovery = False

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _solve_ltv_mpc(
        self,
        e_y: float,
        e_psi: float,
        v_eff: float,
        v_crab: float,
        omega_ref: float,
        track_cte: bool,
        omega_cap: float,
    ) -> float:
        """Build and solve finite-horizon LTV-MPC QP for optimal yaw rate omega[0]."""
        N = self.N
        dt = self.dt_mpc

        # Shift heading error by side-slope crab equilibrium e_psi_eq = -v_crab / v_eff
        # so dynamics in shifted coords are drift-free and zero-CTE holds without fighting q_epsi
        e_psi_eq = float(np.clip(-v_crab / max(0.25, v_eff), -0.35, 0.35)) if track_cte else 0.0
        e_psi_ref = self._wrap(e_psi - e_psi_eq)

        # Linear error dynamics per step:
        #   e_y[k+1]       = e_y[k] + dt * (v_eff * e_psi_ref[k])
        #   e_psi_ref[k+1] = e_psi_ref[k] + dt * (u[k] - omega_ref)
        A = np.array([[1.0, v_eff * dt], [0.0, 1.0]], dtype=float)
        B = np.array([[0.0], [dt]], dtype=float)
        d = np.array([0.0, -omega_ref * dt], dtype=float)

        Phi = np.zeros((2 * N, 2), dtype=float)
        Gamma = np.zeros((2 * N, N), dtype=float)
        D_free = np.zeros(2 * N, dtype=float)

        A_pow = np.eye(2)
        d_acc = np.zeros(2)
        for k in range(N):
            d_acc = A @ d_acc + d
            A_pow = A @ A_pow
            Phi[2 * k : 2 * k + 2, :] = A_pow
            D_free[2 * k : 2 * k + 2] = d_acc

            col_vec = B[:, 0]
            for j in range(k, N):
                Gamma[2 * j : 2 * j + 2, k] = col_vec
                col_vec = A @ col_vec

        # Cost weights (stronger terminal weight ensures smooth damping without overshoot)
        q_ey = 20.0 if track_cte else 0.0
        q_epsi = 3.2 if track_cte else (3.5 if omega_cap < 0.86 else 6.0)

        Q_diag = np.empty(2 * N, dtype=float)
        for k in range(N):
            term = 2.0 if k == N - 1 else 1.0
            Q_diag[2 * k] = q_ey * term
            Q_diag[2 * k + 1] = q_epsi * term

        r_u = 0.22
        r_du = 0.55

        # Slew difference matrix D_u * U - anchor_vec -> penalizes (u[0]-prev) and (u[k]-u[k-1])
        D_diff = np.eye(N, dtype=float)
        for k in range(1, N):
            D_diff[k, k - 1] = -1.0
        u_anchor = np.zeros(N, dtype=float)
        u_anchor[0] = self._prev_omega

        z0 = np.array([e_y if track_cte else 0.0, e_psi_ref], dtype=float)
        z_free = Phi @ z0 + D_free

        GQ = Gamma.T * Q_diag[None, :]
        H = GQ @ Gamma + r_u * np.eye(N) + r_du * (D_diff.T @ D_diff)
        g = GQ @ z_free - r_du * (D_diff.T @ u_anchor)

        # Solve unconstrained first, then box-project with Gauss-Seidel coordinate descent if needed
        H = 0.5 * (H + H.T)
        u = np.linalg.solve(H, -g)
        if np.any(np.abs(u) > omega_cap):
            u = np.clip(u, -omega_cap, omega_cap)
            diag = np.maximum(np.diag(H), 1e-8)
            for _ in range(10):
                for i in range(N):
                    r_i = g[i] + float(H[i, :] @ u) - H[i, i] * u[i]
                    u[i] = float(np.clip(-r_i / diag[i], -omega_cap, omega_cap))

        return float(u[0])

    def step(
        self,
        dt_s: float,
        est: EstimatedState,
        setpoint: GuidanceSetpoint,
        sensors: SensorFrame,
    ) -> ActuatorCommand:
        """Compute LTV-MPC yaw command, slip-compensated wheel PI, and seeder stepping."""
        if sensors.imu_valid:
            _, ay, az = float(sensors.accel_m_s2[0]), float(sensors.accel_m_s2[1]), float(sensors.accel_m_s2[2])
            acc_roll = math.atan2(ay, max(0.5, az))
            self._roll_est = 0.94 * self._roll_est + 0.06 * acc_roll

        if (
            setpoint.mission_complete
            or setpoint.phase in (MissionPhase.CHECKPOINT_PROBE, MissionPhase.SAFE_STOP)
            or (setpoint.phase == MissionPhase.INIT and setpoint.target_speed_m_s <= 0.01)
        ):
            self._int_l = 0.0
            self._int_r = 0.0
            self._prev_pwm_l = 0.0
            self._prev_pwm_r = 0.0
            self._prev_omega = 0.0
            self._prev_phase = setpoint.phase
            return ActuatorCommand(pwm_left=0.0, pwm_right=0.0, stepper_rate_hz=0.0, tine_deployed=False)

        if self.active_recovery:
            self._recovery_elapsed_s += dt_s
            pwm_l = -0.42 if self._recovery_elapsed_s < 1.3 else 0.48
            pwm_r = -0.36 if self._recovery_elapsed_s < 1.3 else 0.54
            self._prev_pwm_l, self._prev_pwm_r = pwm_l, pwm_r
            return ActuatorCommand(
                pwm_left=pwm_l, pwm_right=pwm_r, stepper_rate_hz=0.0, tine_deployed=False
            )
        self._recovery_elapsed_s = 0.0

        # Slip-adaptive speed scheduling on row passes; keep turn speed firm to prevent uphill bogging
        if setpoint.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW):
            slip_scale = max(0.52, 1.0 - 1.15 * max(0.0, est.slip_est - 0.10))
            v_ref = setpoint.target_speed_m_s * slip_scale
            track_cte = True
            omega_cap = 1.10
            omega_ref = 0.0
        else:
            if self._prev_phase != MissionPhase.HEADLAND_TURN and setpoint.phase == MissionPhase.HEADLAND_TURN:
                self._int_l = 0.0
                self._int_r = 0.0
                self._v_crab_i = 0.0
            v_ref = setpoint.target_speed_m_s
            track_cte = False
            if setpoint.phase == MissionPhase.INIT:
                omega_cap = 0.82
            elif setpoint.phase == MissionPhase.HEADLAND_TURN:
                omega_cap = 0.88
            else:
                omega_cap = 1.10
            omega_ref = v_ref * setpoint.curvature_1_m

        self._prev_phase = setpoint.phase

        e_psi = self._wrap(est.yaw_rad - setpoint.target_yaw_rad)
        v_eff = max(0.22, abs(est.vx_m_s) if abs(est.vx_m_s) > 0.18 else abs(v_ref))
        v_crab_model = (
            -0.207 * math.sin(self._roll_est) * max(0.25, v_eff)
            if abs(self._roll_est) > math.radians(0.15)
            else 0.0
        )
        if track_cte and abs(setpoint.cross_track_err_m) < 0.25 and abs(self._prev_omega) < 0.25:
            self._v_crab_i = float(np.clip(self._v_crab_i + 0.08 * setpoint.cross_track_err_m * dt_s, -0.06, 0.06))
        v_crab = v_crab_model + (self._v_crab_i if track_cte else 0.0)

        omega_cmd = self._solve_ltv_mpc(
            e_y=setpoint.cross_track_err_m,
            e_psi=e_psi,
            v_eff=v_eff,
            v_crab=v_crab,
            omega_ref=omega_ref,
            track_cte=track_cte,
            omega_cap=omega_cap,
        )
        self._prev_omega = omega_cmd

        v_l_cmd = v_ref - 0.5 * self.b_eff * omega_cmd
        v_r_cmd = v_ref + 0.5 * self.b_eff * omega_cmd

        alpha = dt_s / (dt_s + max(1e-3, self.vel_filter_tau_s))
        raw_vl = sensors.enc_vel_left_m_s if sensors.enc_valid else est.vx_m_s
        raw_vr = sensors.enc_vel_right_m_s if sensors.enc_valid else est.vx_m_s
        self._filt_vl += alpha * (raw_vl - self._filt_vl)
        self._filt_vr += alpha * (raw_vr - self._filt_vr)

        err_l = v_l_cmd - self._filt_vl
        err_r = v_r_cmd - self._filt_vr
        ff_l = 0.90 * v_l_cmd
        ff_r = 0.90 * v_r_cmd

        raw_pwm_l = ff_l + self.kp_wheel * err_l + self.ki_wheel * self._int_l
        raw_pwm_r = ff_r + self.kp_wheel * err_r + self.ki_wheel * self._int_r
        if abs(raw_pwm_l) < 0.98 or (raw_pwm_l * err_l < 0.0):
            self._int_l = float(np.clip(self._int_l + err_l * dt_s, -0.45, 0.45))
        if abs(raw_pwm_r) < 0.98 or (raw_pwm_r * err_r < 0.0):
            self._int_r = float(np.clip(self._int_r + err_r * dt_s, -0.45, 0.45))

        t_pwm_l = float(np.clip(ff_l + self.kp_wheel * err_l + self.ki_wheel * self._int_l, -1.0, 1.0))
        t_pwm_r = float(np.clip(ff_r + self.kp_wheel * err_r + self.ki_wheel * self._int_r, -1.0, 1.0))

        max_dpwm = self.max_pwm_slew_per_s * dt_s
        pwm_l = self._prev_pwm_l + float(np.clip(t_pwm_l - self._prev_pwm_l, -max_dpwm, max_dpwm))
        pwm_r = self._prev_pwm_r + float(np.clip(t_pwm_r - self._prev_pwm_r, -max_dpwm, max_dpwm))
        self._prev_pwm_l, self._prev_pwm_r = pwm_l, pwm_r

        stepper_hz = 0.0
        if setpoint.seeding_enabled and abs(est.vx_m_s) > 0.04:
            seeds_per_s = abs(est.vx_m_s) / max(0.03, self.target_seed_spacing_m)
            stepper_hz = seeds_per_s * self.steps_per_cell

        return ActuatorCommand(
            pwm_left=pwm_l,
            pwm_right=pwm_r,
            stepper_rate_hz=stepper_hz,
            tine_deployed=setpoint.tine_deployed,
            tine_depth_m=self.tine_depth_m,
        )
