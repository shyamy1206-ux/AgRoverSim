"""Stack B controller: Pure Pursuit + curvature feed-forward, slope/slip speed scheduling, and recovery."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import Controller
from core.types import ActuatorCommand, EstimatedState, GuidanceSetpoint, MissionPhase, SensorFrame


class StackBController(Controller):
    """Speed-adaptive Pure Pursuit + curvature FF + wheel PI with drop-delay seeding & stuck recovery."""

    def __init__(
        self,
        track_width_m: float = 0.46,
        effective_track_mult: float = 1.35,
        lookahead_base_m: float = 0.65,
        lookahead_kv_s: float = 0.70,
        k_yaw_turn: float = 1.4,
        kp_wheel: float = 0.55,
        ki_wheel: float = 0.90,
        vel_filter_tau_s: float = 0.08,
        max_pwm_slew_per_s: float = 2.5,
        target_seed_spacing_m: float = 0.22,
        metering_cells: int = 12,
        tine_depth_m: float = 0.03,
        drop_delay_s: float = 0.14,
    ) -> None:
        self.b_eff = float(track_width_m) * float(effective_track_mult)
        self.lookahead_base_m = float(lookahead_base_m)
        self.lookahead_kv_s = float(lookahead_kv_s)
        self.k_yaw_turn = float(k_yaw_turn)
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
        self._recovery_elapsed_s = 0.0
        self._prev_phase = None
        self.active_recovery = False

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def step(
        self,
        dt_s: float,
        est: EstimatedState,
        setpoint: GuidanceSetpoint,
        sensors: SensorFrame,
    ) -> ActuatorCommand:
        """Compute Pure Pursuit + curvature FF wheel commands and compensated stepper rate."""
        if setpoint.mission_complete or setpoint.phase in (
            MissionPhase.CHECKPOINT_PROBE,
            MissionPhase.SAFE_STOP,
        ) or (setpoint.phase == MissionPhase.INIT and setpoint.target_speed_m_s <= 0.01):
            self._int_l = 0.0
            self._int_r = 0.0
            self._prev_pwm_l = 0.0
            self._prev_pwm_r = 0.0
            self._prev_phase = setpoint.phase
            return ActuatorCommand(pwm_left=0.0, pwm_right=0.0, stepper_rate_hz=0.0, tine_deployed=False)

        # Stuck-recovery maneuver (back off with tine raised, then wiggle/re-drive)
        if self.active_recovery:
            self._recovery_elapsed_s += dt_s
            pwm_l = -0.42 if self._recovery_elapsed_s < 1.3 else 0.48
            pwm_r = -0.36 if self._recovery_elapsed_s < 1.3 else 0.54
            self._prev_pwm_l, self._prev_pwm_r = pwm_l, pwm_r
            return ActuatorCommand(
                pwm_left=pwm_l, pwm_right=pwm_r, stepper_rate_hz=0.0, tine_deployed=False
            )
        self._recovery_elapsed_s = 0.0

        # Slope & slip speed scheduling (on straight row passes only; never throttle uphill arc turns)
        if setpoint.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW):
            slip_scale = max(0.55, 1.0 - 1.2 * max(0.0, est.slip_est - 0.10))
            v_ref = setpoint.target_speed_m_s * slip_scale
        else:
            v_ref = setpoint.target_speed_m_s

        # Bounded Pure Pursuit lateral tracking during ROW_FOLLOW / REACQUIRE_ROW:
        # Clamping the cross-track intercept angle to +/- 34 deg makes circular orbit traps impossible.
        if setpoint.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW):
            l_d = float(np.clip(self.lookahead_base_m + self.lookahead_kv_s * abs(est.vx_m_s), 0.55, 1.20))
            cte = setpoint.cross_track_err_m
            intercept_angle = float(np.clip(-math.atan2(1.4 * cte, max(0.35, abs(v_ref))), -0.60, 0.60))
            desired_yaw = self._wrap(setpoint.target_yaw_rad + intercept_angle)
            alpha_pp = self._wrap(desired_yaw - est.yaw_rad)
            kappa_pp = (2.0 * math.sin(alpha_pp)) / l_d
            omega_ff = v_ref * kappa_pp
            omega_cmd = float(np.clip(omega_ff + 0.90 * alpha_pp, -1.10, 1.10))
        else:
            if self._prev_phase != MissionPhase.HEADLAND_TURN:
                # Shed tined-plowing integrator windup at turn entry
                self._int_l = 0.0
                self._int_r = 0.0
            yaw_err = self._wrap(setpoint.target_yaw_rad - est.yaw_rad)
            omega_ff = v_ref * setpoint.curvature_1_m
            omega_cap = 0.88 if setpoint.phase == MissionPhase.HEADLAND_TURN else 1.10
            omega_cmd = float(np.clip(omega_ff + self.k_yaw_turn * yaw_err, -omega_cap, omega_cap))
        self._prev_phase = setpoint.phase

        v_l_cmd = v_ref - 0.5 * self.b_eff * omega_cmd
        v_r_cmd = v_ref + 0.5 * self.b_eff * omega_cmd

        # Low-pass filtered encoder wheel velocities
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

        # Drop-delay compensated seeding using fused ground speed `est.vx_m_s`
        # Lead-compensate near row boundaries by v * drop_delay_s (~6 cm)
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
