"""Stack A (Lean Reactive) controller: ultrasonic/IR Stanley row follower + smooth wheel PI."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import Controller
from core.types import ActuatorCommand, EstimatedState, GuidanceSetpoint, MissionPhase, SensorFrame


class StackAController(Controller):
    """Cascaded Stanley row-follower with filtered wheel-speed PI and open-loop seeding."""

    def __init__(
        self,
        track_width_m: float = 0.46,
        effective_track_mult: float = 1.35,
        k_stanley: float = 1.4,
        k_yaw: float = 1.6,
        kp_wheel: float = 0.55,
        ki_wheel: float = 0.95,
        vel_filter_tau_s: float = 0.08,
        max_pwm_slew_per_s: float = 2.5,
        target_seed_spacing_m: float = 0.22,
        metering_cells: int = 12,
        tine_depth_m: float = 0.03,
    ) -> None:
        self.b_eff = float(track_width_m) * float(effective_track_mult)
        self.k_stanley = float(k_stanley)
        self.k_yaw = float(k_yaw)
        self.kp_wheel = float(kp_wheel)
        self.ki_wheel = float(ki_wheel)
        self.vel_filter_tau_s = float(vel_filter_tau_s)
        self.max_pwm_slew_per_s = float(max_pwm_slew_per_s)
        self.target_seed_spacing_m = float(target_seed_spacing_m)
        self.steps_per_cell = 3200.0 / max(1, int(metering_cells))
        self.tine_depth_m = float(tine_depth_m)

        self._int_l = 0.0
        self._int_r = 0.0
        self._filt_vl = 0.0
        self._filt_vr = 0.0
        self._prev_pwm_l = 0.0
        self._prev_pwm_r = 0.0
        self._last_row_sensor_t = -10.0
        self._last_row_offset = 0.0

    def reset(self) -> None:
        self._int_l = 0.0
        self._int_r = 0.0
        self._filt_vl = 0.0
        self._filt_vr = 0.0
        self._prev_pwm_l = 0.0
        self._prev_pwm_r = 0.0
        self._last_row_sensor_t = -10.0
        self._last_row_offset = 0.0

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
        """Compute smooth left/right PWM and open-loop encoder-synced stepper rate."""
        if setpoint.mission_complete or setpoint.phase in (
            MissionPhase.INIT,
            MissionPhase.CHECKPOINT_PROBE,
            MissionPhase.SAFE_STOP,
        ):
            self._int_l = 0.0
            self._int_r = 0.0
            self._prev_pwm_l = 0.0
            self._prev_pwm_r = 0.0
            return ActuatorCommand(pwm_left=0.0, pwm_right=0.0, stepper_rate_hz=0.0, tine_deployed=False)

        # Row-relative lateral offset from ultrasonic/IR/whisker if available and fresh
        if sensors.range_valid and sensors.row_offset_range_m is not None:
            self._last_row_sensor_t = sensors.t_s
            going_pos_x = (setpoint.target_row_idx % 2 == 0)
            self._last_row_offset = sensors.row_offset_range_m if going_pos_x else -sensors.row_offset_range_m

        use_row_sensor = (
            setpoint.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW)
            and (sensors.t_s - self._last_row_sensor_t) <= 0.40
        )
        cte = self._last_row_offset if use_row_sensor else setpoint.cross_track_err_m

        # Stanley cross-track correction in ROW_FOLLOW:
        # delta_yaw = -atan2(k * cte, max(0.20, |v_ref|))
        v_ref = setpoint.target_speed_m_s
        if setpoint.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW):
            yaw_corr = -math.atan2(self.k_stanley * cte, max(0.20, abs(v_ref)))
            desired_yaw = self._wrap(setpoint.target_yaw_rad + float(np.clip(yaw_corr, -0.50, 0.50)))
        else:
            desired_yaw = setpoint.target_yaw_rad

        yaw_err = self._wrap(desired_yaw - est.yaw_rad)
        omega_cmd = float(np.clip(self.k_yaw * yaw_err, -1.25, 1.25))

        # Differential wheel target speeds using effective track width B_eff
        v_l_cmd = v_ref - 0.5 * self.b_eff * omega_cmd
        v_r_cmd = v_ref + 0.5 * self.b_eff * omega_cmd

        # Low-pass filter encoder speeds to reject 1-tick quantization & missed-count spikes
        alpha = dt_s / (dt_s + max(1e-3, self.vel_filter_tau_s))
        raw_vl = sensors.enc_vel_left_m_s if sensors.enc_valid else est.vx_m_s
        raw_vr = sensors.enc_vel_right_m_s if sensors.enc_valid else est.vx_m_s
        self._filt_vl += alpha * (raw_vl - self._filt_vl)
        self._filt_vr += alpha * (raw_vr - self._filt_vr)

        err_l = v_l_cmd - self._filt_vl
        err_r = v_r_cmd - self._filt_vr

        # Feedforward + PI with conditional anti-windup
        ff_l = 0.90 * v_l_cmd
        ff_r = 0.90 * v_r_cmd
        raw_pwm_l = ff_l + self.kp_wheel * err_l + self.ki_wheel * self._int_l
        raw_pwm_r = ff_r + self.kp_wheel * err_r + self.ki_wheel * self._int_r

        if abs(raw_pwm_l) < 0.98 or (raw_pwm_l * err_l < 0.0):
            self._int_l = float(np.clip(self._int_l + err_l * dt_s, -0.45, 0.45))
        if abs(raw_pwm_r) < 0.98 or (raw_pwm_r * err_r < 0.0):
            self._int_r = float(np.clip(self._int_r + err_r * dt_s, -0.45, 0.45))

        target_pwm_l = float(np.clip(ff_l + self.kp_wheel * err_l + self.ki_wheel * self._int_l, -1.0, 1.0))
        target_pwm_r = float(np.clip(ff_r + self.kp_wheel * err_r + self.ki_wheel * self._int_r, -1.0, 1.0))

        # Slew-rate limit PWM transitions to keep motor current & bus power smooth
        max_dpwm = self.max_pwm_slew_per_s * dt_s
        pwm_l = self._prev_pwm_l + float(np.clip(target_pwm_l - self._prev_pwm_l, -max_dpwm, max_dpwm))
        pwm_r = self._prev_pwm_r + float(np.clip(target_pwm_r - self._prev_pwm_r, -max_dpwm, max_dpwm))
        self._prev_pwm_l = pwm_l
        self._prev_pwm_r = pwm_r

        # Open-loop speed-synced seeding: steps/s = (v_est / target_spacing) * steps_per_cell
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
