"""Factory and concrete AutonomyStack wrappers (Phases 2-4: Stack A, B, C, Oracle, RTK Reference)."""

from __future__ import annotations

import math
import time
from configs.loader import SimConfig
from controllers.stack_a_controller import StackAController
from controllers.stack_b_controller import StackBController
from controllers.stack_c_mpc import StackCMPCController
from core.interfaces import AutonomyStack
from core.types import (
    ActuatorCommand,
    EstimatedState,
    GuidanceSetpoint,
    MissionPhase,
    PlantState,
    PowerState,
    SensorFrame,
    SupervisorReport,
)
from environment.world import Environment
from estimators.oracle_estimator import OracleEstimator
from estimators.stack_a_estimator import StackAEstimator
from estimators.stack_b_ekf import StackBErrorStateEKF
from estimators.stack_c_ukf import StackCUKFEstimator
from planners.boustrophedon import BoustrophedonPlanner


class StackA(AutonomyStack):
    """Stack A — Lean Reactive (target: ESP32-S3, no onboard vision, no GNSS)."""

    name = "stack_a"

    def __init__(self, cfg: SimConfig, env: Environment, max_rows: int | None = None) -> None:
        b = cfg.build
        sp = cfg.seed_spec
        self.estimator = StackAEstimator(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            use_mag_gated=True,
        )
        self.planner = BoustrophedonPlanner(
            plot=env.plot,
            cruise_speed_m_s=float(cfg.scenario.get("cruise_speed_m_s", 0.45)),
            turn_speed_m_s=0.26,
            turn_mode="odometric_uturn",
            max_rows=max_rows,
        )
        self.controller = StackAController(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            target_seed_spacing_m=float(sp["seed_spacing_m"]),
            metering_cells=int(sp["metering_cells"]),
            tine_depth_m=float(sp["target_depth_m"]),
        )
        self._last_cmd = ActuatorCommand()
        self._latency_scale = float(b.get("compute_latency_scale", 1.0))

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self.estimator.reset(x_m, y_m, yaw_rad)
        self.planner.reset()
        self.controller.reset()
        self._last_cmd = ActuatorCommand()

    def step(
        self,
        dt_s: float,
        sensors: SensorFrame,
        power: PowerState,
        supervisor: SupervisorReport,
    ) -> tuple[EstimatedState, GuidanceSetpoint, ActuatorCommand, float]:
        t0 = time.perf_counter()
        est = self.estimator.step(dt_s, sensors, self._last_cmd)
        setpoint = self.planner.step(dt_s, est, sensors)

        # Reconcile dead-reckoned lateral Y gently when local ultrasonic/IR sees prior furrow or crop row
        if (
            sensors.range_valid
            and sensors.row_offset_range_m is not None
            and setpoint.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW)
        ):
            ideal_y = self.planner.plot.row_y_m(setpoint.target_row_idx)
            self.estimator.correct_row_offset(ideal_y, sensors.row_offset_range_m, weight=0.10)
            est.y_m = self.estimator.y_m

        if supervisor.force_stop:
            cmd = ActuatorCommand(pwm_left=0.0, pwm_right=0.0, stepper_rate_hz=0.0, tine_deployed=False)
        else:
            setpoint.target_speed_m_s *= supervisor.speed_scale
            cmd = self.controller.step(dt_s, est, setpoint, sensors)

        self._last_cmd = cmd
        compute_s = max(time.perf_counter() - t0, 0.0015 * self._latency_scale)
        return est, setpoint, cmd, compute_s


class _AdvancedAutonomyStack(AutonomyStack):
    """Shared row-referenced closed-loop step logic for Stack B, Stack C, RTK, and Oracle."""

    _base_compute_s: float = 0.0055

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self.estimator.reset(x_m, y_m, yaw_rad)
        self.planner.reset()
        self.controller.reset()
        self._last_cmd = ActuatorCommand()

    def step(
        self,
        dt_s: float,
        sensors: SensorFrame,
        power: PowerState,
        supervisor: SupervisorReport,
    ) -> tuple[EstimatedState, GuidanceSetpoint, ActuatorCommand, float]:
        t0 = time.perf_counter()

        # Supply active row reference only when aligned inside a row pass
        if hasattr(self.estimator, "set_row_reference"):
            if self.planner.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW):
                row_y = self.planner.plot.row_y_m(self.planner.row_idx)
                row_yaw = 0.0 if (self.planner.row_idx % 2 == 0) else math.pi
                self.estimator.set_row_reference(row_y, row_yaw)
            else:
                self.estimator.set_row_reference(None, 0.0)

        est = self.estimator.step(dt_s, sensors, self._last_cmd)
        setpoint = self.planner.step(dt_s, est, sensors)

        self.controller.active_recovery = (supervisor.recovery_action == "back_off_retry")
        if supervisor.force_stop:
            cmd = ActuatorCommand(pwm_left=0.0, pwm_right=0.0, stepper_rate_hz=0.0, tine_deployed=False)
        else:
            setpoint.target_speed_m_s *= supervisor.speed_scale
            cmd = self.controller.step(dt_s, est, setpoint, sensors)

        self._last_cmd = cmd
        throttle_mult = 1.45 if power.pi_throttled else 1.0
        compute_s = max(time.perf_counter() - t0, self._base_compute_s * self._latency_scale * throttle_mult)
        return est, setpoint, cmd, compute_s


class StackB(_AdvancedAutonomyStack):
    """Stack B — Error-State EKF fusion with Pure Pursuit & arc headland turns (Pi 4 + ESP32)."""

    name = "stack_b"
    _base_compute_s = 0.0055

    def __init__(self, cfg: SimConfig, env: Environment, max_rows: int | None = None) -> None:
        b = cfg.build
        sp = cfg.seed_spec
        gnss_type = str(b.get("gnss_type", "neo_m8n")).lower()
        gnss_cep = 0.02 if gnss_type == "rtk_ref" else (3.8 if gnss_type == "phone_bt" else 2.5)

        self.estimator = StackBErrorStateEKF(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            gnss_cep_m=gnss_cep,
        )
        self.planner = BoustrophedonPlanner(
            plot=env.plot,
            cruise_speed_m_s=float(cfg.scenario.get("cruise_speed_m_s", 0.48)),
            turn_speed_m_s=0.42,
            turn_mode="arc",
            init_duration_s=1.5,
            cal_wiggle_s=2.8,
            drop_delay_lead_s=0.14,
            max_rows=max_rows,
        )
        self.controller = StackBController(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            target_seed_spacing_m=float(sp["seed_spacing_m"]),
            metering_cells=int(sp["metering_cells"]),
            tine_depth_m=float(sp["target_depth_m"]),
            drop_delay_s=0.14,
        )
        self._last_cmd = ActuatorCommand()
        self._latency_scale = float(b.get("compute_latency_scale", 1.0))


class StackC(_AdvancedAutonomyStack):
    """Stack C — Scaled UKF with online slip/EMI estimation & LTV-MPC controller."""

    name = "stack_c"
    _base_compute_s = 0.0115

    def __init__(
        self,
        cfg: SimConfig,
        env: Environment,
        max_rows: int | None = None,
        force_rtk: bool = False,
    ) -> None:
        b = cfg.build
        sp = cfg.seed_spec
        gnss_type = "rtk_ref" if force_rtk else str(b.get("gnss_type", "neo_m8n")).lower()
        gnss_cep = 0.02 if gnss_type == "rtk_ref" else (3.8 if gnss_type == "phone_bt" else 2.5)

        self.estimator = StackCUKFEstimator(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            gnss_sigma_base_m=gnss_cep,
        )
        self.planner = BoustrophedonPlanner(
            plot=env.plot,
            cruise_speed_m_s=float(cfg.scenario.get("cruise_speed_m_s", 0.48)),
            turn_speed_m_s=0.42,
            turn_mode="arc",
            init_duration_s=1.5,
            cal_wiggle_s=3.0,
            drop_delay_lead_s=0.14,
            max_rows=max_rows,
        )
        self.controller = StackCMPCController(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            target_seed_spacing_m=float(sp["seed_spacing_m"]),
            metering_cells=int(sp["metering_cells"]),
            tine_depth_m=float(sp["target_depth_m"]),
            drop_delay_s=0.14,
        )
        self._last_cmd = ActuatorCommand()
        self._latency_scale = float(b.get("compute_latency_scale", 1.0))


class RTKRefStack(StackC):
    """RTK-GNSS autonomous reference baseline (2 cm CEP RTK + UKF + LTV-MPC)."""

    name = "rtk_ref"

    def __init__(self, cfg: SimConfig, env: Environment, max_rows: int | None = None) -> None:
        super().__init__(cfg, env, max_rows=max_rows, force_rtk=True)


class OracleStack(_AdvancedAutonomyStack):
    """Oracle ground-truth reference stack isolating control/planning upper bound."""

    name = "oracle"
    _base_compute_s = 0.0040

    def __init__(self, cfg: SimConfig, env: Environment, max_rows: int | None = None) -> None:
        b = cfg.build
        sp = cfg.seed_spec
        self.estimator = OracleEstimator()
        self.planner = BoustrophedonPlanner(
            plot=env.plot,
            cruise_speed_m_s=float(cfg.scenario.get("cruise_speed_m_s", 0.48)),
            turn_speed_m_s=0.42,
            turn_mode="arc",
            init_duration_s=0.4,
            cal_wiggle_s=0.0,
            drop_delay_lead_s=0.14,
            max_rows=max_rows,
        )
        self.controller = StackCMPCController(
            track_width_m=float(b["track_width_m"]),
            effective_track_mult=float(b.get("effective_track_multiplier", 1.35)),
            target_seed_spacing_m=float(sp["seed_spacing_m"]),
            metering_cells=int(sp["metering_cells"]),
            tine_depth_m=float(sp["target_depth_m"]),
            drop_delay_s=0.14,
        )
        self._last_cmd = ActuatorCommand()
        self._latency_scale = float(b.get("compute_latency_scale", 1.0))

    def set_oracle_plant_state(self, plant: PlantState) -> None:
        """Forward true PlantState to OracleEstimator inside runner loop."""
        self.estimator.set_plant_state(plant)


def create_stack(cfg: SimConfig, env: Environment, max_rows: int | None = None) -> AutonomyStack:
    """Instantiate the configured autonomy stack from SimConfig.stack_id."""
    sid = cfg.stack_id.lower()
    if sid == "stack_a":
        return StackA(cfg, env, max_rows=max_rows)
    if sid == "stack_b":
        return StackB(cfg, env, max_rows=max_rows)
    if sid == "stack_c":
        return StackC(cfg, env, max_rows=max_rows)
    if sid == "rtk_ref":
        return RTKRefStack(cfg, env, max_rows=max_rows)
    if sid == "oracle":
        return OracleStack(cfg, env, max_rows=max_rows)
    raise ValueError(f"Autonomy stack '{cfg.stack_id}' is not implemented in this phase yet.")
