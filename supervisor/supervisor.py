"""System supervisor: monitors plant, sensors, power, thermal, and compute health."""

from __future__ import annotations

from dataclasses import dataclass
import math
from core.types import (
    ActuatorCommand,
    EstimatedState,
    PlantState,
    PowerState,
    SensorFrame,
    SupervisorReport,
    SupervisorState,
)


@dataclass(frozen=True)
class SupervisorEvent:
    """Timestamped log entry emitted by the supervisor."""

    t_s: float
    event_type: str
    detail: str


class Supervisor:
    """Oversees every block at 10 Hz; triggers degraded mode, recovery, or safe stop."""

    def __init__(
        self,
        mode: str = "basic",  # "basic" for Stack A, "recovery" for Stack B/C
        max_tilt_deg: float = 28.0,
        min_soc_stop: float = 0.08,
        stall_timeout_s: float = 4.0,
        plot_length_m: float = 40.0,
        plot_width_m: float = 25.0,
    ) -> None:
        self.mode = mode
        self.max_tilt_rad = math.radians(max_tilt_deg)
        self.min_soc_stop = float(min_soc_stop)
        self.stall_timeout_s = float(stall_timeout_s)
        self.plot_length_m = float(plot_length_m)
        self.plot_width_m = float(plot_width_m)

        self.events: list[SupervisorEvent] = []
        self._stall_timer_s = 0.0
        self._recovery_timer_s = 0.0
        self._recovery_phase = 0
        self._high_nis_timer_s = 0.0
        self._imu_missing_timer_s = 0.0
        self._off_path_timer_s = 0.0
        self._aborted = False
        self._last_t = 0.0

    def reset(self) -> None:
        self.events.clear()
        self._stall_timer_s = 0.0
        self._recovery_timer_s = 0.0
        self._recovery_phase = 0
        self._high_nis_timer_s = 0.0
        self._imu_missing_timer_s = 0.0
        self._off_path_timer_s = 0.0
        self._aborted = False
        self._last_t = 0.0

    def _log(self, t_s: float, ev_type: str, detail: str) -> None:
        if not self.events or self.events[-1].event_type != ev_type or (t_s - self.events[-1].t_s) > 2.0:
            self.events.append(SupervisorEvent(t_s, ev_type, detail))

    def step(
        self,
        t_s: float,
        plant: PlantState,
        est: EstimatedState,
        power: PowerState,
        sensors: SensorFrame,
        cmd: ActuatorCommand,
        deadline_missed: bool = False,
        cross_track_err_m: float = 0.0,
    ) -> SupervisorReport:
        """Evaluate health flags and issue speed scaling, recovery, or safe stop."""
        dt = max(1e-4, t_s - self._last_t)
        self._last_t = t_s
        flags: list[str] = []

        # 1. Fatal / Immediate Safe-Stop triggers
        if plant.is_tipped:
            self._aborted = True
            flags.append("ROLLOVER_TIP")
            self._log(t_s, "ROLLOVER_TIP", "Tilt/rollover margin exhausted")
            return SupervisorReport(SupervisorState.ABORTED, 0.0, True, None, flags, True)

        if power.bms_cutoff:
            self._aborted = True
            flags.append("BMS_CUTOFF")
            self._log(t_s, "BMS_CUTOFF", "LiFePO4 BMS under-voltage/over-current cutoff")
            return SupervisorReport(SupervisorState.ABORTED, 0.0, True, None, flags, True)

        if power.pi_brownout:
            flags.append("PI_BROWNOUT")
            self._log(t_s, "PI_BROWNOUT", f"5V rail sagged to {power.v_5v_rail_v:.2f}V")
            return SupervisorReport(SupervisorState.BROWNOUT_RESET, 0.0, True, "reboot", flags, True)

        if abs(plant.pitch_rad) > self.max_tilt_rad or abs(plant.roll_rad) > self.max_tilt_rad:
            self._aborted = True
            flags.append("EXCESS_TILT")
            self._log(t_s, "EXCESS_TILT", "Slope exceeded safe tilt limit")
            return SupervisorReport(SupervisorState.STOPPED, 0.0, True, None, flags, True)

        if power.soc <= self.min_soc_stop:
            self._aborted = True
            flags.append("LOW_BATTERY_STOP")
            self._log(t_s, "LOW_BATTERY_STOP", f"SoC dropped to {power.soc*100:.1f}%")
            return SupervisorReport(SupervisorState.STOPPED, 0.0, True, None, flags, True)

        if power.driver_thermal_shutdown:
            flags.append("DRIVER_THERMAL")
            self._log(t_s, "DRIVER_THERMAL", "Motor driver thermal shutdown active")
            return SupervisorReport(SupervisorState.STOPPED, 0.0, True, None, flags, True)

        # 2. Stall / Bogging detection
        cmd_active = (abs(cmd.pwm_left) > 0.30 or abs(cmd.pwm_right) > 0.30)
        if cmd_active and abs(plant.vx_body_m_s) < 0.06:
            self._stall_timer_s += dt
        else:
            self._stall_timer_s = max(0.0, self._stall_timer_s - dt)

        if self._recovery_timer_s > 0.0:
            self._recovery_timer_s -= dt
            flags.append("STUCK_RECOVERY")
            return SupervisorReport(SupervisorState.RECOVERY, 0.5, False, "back_off_retry", flags, False)

        if plant.is_bogged or self._stall_timer_s >= self.stall_timeout_s:
            flags.append("BOGGED_OR_STALLED")
            if self.mode == "basic":
                self._aborted = True
                self._log(t_s, "STALL_STOP", "Stalled/bogged in Stack A basic supervisor")
                return SupervisorReport(SupervisorState.STOPPED, 0.0, True, None, flags, True)
            # Stack B/C stuck recovery: back off & retry
            self._stall_timer_s = 0.0
            self._recovery_timer_s = 2.5
            self._log(t_s, "STUCK_RECOVERY", "Executing back-off and retry")
            return SupervisorReport(SupervisorState.RECOVERY, 0.5, False, "back_off_retry", flags, False)

        # 3. Degraded mode checks (thermal throttling, deadline miss, StallGuard jam)
        speed_scale = 1.0
        state = SupervisorState.NOMINAL
        if power.pi_throttled:
            flags.append("PI_THERMAL_THROTTLE")
            speed_scale = min(speed_scale, 0.75)
            state = SupervisorState.DEGRADED
        if deadline_missed:
            flags.append("DEADLINE_MISS")
            speed_scale = min(speed_scale, 0.80)
            state = SupervisorState.DEGRADED
        if sensors.stallguard_jam:
            flags.append("SEEDER_JAM")
            self._log(t_s, "SEEDER_JAM", "StallGuard detected metering jam")
            state = SupervisorState.DEGRADED

        if self.mode != "basic":
            if est.nis > 15.0:
                self._high_nis_timer_s += dt
            else:
                self._high_nis_timer_s = max(0.0, self._high_nis_timer_s - dt)
            if self._high_nis_timer_s >= 3.0:
                flags.append("HIGH_EKF_NIS")
                speed_scale = min(speed_scale, 0.70)
                state = SupervisorState.DEGRADED

            if not sensors.imu_valid:
                self._imu_missing_timer_s += dt
            else:
                self._imu_missing_timer_s = 0.0
            if self._imu_missing_timer_s >= 1.0:
                flags.append("IMU_DROPOUT")
                self._log(t_s, "IMU_DROPOUT", "IMU signal lost > 1s")
                speed_scale = min(speed_scale, 0.65)
                state = SupervisorState.DEGRADED

        # Geofence & sustained off-path excursion check
        out_of_plot = (
            plant.x_m < -1.5
            or plant.x_m > self.plot_length_m + 1.5
            or plant.y_m < -0.8
            or plant.y_m > self.plot_width_m + 0.8
        )
        if out_of_plot:
            self._aborted = True
            flags.append("GEOFENCE_BREACH")
            self._log(t_s, "GEOFENCE_BREACH", f"Pose ({plant.x_m:.1f}, {plant.y_m:.1f}) outside plot")
            return SupervisorReport(SupervisorState.STOPPED, 0.0, True, None, flags, True)

        if abs(cross_track_err_m) > 1.2:
            self._off_path_timer_s += dt
        else:
            self._off_path_timer_s = max(0.0, self._off_path_timer_s - dt)
        if self._off_path_timer_s >= 5.0:
            flags.append("OFF_PATH_DEVIATION")
            self._log(t_s, "OFF_PATH_DEVIATION", f"Sustained |CTE|={abs(cross_track_err_m):.2f}m")
            speed_scale = min(speed_scale, 0.70)
            state = SupervisorState.DEGRADED

        return SupervisorReport(state, speed_scale, False, None, flags, False)
