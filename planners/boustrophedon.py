"""Shared boustrophedon coverage planner with AB-line row passes and headland turns."""

from __future__ import annotations

import math
import numpy as np
from core.interfaces import MissionPlanner
from core.types import EstimatedState, GuidanceSetpoint, MissionPhase, OperatingMode, SensorFrame
from environment.plot import PlotGeometry


class BoustrophedonPlanner(MissionPlanner):
    """Generates row-by-row alternating passes with U-turns or smooth arc headland turns."""

    def __init__(
        self,
        plot: PlotGeometry,
        cruise_speed_m_s: float = 0.45,
        turn_speed_m_s: float = 0.28,
        turn_mode: str = "odometric_uturn",
        checkpoint_interval_m: float = 8.0,
        checkpoint_pause_s: float = 1.5,
        init_duration_s: float = 1.0,
        cal_wiggle_s: float = 0.0,
        drop_delay_lead_s: float = 0.0,
        max_rows: int | None = None,
    ) -> None:
        self.plot = plot
        self.cruise_speed_m_s = float(cruise_speed_m_s)
        self.turn_speed_m_s = float(turn_speed_m_s)
        self.turn_mode = turn_mode
        self.checkpoint_interval_m = float(checkpoint_interval_m)
        self.checkpoint_pause_s = float(checkpoint_pause_s)
        self.init_duration_s = float(init_duration_s)
        self.cal_wiggle_s = float(cal_wiggle_s)
        self.drop_delay_lead_s = float(drop_delay_lead_s)
        self.total_rows = min(plot.num_rows, max_rows) if max_rows is not None else plot.num_rows

        self.row_idx = 0
        self.phase = (
            MissionPhase.INIT if (self.init_duration_s + self.cal_wiggle_s) > 0.0 else MissionPhase.ROW_FOLLOW
        )
        self._init_timer = self.init_duration_s
        self._wiggle_timer = self.cal_wiggle_s
        self._turn_substage = 0
        self._turn_timer = 0.0
        self._turn_start_y = plot.row_y_m(0)
        self._reacquire_timer = 0.0
        self._probe_timer = 0.0
        self._next_probe_s = self.checkpoint_interval_m
        self._pass_dist = 0.0
        self._last_x = plot.row_start_x_m
        self._last_y = plot.row_y_m(0)
        self.completed_rows: set[int] = set()

    def reset(self) -> None:
        self.row_idx = 0
        self.phase = (
            MissionPhase.INIT if (self.init_duration_s + self.cal_wiggle_s) > 0.0 else MissionPhase.ROW_FOLLOW
        )
        self._init_timer = self.init_duration_s
        self._wiggle_timer = self.cal_wiggle_s
        self._turn_substage = 0
        self._turn_timer = 0.0
        self._turn_start_y = self.plot.row_y_m(0)
        self._reacquire_timer = 0.0
        self._probe_timer = 0.0
        self._next_probe_s = self.checkpoint_interval_m
        self._pass_dist = 0.0
        self._last_x = self.plot.row_start_x_m
        self._last_y = self.plot.row_y_m(0)
        self.completed_rows.clear()

    def get_planned_path_xy(self) -> np.ndarray:
        """Return (N, 2) polyline of the planned boustrophedon passes for visualization."""
        pts: list[tuple[float, float]] = []
        for idx in range(self.total_rows):
            y = self.plot.row_y_m(idx)
            if idx % 2 == 0:
                pts.append((self.plot.row_start_x_m, y))
                pts.append((self.plot.row_end_x_m, y))
            else:
                pts.append((self.plot.row_end_x_m, y))
                pts.append((self.plot.row_start_x_m, y))
        return np.asarray(pts, dtype=float)

    @staticmethod
    def _wrap(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _row_direction(self, idx: int) -> float:
        """Even rows go +X (0 rad), odd rows return -X (pi rad)."""
        return 0.0 if (idx % 2 == 0) else math.pi

    def step(
        self,
        dt_s: float,
        est: EstimatedState,
        sensors: SensorFrame,
    ) -> GuidanceSetpoint:
        """Compute current guidance setpoint (phase, target heading, CTE, seeder enable)."""
        if self.phase == MissionPhase.COMPLETE:
            return GuidanceSetpoint(
                phase=MissionPhase.COMPLETE,
                target_row_idx=self.row_idx,
                target_speed_m_s=0.0,
                target_yaw_rad=self._row_direction(self.row_idx),
                seeding_enabled=False,
                tine_deployed=False,
                mission_complete=True,
            )

        # 0. Stationary System Init & Optional Pre-Row Motor-EMI Calibration S-Wiggle
        if self.phase == MissionPhase.INIT:
            self._last_x, self._last_y = est.x_m, est.y_m
            if self._init_timer > 0.0:
                self._init_timer -= dt_s
                return GuidanceSetpoint(
                    phase=MissionPhase.INIT,
                    target_row_idx=self.row_idx,
                    target_speed_m_s=0.0,
                    target_yaw_rad=self._row_direction(self.row_idx),
                    cross_track_err_m=0.0,
                    seeding_enabled=False,
                    tine_deployed=False,
                )
            if self._wiggle_timer > 0.0:
                elapsed = self.cal_wiggle_s - self._wiggle_timer
                self._wiggle_timer -= dt_s
                accel_s = 0.8
                settle_s = 0.4
                wiggle_dur = max(0.4, self.cal_wiggle_s - accel_s - settle_s)
                if elapsed < accel_s:
                    # Straight run-up reaches speed cleanly before gentle S-turn
                    t_yaw = 0.0
                    curv = 0.0
                    spd = 0.40
                elif elapsed < accel_s + wiggle_dur:
                    w_t = elapsed - accel_s
                    q = wiggle_dur * 0.25
                    spd = 0.38
                    if w_t < q:
                        t_yaw = 0.10
                        curv = 0.75
                    elif w_t < 3.0 * q:
                        t_yaw = -0.10
                        curv = -0.75
                    else:
                        t_yaw = 0.0
                        curv = 0.75
                else:
                    # Straight align settle before entering Row 0
                    t_yaw = 0.0
                    curv = 0.0
                    spd = 0.40
                return GuidanceSetpoint(
                    phase=MissionPhase.INIT,
                    target_row_idx=self.row_idx,
                    target_speed_m_s=spd,
                    target_yaw_rad=self._wrap(self._row_direction(self.row_idx) + t_yaw),
                    cross_track_err_m=0.0,
                    curvature_1_m=curv,
                    seeding_enabled=False,
                    tine_deployed=False,
                )
            self.phase = MissionPhase.ROW_FOLLOW
            return self.step(0.0, est, sensors)

        ds = math.hypot(est.x_m - self._last_x, est.y_m - self._last_y)
        self._last_x, self._last_y = est.x_m, est.y_m

        row_yaw = self._row_direction(self.row_idx)
        row_y = self.plot.row_y_m(self.row_idx)
        going_pos_x = (self.row_idx % 2 == 0)

        # Signed cross-track error relative to travel direction:
        # positive CTE means rover is to the LEFT of desired line in travel direction
        if going_pos_x:
            cte = est.y_m - row_y
        else:
            cte = row_y - est.y_m

        # 1. Monitoring Checkpoint Pause
        if self.phase == MissionPhase.CHECKPOINT_PROBE:
            self._probe_timer -= dt_s
            if self._probe_timer <= 0.0:
                self.phase = MissionPhase.ROW_FOLLOW
            return GuidanceSetpoint(
                phase=MissionPhase.CHECKPOINT_PROBE,
                target_row_idx=self.row_idx,
                target_speed_m_s=0.0,
                target_yaw_rad=row_yaw,
                cross_track_err_m=cte,
                seeding_enabled=False,
                tine_deployed=False,
            )

        # 2. Row Following
        if self.phase in (MissionPhase.ROW_FOLLOW, MissionPhase.REACQUIRE_ROW):
            self._pass_dist += ds
            if self.phase == MissionPhase.REACQUIRE_ROW:
                self._reacquire_timer += dt_s
                if (
                    sensors.row_offset_range_m is not None
                    or sensors.cam_row_offset_m is not None
                    or self._reacquire_timer > 2.0
                ):
                    self.phase = MissionPhase.ROW_FOLLOW

            # Monitoring checkpoint trigger
            if (
                self.plot.mode == OperatingMode.MONITORING
                and self._pass_dist >= self._next_probe_s
            ):
                self._next_probe_s += self.checkpoint_interval_m
                self.phase = MissionPhase.CHECKPOINT_PROBE
                self._probe_timer = self.checkpoint_pause_s
                return GuidanceSetpoint(
                    phase=MissionPhase.CHECKPOINT_PROBE,
                    target_row_idx=self.row_idx,
                    target_speed_m_s=0.0,
                    target_yaw_rad=row_yaw,
                    cross_track_err_m=cte,
                    seeding_enabled=False,
                    tine_deployed=False,
                )

            # Check end of row (require at least 2.0 m pass progress to avoid premature triggers)
            at_end = self._pass_dist > 2.0 and (
                (est.x_m >= self.plot.row_end_x_m)
                if going_pos_x
                else (est.x_m <= self.plot.row_start_x_m)
            )
            if at_end:
                self.completed_rows.add(self.row_idx)
                self.plot.mark_row_planted(self.row_idx)
                if self.row_idx + 1 >= self.total_rows:
                    self.phase = MissionPhase.COMPLETE
                    return GuidanceSetpoint(
                        phase=MissionPhase.COMPLETE,
                        target_row_idx=self.row_idx,
                        target_speed_m_s=0.0,
                        target_yaw_rad=row_yaw,
                        seeding_enabled=False,
                        tine_deployed=False,
                        mission_complete=True,
                    )
                self.row_idx += 1
                self.phase = MissionPhase.HEADLAND_TURN
                self._turn_substage = 0
                self._turn_timer = 0.0
                self._turn_start_y = est.y_m
                self._pass_dist = 0.0
                self._next_probe_s = self.checkpoint_interval_m
                return self.step(0.0, est, sensors)

            # Gate seeding strictly on ROW_FOLLOW, inside planting bounds (with headland guard
            # so coarse along-track pose uncertainty cannot drop seeds past plot edges), and aligned
            lead_m = self.drop_delay_lead_s * max(0.0, abs(est.vx_m_s))
            exit_guard_m = 0.28
            entry_guard_m = 0.15
            if going_pos_x:
                in_plant_zone = (self.plot.row_start_x_m + entry_guard_m - lead_m) <= est.x_m <= (self.plot.row_end_x_m - lead_m - exit_guard_m)
            else:
                in_plant_zone = (self.plot.row_start_x_m + lead_m + exit_guard_m) <= est.x_m <= (self.plot.row_end_x_m - entry_guard_m + lead_m)
            yaw_err_row = abs(self._wrap(row_yaw - est.yaw_rad))
            on_row_gate = (abs(cte) <= 0.25) and (yaw_err_row <= math.radians(20.0))
            is_planting = (
                self.phase == MissionPhase.ROW_FOLLOW
                and self.plot.mode == OperatingMode.PLANTING
                and in_plant_zone
                and on_row_gate
            )
            look_x = est.x_m + (1.0 if going_pos_x else -1.0)
            return GuidanceSetpoint(
                phase=self.phase,
                target_row_idx=self.row_idx,
                target_speed_m_s=self.cruise_speed_m_s,
                target_yaw_rad=row_yaw,
                cross_track_err_m=cte,
                seeding_enabled=is_planting,
                tine_deployed=is_planting,
                lookahead_x_m=look_x,
                lookahead_y_m=row_y,
            )

        # 3. Headland Turn into new `self.row_idx` (note: self.row_idx is already incremented)
        self._turn_timer += dt_s
        next_y = self.plot.row_y_m(self.row_idx)
        turn_target_y = float(
            np.clip(
                0.5 * next_y + 0.5 * (self._turn_start_y + self.plot.row_spacing_m),
                0.4,
                self.plot.width_m - 0.4,
            )
        )
        next_yaw = self._row_direction(self.row_idx)
        cross_yaw = math.pi / 2.0

        # Safety timeout prevents runaway headland loops
        if self._turn_timer > 18.0:
            self.phase = MissionPhase.ROW_FOLLOW
            return self.step(0.0, est, sensors)

        if self.turn_mode == "arc":
            dy = turn_target_y - est.y_m
            turn_sign = 1.0 if (self.row_idx % 2 == 1) else -1.0
            radius = max(0.26, 0.5 * self.plot.row_spacing_m)
            # Start final 90 deg turn-in ~0.85*radius before target Y so arc lands near next_y
            lead_y = min(0.28, max(0.18, 0.85 * radius))

            # Stage 0: Smooth 90 deg arc toward cross_yaw (+pi/2) & straight bridge across headland
            if dy > lead_y and self._turn_substage == 0:
                yaw_to_cross = abs(self._wrap(cross_yaw - est.yaw_rad))
                curv = (turn_sign / radius) if yaw_to_cross > math.radians(18.0) else 0.0
                return GuidanceSetpoint(
                    phase=MissionPhase.HEADLAND_TURN,
                    target_row_idx=self.row_idx,
                    target_speed_m_s=self.turn_speed_m_s,
                    target_yaw_rad=cross_yaw,
                    cross_track_err_m=0.0,
                    curvature_1_m=curv,
                    seeding_enabled=False,
                    tine_deployed=False,
                    lookahead_x_m=est.x_m,
                    lookahead_y_m=next_y,
                )

            # Stage 1: Smooth shortest-angle arc into next_yaw along next row
            self._turn_substage = 1
            signed_yaw_err = self._wrap(next_yaw - est.yaw_rad)
            yaw_err = abs(signed_yaw_err)
            if yaw_err > math.radians(8.0):
                curv = math.copysign(1.0 / radius, signed_yaw_err) if yaw_err > math.radians(25.0) else 0.0
                return GuidanceSetpoint(
                    phase=MissionPhase.HEADLAND_TURN,
                    target_row_idx=self.row_idx,
                    target_speed_m_s=self.turn_speed_m_s * 0.90,
                    target_yaw_rad=next_yaw,
                    cross_track_err_m=0.0,
                    curvature_1_m=curv,
                    seeding_enabled=False,
                    tine_deployed=False,
                    lookahead_x_m=est.x_m,
                    lookahead_y_m=next_y,
                )
            self.phase = MissionPhase.ROW_FOLLOW
            return self.step(0.0, est, sensors)

        # Stack A: 3-stage open-loop odometric U-turn (pivot +90 -> cross -> pivot to next_yaw)
        # Pivot in-place (v=0.0) during stage 0/2 and lead Y stop by 0.14 m to avoid overshoot
        if self._turn_substage == 0:
            if abs(self._wrap(cross_yaw - est.yaw_rad)) < math.radians(5.0):
                self._turn_substage = 1
            return GuidanceSetpoint(
                phase=MissionPhase.HEADLAND_TURN,
                target_row_idx=self.row_idx,
                target_speed_m_s=0.0,
                target_yaw_rad=cross_yaw,
                seeding_enabled=False,
                tine_deployed=False,
            )
        elif self._turn_substage == 1:
            if est.y_m >= turn_target_y - 0.05:
                self._turn_substage = 2
            return GuidanceSetpoint(
                phase=MissionPhase.HEADLAND_TURN,
                target_row_idx=self.row_idx,
                target_speed_m_s=self.turn_speed_m_s,
                target_yaw_rad=cross_yaw,
                seeding_enabled=False,
                tine_deployed=False,
            )
        else:
            if abs(self._wrap(next_yaw - est.yaw_rad)) < math.radians(5.0):
                self.phase = MissionPhase.REACQUIRE_ROW
                self._reacquire_timer = 0.0
            return GuidanceSetpoint(
                phase=MissionPhase.HEADLAND_TURN,
                target_row_idx=self.row_idx,
                target_speed_m_s=0.0,
                target_yaw_rad=next_yaw,
                seeding_enabled=False,
                tine_deployed=False,
            )
