"""Unified Section 7 closed-loop simulation engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from configs.loader import SimConfig
from core.rng import SeedManager
from core.stack_factory import create_stack
from core.types import (
    ActuatorCommand,
    CropHealthAlert,
    EstimatedState,
    GuidanceSetpoint,
    MissionPhase,
    OperatingMode,
    PowerState,
    SensorFrame,
    SupervisorReport,
)
from environment.world import Environment
from plant.vehicle import RoverPlant
from seeding.metering import SeedMeteringSimulator
from sensors.sensor_suite import SensorSuite
from supervisor.supervisor import Supervisor
from analysis.kpis import MissionKPIs, evaluate_mission_kpis
from viz.live_viewer import LiveRoverViewer


@dataclass
class SimulationResult:
    """Outputs of a single closed-loop mission run."""

    kpis: MissionKPIs
    telemetry: pd.DataFrame
    seed_events: list
    supervisor_events: list
    crop_alerts: list[CropHealthAlert] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.crop_alerts is None:
            self.crop_alerts = []


class SimulationRunner:
    """Executes Plant -> Sensors -> Estimator -> Planner -> Controller -> Actuators -> Plant."""

    def __init__(
        self,
        cfg: SimConfig,
        max_rows: int | None = None,
        max_time_s: float = 3600.0,
        show_viewer: bool = False,
        save_plot_path: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.max_rows = max_rows
        self.max_time_s = float(max_time_s)
        self.show_viewer = show_viewer
        self.save_plot_path = save_plot_path

    def run(self, fault_injector=None) -> SimulationResult:
        """Execute one deterministic seeded simulation run and return KPIs + telemetry."""
        seed_mgr = SeedManager(self.cfg.master_seed)
        env = Environment(self.cfg, seed_mgr)
        start_x = env.plot.row_start_x_m
        start_y = env.plot.row_y_m(0)
        plant = RoverPlant(self.cfg, initial_x=start_x, initial_y=start_y, initial_yaw=0.0)
        sensors = SensorSuite(self.cfg, seed_mgr)
        seeder = SeedMeteringSimulator(self.cfg, seed_mgr.stream("seeding"))

        stack = create_stack(self.cfg, env, max_rows=self.max_rows)
        stack.reset(start_x, start_y, 0.0)
        sup_mode = "basic" if self.cfg.stack_id == "stack_a" else "recovery"
        supervisor = Supervisor(
            mode=sup_mode,
            plot_length_m=env.plot.length_m,
            plot_width_m=env.plot.width_m,
        )

        viewer = None
        if self.show_viewer or self.save_plot_path is not None:
            planned_xy = (
                stack.planner.get_planned_path_xy()
                if hasattr(stack.planner, "get_planned_path_xy")
                else None
            )
            viewer = LiveRoverViewer(
                env, planned_path_xy=planned_xy, show=self.show_viewer, save_path=self.save_plot_path
            )

        dt_plant = self.cfg.dt_plant_s
        ctrl_period_s = 0.02   # 50 Hz control loop
        sup_period_s = 0.10    # 10 Hz supervisor
        seed_period_s = 0.005  # 200 Hz seeding loop

        ctrl_every = max(1, int(round(ctrl_period_s / dt_plant)))
        sup_every = max(1, int(round(sup_period_s / dt_plant)))
        seed_every = max(1, int(round(seed_period_s / dt_plant)))
        log_every = max(1, int(round(0.05 / dt_plant)))  # 20 Hz telemetry log
        viz_every = max(1, int(round(0.25 / dt_plant)))  # 4 Hz viewer refresh

        cmd = ActuatorCommand()
        est = EstimatedState(x_m=start_x, y_m=start_y, yaw_rad=0.0)
        setpoint = GuidanceSetpoint(target_row_idx=0)
        sup_report = SupervisorReport()
        pwr_state = PowerState()

        drop_pulses_acc = 0
        stallguard_jam = False
        deadline_misses = 0
        control_ticks = 0
        interventions = 0
        latched_sf = SensorFrame()
        last_imu_t = 0.0
        records: list[dict] = []
        crop_alerts: list[CropHealthAlert] = []
        last_ndvi: float | None = None
        last_crop_sev = "HEALTHY"
        last_crop_cause = "NONE"
        last_soil_moist: float | None = None
        last_soil_temp_c: float | None = None
        is_monitoring = env.plot.mode == OperatingMode.MONITORING

        n_steps = int(round(self.max_time_s / dt_plant))
        for step_idx in range(n_steps):
            if fault_injector is not None:
                fault_injector.apply(plant.t_s, plant, sensors, seeder, env)

            # 1. Plant step (1 kHz or 200 Hz)
            p_state, pwr_state = plant.step(dt_plant, cmd, env)

            # 2. Seeding step (200 Hz)
            if step_idx % seed_every == 0:
                pulses, jam_flag, seed_kg = seeder.step(
                    dt_s=seed_every * dt_plant,
                    stepper_rate_hz=cmd.stepper_rate_hz,
                    tine_deployed=cmd.tine_deployed,
                    tine_depth_cmd_m=cmd.tine_depth_m,
                    row_idx=setpoint.target_row_idx,
                    plant=p_state,
                    power=pwr_state,
                    env=env,
                )
                drop_pulses_acc += pulses
                stallguard_jam = jam_flag
                if seed_kg > 0.0:
                    plant.consume_seed_mass(seed_kg)

            # 3. Sensors step (latch asynchronous lower-rate measurements until 50 Hz control consumes them)
            s_frame = sensors.step(
                p_state,
                pwr_state,
                env,
                target_row_idx=setpoint.target_row_idx,
                drop_pulse_count=drop_pulses_acc,
                stallguard_jam=stallguard_jam,
            )
            drop_pulses_acc = 0
            latched_sf.t_s = s_frame.t_s
            if s_frame.enc_valid:
                latched_sf.enc_valid = True
                latched_sf.enc_ticks_left += s_frame.enc_ticks_left
                latched_sf.enc_ticks_right += s_frame.enc_ticks_right
                latched_sf.enc_vel_left_m_s = s_frame.enc_vel_left_m_s
                latched_sf.enc_vel_right_m_s = s_frame.enc_vel_right_m_s
            if s_frame.imu_valid:
                last_imu_t = s_frame.t_s
                latched_sf.imu_valid = True
                latched_sf.gyro_rad_s = s_frame.gyro_rad_s
                latched_sf.accel_m_s2 = s_frame.accel_m_s2
                latched_sf.mag_yaw_rad = s_frame.mag_yaw_rad
                latched_sf.mag_disturbed = s_frame.mag_disturbed
            if s_frame.gnss_valid:
                latched_sf.gnss_valid = True
                latched_sf.gnss_x_m = s_frame.gnss_x_m
                latched_sf.gnss_y_m = s_frame.gnss_y_m
                latched_sf.gnss_hdop = s_frame.gnss_hdop
            if s_frame.range_valid:
                latched_sf.range_valid = True
                latched_sf.row_offset_range_m = s_frame.row_offset_range_m
                latched_sf.range_left_m = s_frame.range_left_m
                latched_sf.range_right_m = s_frame.range_right_m
            if s_frame.cam_valid:
                latched_sf.cam_valid = True
                latched_sf.cam_row_offset_m = s_frame.cam_row_offset_m
                latched_sf.cam_heading_err_rad = s_frame.cam_heading_err_rad
                latched_sf.cam_confidence = s_frame.cam_confidence
                latched_sf.cam_wrong_row = s_frame.cam_wrong_row
            if s_frame.soil_probe_valid:
                latched_sf.soil_probe_valid = True
                latched_sf.measured_moisture = s_frame.measured_moisture
                latched_sf.measured_soil_temp_c = s_frame.measured_soil_temp_c
                last_soil_moist = s_frame.measured_moisture
                last_soil_temp_c = s_frame.measured_soil_temp_c

            if is_monitoring and setpoint.phase == MissionPhase.ROW_FOLLOW:
                det_sev = s_frame.cam_crop_severity
                det_cause = s_frame.cam_crop_cause
                if s_frame.cam_ndvi is not None:
                    last_ndvi = s_frame.cam_ndvi
                # Soil probe catches root-zone drought or waterlogging even without vision
                if det_sev == "HEALTHY" and s_frame.soil_probe_valid:
                    if s_frame.measured_moisture < 0.13:
                        det_sev = "MILD"
                        det_cause = "DROUGHT_STRESS"
                    elif s_frame.measured_moisture > 0.34:
                        det_sev = "MILD"
                        det_cause = "WATERLOGGED_ROOT_STRESS"
                if s_frame.cam_ndvi is not None or det_sev != "HEALTHY":
                    last_crop_sev = det_sev
                    last_crop_cause = det_cause
                if det_sev in ("MILD", "SEVERE"):
                    existing = next(
                        (
                            idx for idx, a in enumerate(crop_alerts)
                            if a.row_idx == setpoint.target_row_idx and abs(a.x_m - p_state.x_m) < 2.0
                        ),
                        None,
                    )
                    new_alert = CropHealthAlert(
                        t_s=p_state.t_s,
                        x_m=p_state.x_m,
                        y_m=p_state.y_m,
                        row_idx=setpoint.target_row_idx,
                        ndvi=last_ndvi,
                        soil_moisture=last_soil_moist,
                        severity=det_sev,
                        cause=det_cause,
                    )
                    if existing is None:
                        crop_alerts.append(new_alert)
                    elif crop_alerts[existing].severity == "MILD" and det_sev == "SEVERE":
                        crop_alerts[existing] = new_alert
            if s_frame.motor_current_left_a is not None:
                latched_sf.motor_current_left_a = s_frame.motor_current_left_a
                latched_sf.motor_current_right_a = s_frame.motor_current_right_a
            latched_sf.drop_pulse_count += s_frame.drop_pulse_count
            latched_sf.stallguard_jam = latched_sf.stallguard_jam or s_frame.stallguard_jam

            # 4. Control + Estimation + Planning (50 Hz)
            last_deadline_miss = False
            if step_idx % ctrl_every == 0:
                dt_ctrl = ctrl_every * dt_plant
                if latched_sf.enc_valid and step_idx > 0:
                    m_per_tick = (2.0 * np.pi * sensors.encoders.wheel_radius_m) / sensors.encoders.cpr_output
                    latched_sf.enc_vel_left_m_s = float(latched_sf.enc_ticks_left * m_per_tick / dt_ctrl)
                    latched_sf.enc_vel_right_m_s = float(latched_sf.enc_ticks_right * m_per_tick / dt_ctrl)
                control_ticks += 1
                if hasattr(stack, "set_oracle_plant_state"):
                    stack.set_oracle_plant_state(p_state)
                est, setpoint, cmd, compute_s = stack.step(
                    dt_ctrl, latched_sf, pwr_state, sup_report
                )
                latched_sf = SensorFrame(t_s=p_state.t_s)
                if compute_s > ctrl_period_s:
                    deadline_misses += 1
                    last_deadline_miss = True

            # 5. Supervisor (10 Hz)
            if step_idx % sup_every == 0:
                prev_int = sup_report.intervention_required
                sup_sf = SensorFrame(
                    t_s=s_frame.t_s,
                    imu_valid=(p_state.t_s - last_imu_t) < 0.25,
                    stallguard_jam=stallguard_jam,
                )
                sup_report = supervisor.step(
                    p_state.t_s,
                    p_state,
                    est,
                    pwr_state,
                    sup_sf,
                    cmd,
                    deadline_missed=last_deadline_miss,
                    cross_track_err_m=setpoint.cross_track_err_m if setpoint.phase == MissionPhase.ROW_FOLLOW else 0.0,
                )
                if sup_report.intervention_required and not prev_int:
                    interventions += 1

            # 6. Telemetry log (20 Hz)
            if step_idx % log_every == 0:
                ideal_y = env.plot.row_y_m(setpoint.target_row_idx)
                true_cte = p_state.y_m - ideal_y
                mean_slip = float(np.mean([abs(w.slip_ratio) for w in p_state.wheels if w.is_driven]))
                records.append(
                    {
                        "t_s": p_state.t_s,
                        "x_m": p_state.x_m,
                        "y_m": p_state.y_m,
                        "yaw_rad": p_state.yaw_rad,
                        "vx_m_s": p_state.vx_body_m_s,
                        "est_x_m": est.x_m,
                        "est_y_m": est.y_m,
                        "est_yaw_rad": est.yaw_rad,
                        "row_idx": setpoint.target_row_idx,
                        "in_row": setpoint.phase == MissionPhase.ROW_FOLLOW,
                        "true_cte_m": true_cte,
                        "mean_slip": mean_slip,
                        "is_bogged": p_state.is_bogged,
                        "p_static_psi": p_state.static_max_pressure_psi,
                        "p_dynamic_psi": p_state.dynamic_max_pressure_psi,
                        "p_load_w": pwr_state.p_load_w,
                        "v_batt_v": pwr_state.v_batt_v,
                        "soc": pwr_state.soc,
                        "energy_used_wh": pwr_state.energy_used_wh,
                        "energy_solar_wh": pwr_state.energy_solar_wh,
                        "crop_ndvi": last_ndvi if last_ndvi is not None else np.nan,
                        "crop_stressed": last_crop_sev != "HEALTHY",
                        "soil_moisture_meas": last_soil_moist if last_soil_moist is not None else np.nan,
                        "soil_temp_c": last_soil_temp_c if last_soil_temp_c is not None else np.nan,
                    }
                )

            crop_status = (last_ndvi, last_crop_sev, last_crop_cause, last_soil_moist, last_soil_temp_c) if is_monitoring else None
            if viewer is not None and step_idx % viz_every == 0:
                viewer.update(
                    p_state,
                    est=est,
                    power=pwr_state,
                    supervisor=sup_report,
                    seeds=seeder.events,
                    crop_alerts=crop_alerts,
                    crop_status=crop_status,
                    draw=True,
                )

            if setpoint.mission_complete or sup_report.force_stop:
                if viewer is not None:
                    viewer.update(
                        p_state,
                        est=est,
                        power=pwr_state,
                        supervisor=sup_report,
                        seeds=seeder.events,
                        crop_alerts=crop_alerts,
                        crop_status=crop_status,
                        draw=True,
                    )
                break

        if viewer is not None:
            viewer.finalize()

        df = pd.DataFrame(records)
        target_rows = self.max_rows if self.max_rows is not None else env.plot.num_rows
        kpis = evaluate_mission_kpis(
            cfg=self.cfg,
            telemetry=df,
            seed_events=seeder.events,
            completed_rows=len(stack.planner.completed_rows),
            total_target_rows=target_rows,
            interventions=interventions,
            deadline_misses=deadline_misses,
            control_ticks=control_ticks,
        )
        return SimulationResult(
            kpis=kpis,
            telemetry=df,
            seed_events=seeder.events,
            supervisor_events=supervisor.events,
            crop_alerts=crop_alerts,
        )
