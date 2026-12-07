"""Diagnostic trace script: prints 1-2 s telemetry + sensor snapshots for Stack A / B debugging."""

from __future__ import annotations

import argparse
from collections import defaultdict
import math

from configs.loader import load_sim_config
from core.rng import SeedManager
from core.stack_factory import create_stack
from core.types import (
    ActuatorCommand,
    EstimatedState,
    GuidanceSetpoint,
    MissionPhase,
    PowerState,
    SensorFrame,
    SupervisorReport,
)
from environment.world import Environment
from plant.vehicle import RoverPlant
from seeding.metering import SeedMeteringSimulator
from sensors.sensor_suite import SensorSuite
from supervisor.supervisor import Supervisor


def run_trace(
    stack_id: str = "stack_b",
    build_id: str = "standard_mvp",
    scenario_id: str = "dry_loam_flat",
    duration_s: float = 120.0,
    max_rows: int = 4,
    seed: int = 42,
    print_every_s: float = 2.0,
    summary_only: bool = False,
    t_start: float = 0.0,
) -> None:
    """Run closed-loop simulation and print detailed state/sensor/guidance trace."""
    cfg = load_sim_config(
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id=stack_id,
        master_seed=seed,
        dt_plant_s=0.005,
    )
    seed_mgr = SeedManager(cfg.master_seed)
    env = Environment(cfg, seed_mgr)
    start_x = env.plot.row_start_x_m
    start_y = env.plot.row_y_m(0)
    plant = RoverPlant(cfg, initial_x=start_x, initial_y=start_y, initial_yaw=0.0)
    sensors = SensorSuite(cfg, seed_mgr)
    seeder = SeedMeteringSimulator(cfg, seed_mgr.stream("seeding"))

    stack = create_stack(cfg, env, max_rows=max_rows)
    stack.reset(start_x, start_y, 0.0)
    supervisor = Supervisor(
        mode="basic" if stack_id == "stack_a" else "recovery",
        plot_length_m=env.plot.length_m,
        plot_width_m=env.plot.width_m,
    )

    dt_plant = cfg.dt_plant_s
    ctrl_every = 4   # 50 Hz
    sup_every = 20   # 10 Hz
    print_every_steps = max(1, int(round(print_every_s / dt_plant)))

    cmd = ActuatorCommand()
    est = EstimatedState(x_m=start_x, y_m=start_y, yaw_rad=0.0)
    setpoint = GuidanceSetpoint(target_row_idx=0)
    sup_report = SupervisorReport()
    pwr_state = PowerState()
    latched_sf = SensorFrame()
    last_imu_t = 0.0
    drop_acc = 0
    jam_flag = False
    last_rng: float | None = None
    last_cam: float | None = None
    last_gnss_y: float | None = None
    last_gz_dps: float = 0.0
    last_imu_ok: bool = False

    header = (
        f"{'t_s':>5} | {'phase':<12} | {'r':>1} | "
        f"{'true(x,y,yaw)':<19} | {'est(x,y,yaw)':<19} | "
        f"{'t_cte':>6} | {'e_cte':>6} | {'rng':>6} | {'cam':>6} | {'gnssY':>6} | "
        f"{'twz_d':>6} | {'gz_dps':>6} | {'bgz_d':>6} | {'sn':>3} | {'im':>2} | {'mc':>3} | "
        f"{'pwm(L,R)':<11} | {'sd':>2} | {'P_W':>5} | flags"
    )
    print(f"\n=== TRACE: {stack_id} | {build_id} | {scenario_id} | seed={seed} ===")
    if not summary_only:
        print(header)
        print("-" * len(header))

    # Per-row and overall KPI breakdown accumulators (logged at telemetry rate 20 Hz, matching SimulationRunner)
    log_every = 10  # 20 Hz at dt_plant = 0.005 s
    all_in_row_tcte: list[float] = []
    all_in_row_ecte: list[float] = []
    all_in_row_xerr: list[float] = []
    all_in_row_yerr: list[float] = []
    all_in_row_yawerr: list[float] = []
    bogged_any = False
    interventions = 0
    row_stats: dict[int, dict[str, list[float] | int | float]] = defaultdict(
        lambda: {
            "t_cte": [],
            "t_cte_entry": [],
            "t_cte_steady": [],
            "e_cte": [],
            "y_err": [],
            "yaw_err": [],
            "rng_ok": 0,
            "cam_ok": 0,
            "gnss_ok": 0,
            "entry_t": -1.0,
            "entry_x": 0.0,
            "entry_y": 0.0,
            "entry_yaw_d": 0.0,
            "entry_ey": 0.0,
            "entry_eyaw_d": 0.0,
            "exit_t": 0.0,
            "exit_x": 0.0,
            "exit_y": 0.0,
            "exit_yaw_d": 0.0,
            "exit_ey": 0.0,
            "exit_eyaw_d": 0.0,
        }
    )
    prev_phase = setpoint.phase
    prev_row = setpoint.target_row_idx

    n_steps = int(round(duration_s / dt_plant))
    for k in range(n_steps):
        p_state, pwr_state = plant.step(dt_plant, cmd, env)
        pulses, jam_flag, seed_kg = seeder.step(
            dt_s=dt_plant,
            stepper_rate_hz=cmd.stepper_rate_hz,
            tine_deployed=cmd.tine_deployed,
            tine_depth_cmd_m=cmd.tine_depth_m,
            row_idx=setpoint.target_row_idx,
            plant=p_state,
            power=pwr_state,
            env=env,
        )
        drop_acc += pulses
        if seed_kg > 0.0:
            plant.consume_seed_mass(seed_kg)

        sf = sensors.step(
            p_state,
            pwr_state,
            env,
            target_row_idx=setpoint.target_row_idx,
            drop_pulse_count=drop_acc,
            stallguard_jam=jam_flag,
        )
        drop_acc = 0
        latched_sf.t_s = sf.t_s
        if sf.enc_valid:
            latched_sf.enc_valid = True
            latched_sf.enc_ticks_left += sf.enc_ticks_left
            latched_sf.enc_ticks_right += sf.enc_ticks_right
            latched_sf.enc_vel_left_m_s = sf.enc_vel_left_m_s
            latched_sf.enc_vel_right_m_s = sf.enc_vel_right_m_s
        if sf.imu_valid:
            last_imu_t = sf.t_s
            latched_sf.imu_valid = True
            latched_sf.gyro_rad_s = sf.gyro_rad_s
            latched_sf.accel_m_s2 = sf.accel_m_s2
            latched_sf.mag_yaw_rad = sf.mag_yaw_rad
            latched_sf.mag_disturbed = sf.mag_disturbed
        if sf.gnss_valid:
            latched_sf.gnss_valid = True
            latched_sf.gnss_x_m = sf.gnss_x_m
            latched_sf.gnss_y_m = sf.gnss_y_m
            latched_sf.gnss_hdop = sf.gnss_hdop
            last_gnss_y = sf.gnss_y_m
        if sf.range_valid:
            latched_sf.range_valid = True
            latched_sf.row_offset_range_m = sf.row_offset_range_m
            last_rng = sf.row_offset_range_m
        if sf.cam_valid:
            latched_sf.cam_valid = True
            latched_sf.cam_row_offset_m = sf.cam_row_offset_m
            latched_sf.cam_heading_err_rad = sf.cam_heading_err_rad
            latched_sf.cam_confidence = sf.cam_confidence
            latched_sf.cam_wrong_row = sf.cam_wrong_row
            last_cam = sf.cam_row_offset_m
        if sf.soil_probe_valid:
            latched_sf.soil_probe_valid = True
            latched_sf.measured_moisture = sf.measured_moisture
            latched_sf.measured_soil_temp_c = sf.measured_soil_temp_c
        if sf.motor_current_left_a is not None:
            latched_sf.motor_current_left_a = sf.motor_current_left_a
            latched_sf.motor_current_right_a = sf.motor_current_right_a

        if k % ctrl_every == 0:
            dt_ctrl = ctrl_every * dt_plant
            if latched_sf.enc_valid and k > 0:
                m_per_tick = (2.0 * math.pi * sensors.encoders.wheel_radius_m) / sensors.encoders.cpr_output
                latched_sf.enc_vel_left_m_s = float(latched_sf.enc_ticks_left * m_per_tick / dt_ctrl)
                latched_sf.enc_vel_right_m_s = float(latched_sf.enc_ticks_right * m_per_tick / dt_ctrl)
            last_imu_ok = latched_sf.imu_valid
            last_gz_dps = math.degrees(float(latched_sf.gyro_rad_s[2])) if latched_sf.imu_valid else 0.0
            in_row_rng = latched_sf.range_valid and (latched_sf.row_offset_range_m is not None)
            in_row_cam = latched_sf.cam_valid and (latched_sf.cam_row_offset_m is not None)
            in_row_gnss = latched_sf.gnss_valid
            if hasattr(stack, "set_oracle_plant_state"):
                stack.set_oracle_plant_state(p_state)
            est, setpoint, cmd, _ = stack.step(dt_ctrl, latched_sf, pwr_state, sup_report)
            if setpoint.phase == MissionPhase.ROW_FOLLOW:
                rs = row_stats[setpoint.target_row_idx]
                if in_row_rng:
                    rs["rng_ok"] += 1
                if in_row_cam:
                    rs["cam_ok"] += 1
                if in_row_gnss:
                    rs["gnss_ok"] += 1
            latched_sf = SensorFrame(t_s=p_state.t_s)

        if k % sup_every == 0:
            prev_int = sup_report.intervention_required
            sup_sf = SensorFrame(
                t_s=sf.t_s,
                imu_valid=(p_state.t_s - last_imu_t) < 0.25,
                stallguard_jam=jam_flag,
            )
            sup_report = supervisor.step(
                p_state.t_s,
                p_state,
                est,
                pwr_state,
                sup_sf,
                cmd,
                cross_track_err_m=setpoint.cross_track_err_m if setpoint.phase == MissionPhase.ROW_FOLLOW else 0.0,
            )
            if sup_report.intervention_required and not prev_int:
                interventions += 1

        if k % log_every == 0 and p_state.is_bogged:
            bogged_any = True

        if k % log_every == 0 and setpoint.phase == MissionPhase.ROW_FOLLOW:
            r_idx = setpoint.target_row_idx
            row_y = env.plot.row_y_m(r_idx)
            signed_t_cte = (p_state.y_m - row_y) if (r_idx % 2 == 0) else (row_y - p_state.y_m)
            x_err = est.x_m - p_state.x_m
            y_err = est.y_m - p_state.y_m
            yaw_err = math.atan2(math.sin(est.yaw_rad - p_state.yaw_rad), math.cos(est.yaw_rad - p_state.yaw_rad))
            all_in_row_tcte.append(signed_t_cte)
            all_in_row_ecte.append(setpoint.cross_track_err_m)
            all_in_row_xerr.append(x_err)
            all_in_row_yerr.append(y_err)
            all_in_row_yawerr.append(math.degrees(yaw_err))

            rs = row_stats[r_idx]
            rs["t_cte"].append(signed_t_cte)  # type: ignore[union-attr]
            rs["e_cte"].append(setpoint.cross_track_err_m)  # type: ignore[union-attr]
            rs["y_err"].append(y_err)  # type: ignore[union-attr]
            rs["yaw_err"].append(math.degrees(yaw_err))  # type: ignore[union-attr]
            # Distance into current pass from row entry end
            dist_from_start = (
                (p_state.x_m - env.plot.row_start_x_m)
                if (r_idx % 2 == 0)
                else (env.plot.row_end_x_m - p_state.x_m)
            )
            if dist_from_start <= 3.0:
                rs["t_cte_entry"].append(signed_t_cte)  # type: ignore[union-attr]
            else:
                rs["t_cte_steady"].append(signed_t_cte)  # type: ignore[union-attr]
            if float(rs["entry_t"]) < 0.0:  # type: ignore[arg-type]
                rs["entry_t"] = p_state.t_s
                rs["entry_x"] = p_state.x_m
                rs["entry_y"] = p_state.y_m
                rs["entry_yaw_d"] = math.degrees(p_state.yaw_rad)
                rs["entry_ey"] = est.y_m
                rs["entry_eyaw_d"] = math.degrees(est.yaw_rad)
            rs["exit_t"] = p_state.t_s
            rs["exit_x"] = p_state.x_m
            rs["exit_y"] = p_state.y_m
            rs["exit_yaw_d"] = math.degrees(p_state.yaw_rad)
            rs["exit_ey"] = est.y_m
            rs["exit_eyaw_d"] = math.degrees(est.yaw_rad)

        phase_changed = (setpoint.phase != prev_phase) or (setpoint.target_row_idx != prev_row)
        prev_phase = setpoint.phase
        prev_row = setpoint.target_row_idx

        should_print = (
            (not summary_only and p_state.t_s >= t_start and k % print_every_steps == 0)
            or phase_changed
            or setpoint.mission_complete
            or sup_report.force_stop
        )
        if should_print:
            row_y = env.plot.row_y_m(setpoint.target_row_idx)
            true_cte = p_state.y_m - row_y
            rng_s = f"{last_rng:+6.2f}" if last_rng is not None else "  None"
            cam_s = f"{last_cam:+6.2f}" if last_cam is not None else "  None"
            gny_s = f"{last_gnss_y:6.2f}" if last_gnss_y is not None else "  None"
            fl_s = ",".join(sup_report.active_flags) if sup_report.active_flags else "-"
            stat_n = getattr(stack.estimator, "_stationary_samples", 0)
            cal_n = getattr(stack.estimator, "_mag_cal_n", 0)
            twz_d = math.degrees(p_state.yaw_rate_rad_s)
            print(
                f"{p_state.t_s:5.2f} | {setpoint.phase.value:<12} | {setpoint.target_row_idx:>1} | "
                f"({p_state.x_m:5.2f},{p_state.y_m:5.2f},{math.degrees(p_state.yaw_rad):5.1f}) | "
                f"({est.x_m:5.2f},{est.y_m:5.2f},{math.degrees(est.yaw_rad):5.1f}) | "
                f"{true_cte:+6.2f} | {setpoint.cross_track_err_m:+6.2f} | "
                f"{rng_s} | {cam_s} | {gny_s} | "
                f"{twz_d:+6.2f} | {last_gz_dps:+6.2f} | {math.degrees(est.gyro_bias_z):+6.2f} | {stat_n:>3} | {'T' if last_imu_ok else 'F':>2} | {cal_n:>3} | "
                f"({cmd.pwm_left:+.2f},{cmd.pwm_right:+.2f}) | "
                f"{'Y' if setpoint.seeding_enabled else 'N':>2} | {pwr_state.p_load_w:5.1f} | {fl_s}"
            )
            if setpoint.mission_complete or sup_report.force_stop:
                print(f"STOPPED: complete={setpoint.mission_complete}, sup={sup_report.state.value}, flags={sup_report.active_flags}")
                break

    def _rms(vals: list[float]) -> float:
        return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else 0.0

    print("\n--- CTE & ESTIMATION BREAKDOWN (in_row == ROW_FOLLOW, 20 Hz) ---")
    if hasattr(stack.estimator, "_mag_emi_ready"):
        emi_ready = getattr(stack.estimator, "_mag_emi_ready", False)
        emi_w = getattr(stack.estimator, "_emi_w", [0.0, 0.0])
        emi_id = getattr(stack.estimator, "_mag_cal_idiff_mean", 0.0)
        print(
            f"MAG_EMI: ready={emi_ready} | k_sum={math.degrees(float(emi_w[0])):.3f} deg/A "
            f"| k_diff={math.degrees(float(emi_w[1])):.3f} deg/A | i_diff_mean={emi_id:+.2f} A"
        )
    print(
        f"OVERALL ({len(all_in_row_tcte)} samples): "
        f"true_cte_rms={_rms(all_in_row_tcte):.4f} m | "
        f"est_cte_rms={_rms(all_in_row_ecte):.4f} m | "
        f"est_x_err_rms={_rms(all_in_row_xerr):.4f} m | "
        f"est_y_err_rms={_rms(all_in_row_yerr):.4f} m | "
        f"est_yaw_err_rms={_rms(all_in_row_yawerr):.2f} deg | "
        f"bogged={bogged_any} | interventions={interventions} | events={[(round(e.t_s,1), e.event_type) for e in supervisor.events]}"
    )
    for r_idx in sorted(row_stats):
        rs = row_stats[r_idx]
        t_list: list[float] = rs["t_cte"]  # type: ignore[assignment]
        e_list: list[float] = rs["e_cte"]  # type: ignore[assignment]
        ent_list: list[float] = rs["t_cte_entry"]  # type: ignore[assignment]
        std_list: list[float] = rs["t_cte_steady"]  # type: ignore[assignment]
        y_err_list: list[float] = rs["y_err"]  # type: ignore[assignment]
        yaw_err_list: list[float] = rs["yaw_err"]  # type: ignore[assignment]
        row_y = env.plot.row_y_m(r_idx)
        max_abs = max((abs(v) for v in t_list), default=0.0)
        mean_signed = (sum(t_list) / len(t_list)) if t_list else 0.0
        print(
            f"  Row {r_idx} (y_ref={row_y:.2f}m, n={len(t_list)}): "
            f"tCTE_rms={_rms(t_list):.4f}m (entry<=3m={_rms(ent_list):.4f}m, steady={_rms(std_list):.4f}m, "
            f"mean={mean_signed:+.4f}m, max|.|={max_abs:.4f}m) | eCTE_rms={_rms(e_list):.4f}m | "
            f"yErr_rms={_rms(y_err_list):.4f}m | yawErr_rms={_rms(yaw_err_list):.2f}deg | "
            f"updates(rng={rs['rng_ok']}, cam={rs['cam_ok']}, gnss={rs['gnss_ok']})"
        )
        print(
            f"    entry@{rs['entry_t']:.1f}s: true=({rs['entry_x']:.2f},{rs['entry_y']:.2f},{rs['entry_yaw_d']:.1f}d) "
            f"est_y={rs['entry_ey']:.2f} est_yaw={rs['entry_eyaw_d']:.1f}d | "
            f"exit@{rs['exit_t']:.1f}s: true=({rs['exit_x']:.2f},{rs['exit_y']:.2f},{rs['exit_yaw_d']:.1f}d) "
            f"est_y={rs['exit_ey']:.2f} est_yaw={rs['exit_eyaw_d']:.1f}d"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Print 1-2 s diagnostic trace for Autonomy Stacks.")
    parser.add_argument("--stack", default="stack_b", choices=["stack_a", "stack_b", "stack_c", "rtk_ref", "oracle"])
    parser.add_argument("--build", default="standard_mvp", choices=["standard_mvp", "lean_test_mule"])
    parser.add_argument("--scenario", default="dry_loam_flat")
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--t-start", type=float, default=0.0, help="Start printing periodic trace rows at this time [s].")
    parser.add_argument("--summary-only", action="store_true", help="Only print phase transitions and final CTE breakdown.")
    args = parser.parse_args()

    run_trace(
        stack_id=args.stack,
        build_id=args.build,
        scenario_id=args.scenario,
        duration_s=args.duration,
        max_rows=args.rows,
        seed=args.seed,
        print_every_s=args.interval,
        summary_only=args.summary_only,
        t_start=args.t_start,
    )


if __name__ == "__main__":
    main()
