"""Phase 3 tests: Stack B ES-EKF NEES/NIS consistency, Pure Pursuit, arc turns, and Stack B vs A."""

from __future__ import annotations

import math
import numpy as np

from configs.loader import load_sim_config
from core.rng import SeedManager
from core.runner import SimulationRunner
from core.types import ActuatorCommand, SensorFrame
from environment.world import Environment
from estimators.stack_b_ekf import StackBErrorStateEKF
from plant.vehicle import RoverPlant
from sensors.sensor_suite import SensorSuite


def test_ekf_nees_and_nis_consistency() -> None:
    """Section 11: EKF NEES & NIS sit within chi-square consistency bounds in nominal drive."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="dry_loam_flat",
        stack_id="stack_b",
        master_seed=99,
        dt_plant_s=0.005,
    )
    sm = SeedManager(cfg.master_seed)
    env = Environment(cfg, sm)
    start_x, start_y = env.plot.row_start_x_m, env.plot.row_y_m(0)
    plant = RoverPlant(cfg, initial_x=start_x, initial_y=start_y, initial_yaw=0.0)
    sensors = SensorSuite(cfg, sm)
    ekf = StackBErrorStateEKF(gnss_cep_m=2.5)
    ekf.reset(start_x, start_y, 0.0)
    ekf.set_row_reference(start_y, 0.0)

    nis_vals: list[float] = []
    nees_vals: list[float] = []
    cmd = ActuatorCommand(pwm_left=0.52, pwm_right=0.52, tine_deployed=False)
    latched = SensorFrame()

    for k in range(3000):  # 15 s nominal drive (first 1 s stationary init)
        c = ActuatorCommand() if k < 200 else cmd
        ps, pw = plant.step(0.005, c, env)
        sf = sensors.step(ps, pw, env, target_row_idx=0)
        latched.t_s = sf.t_s
        if sf.enc_valid:
            latched.enc_valid = True
            latched.enc_ticks_left += sf.enc_ticks_left
            latched.enc_ticks_right += sf.enc_ticks_right
            latched.enc_vel_left_m_s = sf.enc_vel_left_m_s
            latched.enc_vel_right_m_s = sf.enc_vel_right_m_s
        if sf.imu_valid:
            latched.imu_valid = True
            latched.gyro_rad_s = sf.gyro_rad_s
            latched.accel_m_s2 = sf.accel_m_s2
            latched.mag_yaw_rad = sf.mag_yaw_rad
            latched.mag_disturbed = sf.mag_disturbed
        if sf.gnss_valid:
            latched.gnss_valid = True
            latched.gnss_x_m = sf.gnss_x_m
            latched.gnss_y_m = sf.gnss_y_m
            latched.gnss_hdop = sf.gnss_hdop
        if sf.range_valid:
            latched.range_valid = True
            latched.row_offset_range_m = sf.row_offset_range_m

        if k % 4 == 0:  # 50 Hz EKF update
            if latched.enc_valid and k > 0:
                m_per_tick = (2.0 * math.pi * sensors.encoders.wheel_radius_m) / sensors.encoders.cpr_output
                latched.enc_vel_left_m_s = float(latched.enc_ticks_left * m_per_tick / 0.02)
                latched.enc_vel_right_m_s = float(latched.enc_ticks_right * m_per_tick / 0.02)
            est = ekf.step(0.02, latched, c)
            latched = SensorFrame(t_s=ps.t_s)
            if k > 250:
                if est.nis > 0.0:
                    nis_vals.append(est.nis)
                err = np.array(
                    [
                        ps.x_m - est.x_m,
                        ps.y_m - est.y_m,
                        math.atan2(math.sin(ps.yaw_rad - est.yaw_rad), math.cos(ps.yaw_rad - est.yaw_rad)),
                    ]
                )
                try:
                    nees = float(err.T @ np.linalg.inv(est.covariance_xy_yaw) @ err)
                    nees_vals.append(nees)
                except np.linalg.LinAlgError:
                    pass

    assert len(nis_vals) > 50
    # 3-DOF NEES 95% chi-square upper bound is ~7.81 (mean ~3.0); NIS 1-2 DOF mean <= 6.0
    assert float(np.mean(nis_vals)) < 6.0
    assert float(np.mean(nees_vals)) < 8.5


def test_stack_b_multi_row_planting_standard_mvp() -> None:
    """Stack B completes a 3-row planting pass with tight CTE, seeding QFI >= 85%, and healthy SoC."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="dry_loam_flat",
        stack_id="stack_b",
        master_seed=42,
        dt_plant_s=0.005,
    )
    res = SimulationRunner(cfg, max_rows=3, max_time_s=450.0).run()
    k = res.kpis
    assert k.mission_success
    assert k.cte_rms_m < 0.08
    assert k.row_spacing_err_max_m < 0.06
    assert k.seeding.quality_of_feed_index >= 0.85
    assert k.mean_slip <= 0.15
    assert k.end_soc > 0.50

    # Verify zero seeds dropped off-row or deep in headlands & power is smooth
    row_sp = float(cfg.seed_spec["row_spacing_m"])
    for ev in res.seed_events:
        ideal_y = 1.0 + ev.row_idx * row_sp
        assert 2.0 <= ev.x_m <= 38.0
        assert abs(ev.y_m - ideal_y) < 0.35

    in_row = res.telemetry[res.telemetry["in_row"] & (res.telemetry["t_s"] > 4.0)]
    assert float(in_row["p_load_w"].std()) < 18.0


def test_stack_b_outperforms_stack_a_on_side_slope() -> None:
    """On a 10 deg side-slope, Stack B holds tighter cross-track tracking than Stack A."""
    res_a = SimulationRunner(
        load_sim_config("standard_mvp", "sandy_slope_10deg", "stack_a", master_seed=7, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()
    res_b = SimulationRunner(
        load_sim_config("standard_mvp", "sandy_slope_10deg", "stack_b", master_seed=7, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()

    assert res_b.kpis.mission_success
    assert res_b.kpis.cte_rms_m <= res_a.kpis.cte_rms_m


def test_stack_b_monitoring_mode_checkpoints() -> None:
    """Stack B completes standing-crop monitoring with checkpoint pauses and tight row lock."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="standing_crop_monitoring",
        stack_id="stack_b",
        master_seed=17,
        dt_plant_s=0.005,
    )
    res = SimulationRunner(cfg, max_rows=2, max_time_s=350.0).run()
    assert res.kpis.mission_success
    assert res.kpis.cte_rms_m < 0.07
    assert len(res.seed_events) == 0  # No seeds dropped in monitoring mode
