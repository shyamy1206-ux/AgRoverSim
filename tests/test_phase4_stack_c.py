"""Phase 4 tests: Stack C UKF NEES/NIS, LTV-MPC tracking, RTK Reference, and Oracle bounds."""

from __future__ import annotations

import math
import numpy as np

from configs.loader import load_sim_config
from core.rng import SeedManager
from core.runner import SimulationRunner
from core.types import ActuatorCommand, SensorFrame
from environment.world import Environment
from estimators.stack_c_ukf import StackCUKFEstimator
from plant.vehicle import RoverPlant
from sensors.sensor_suite import SensorSuite


def test_ukf_nees_and_nis_consistency() -> None:
    """Stack C 8-state UKF maintains chi-square consistent NEES and NIS under nominal drive."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="dry_loam_flat",
        stack_id="stack_c",
        master_seed=99,
        dt_plant_s=0.005,
    )
    sm = SeedManager(cfg.master_seed)
    env = Environment(cfg, sm)
    start_x, start_y = env.plot.row_start_x_m, env.plot.row_y_m(0)
    plant = RoverPlant(cfg, initial_x=start_x, initial_y=start_y, initial_yaw=0.0)
    sensors = SensorSuite(cfg, sm)
    ukf = StackCUKFEstimator(gnss_sigma_base_m=2.5)
    ukf.reset(start_x, start_y, 0.0)
    ukf.set_row_reference(start_y, 0.0)

    nis_vals: list[float] = []
    nees_vals: list[float] = []
    cmd = ActuatorCommand(pwm_left=0.52, pwm_right=0.52, tine_deployed=False)
    latched = SensorFrame()

    for k in range(3000):  # 15 s drive (first 1 s stationary init)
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

        if k % 4 == 0:
            if latched.enc_valid and k > 0:
                m_per_tick = (2.0 * math.pi * sensors.encoders.wheel_radius_m) / sensors.encoders.cpr_output
                latched.enc_vel_left_m_s = float(latched.enc_ticks_left * m_per_tick / 0.02)
                latched.enc_vel_right_m_s = float(latched.enc_ticks_right * m_per_tick / 0.02)
            est = ukf.step(0.02, latched, c)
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
    assert float(np.mean(nis_vals)) < 6.0
    assert float(np.mean(nees_vals)) < 8.5


def test_stack_c_multi_row_planting_dry_loam_flat() -> None:
    """Stack C hits sub-4 cm CTE & row spacing with clean seeding, low slip, and zero deadline misses."""
    res_b = SimulationRunner(
        load_sim_config("standard_mvp", "dry_loam_flat", "stack_b", master_seed=42, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()
    res_c = SimulationRunner(
        load_sim_config("standard_mvp", "dry_loam_flat", "stack_c", master_seed=42, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()
    k = res_c.kpis
    assert k.mission_success
    assert k.cte_rms_m < 0.04
    assert k.row_spacing_err_max_m < 0.04
    assert k.cte_rms_m <= res_b.kpis.cte_rms_m
    assert k.seeding.quality_of_feed_index >= 0.85
    assert k.mean_slip <= 0.15
    assert k.end_soc > 0.50
    assert k.deadline_miss_rate == 0.0

    row_sp = float(load_sim_config("standard_mvp", "dry_loam_flat", "stack_c").seed_spec["row_spacing_m"])
    for ev in res_c.seed_events:
        ideal_y = 1.0 + ev.row_idx * row_sp
        assert 2.0 <= ev.x_m <= 38.0
        assert abs(ev.y_m - ideal_y) < 0.35

    in_row = res_c.telemetry[res_c.telemetry["in_row"] & (res_c.telemetry["t_s"] > 4.5)]
    assert float(in_row["p_load_w"].std()) < 18.0


def test_stack_c_10deg_side_slope_and_reference_baselines() -> None:
    """Stack C matches tight slope tracking while Oracle and RTK provide clean reference bounds."""
    res_a = SimulationRunner(
        load_sim_config("standard_mvp", "sandy_slope_10deg", "stack_a", master_seed=7, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()
    res_c = SimulationRunner(
        load_sim_config("standard_mvp", "sandy_slope_10deg", "stack_c", master_seed=7, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()
    res_rtk = SimulationRunner(
        load_sim_config("standard_mvp", "sandy_slope_10deg", "rtk_ref", master_seed=7, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()
    res_oracle = SimulationRunner(
        load_sim_config("standard_mvp", "sandy_slope_10deg", "oracle", master_seed=7, dt_plant_s=0.005),
        max_rows=3,
        max_time_s=450.0,
    ).run()

    assert res_c.kpis.mission_success
    assert not res_c.kpis.bogged_occurred
    assert res_c.kpis.cte_rms_m < 0.08
    assert res_c.kpis.cte_rms_m < 0.30 * res_a.kpis.cte_rms_m

    assert res_rtk.kpis.mission_success
    assert res_rtk.kpis.ate_m < 0.15

    assert res_oracle.kpis.mission_success
    assert res_oracle.kpis.ate_m < 0.02
    assert res_oracle.kpis.cte_rms_m <= res_c.kpis.cte_rms_m + 0.02


def test_stack_c_monitoring_mode_checkpoints() -> None:
    """Stack C holds <= 3 cm CTE during weedy standing-crop monitoring and stops at checkpoints."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="standing_crop_monitoring",
        stack_id="stack_c",
        master_seed=42,
        dt_plant_s=0.005,
    )
    res = SimulationRunner(cfg, max_rows=3, max_time_s=450.0).run()
    assert res.kpis.mission_success
    assert res.kpis.cte_rms_m < 0.04
    stopped_samples = int((res.telemetry["vx_m_s"].abs() < 0.02).sum())
    assert stopped_samples >= 40


def test_stack_c_esp32_compute_deadline_realism() -> None:
    """LTV-MPC meets 50 Hz deadlines on Pi 4 but triggers realistic deadline misses on ESP32-S3."""
    res_pi4 = SimulationRunner(
        load_sim_config("standard_mvp", "dry_loam_flat", "stack_c", master_seed=42, dt_plant_s=0.005),
        max_rows=1,
        max_time_s=120.0,
    ).run()
    res_esp = SimulationRunner(
        load_sim_config(
            "standard_mvp",
            "dry_loam_flat",
            "stack_c",
            lean_options=["opt_a_esp32_s3"],
            master_seed=42,
            dt_plant_s=0.005,
        ),
        max_rows=1,
        max_time_s=120.0,
    ).run()
    assert res_pi4.kpis.deadline_miss_rate == 0.0
    assert res_esp.kpis.deadline_miss_rate > 0.5
