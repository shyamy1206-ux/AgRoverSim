"""Phase 2 validation tests (Section 11): analytic kinematics, ideal seeding, sanity checks, Stack A."""

from __future__ import annotations

import math
import numpy as np

from configs.loader import load_sim_config
from core.rng import SeedManager
from core.runner import SimulationRunner
from core.types import ActuatorCommand, PlantState, PowerState, SeedOutcome, SensorFrame, WheelState
from environment.world import Environment
from estimators.stack_a_estimator import StackAEstimator
from plant.vehicle import RoverPlant
from seeding.metering import SeedMeteringSimulator
from seeding.metrics import compute_seeding_metrics


def test_zero_slip_straight_and_circle_odometry_matches_truth() -> None:
    """Zero-noise, zero-slip straight line and circle runs match analytic kinematics."""
    est = StackAEstimator(track_width_m=0.46, effective_track_mult=1.0, use_mag_gated=False)
    est.reset(0.0, 0.0, 0.0)
    dt = 0.01

    # 1. Straight line at v = 0.50 m/s for 4.0 s -> x = 2.0 m, y = 0.0 m
    for k in range(400):
        sf = SensorFrame(
            t_s=(k + 1) * dt,
            enc_valid=True,
            enc_vel_left_m_s=0.50,
            enc_vel_right_m_s=0.50,
            imu_valid=True,
            gyro_rad_s=np.array([0.0, 0.0, 0.0]),
            accel_m_s2=np.array([0.0, 0.0, 9.81]),
        )
        out = est.step(dt, sf, ActuatorCommand(pwm_left=0.5, pwm_right=0.5))
    assert abs(out.x_m - 2.0) < 1e-6
    assert abs(out.y_m) < 1e-6
    assert abs(out.yaw_rad) < 1e-6

    # 2. Half-circle of radius R = 1.0 m at v = 0.50 m/s, omega = 0.50 rad/s for t = pi / 0.5 s
    est.reset(0.0, 0.0, 0.0)
    b = 0.46
    v = 0.50
    omega = 0.50
    v_l = v - 0.5 * b * omega
    v_r = v + 0.5 * b * omega
    steps = int(round((math.pi / omega) / dt))
    for k in range(steps):
        sf = SensorFrame(
            t_s=(k + 1) * dt,
            enc_valid=True,
            enc_vel_left_m_s=v_l,
            enc_vel_right_m_s=v_r,
            imu_valid=True,
            gyro_rad_s=np.array([0.0, 0.0, omega]),
            accel_m_s2=np.array([0.0, 0.0, 9.81]),
        )
        out = est.step(dt, sf, ActuatorCommand(pwm_left=0.4, pwm_right=0.6))

    # Analytic endpoint after 180 deg turn of radius R=1 m: x ~ 0, y ~ 2.0 m, yaw ~ pi
    assert abs(out.x_m) < 0.02
    assert abs(out.y_m - 2.0) < 0.02
    assert abs(abs(out.yaw_rad) - math.pi) < 0.02


def test_ideal_metering_exact_target_spacing() -> None:
    """Ideal zero-miss/zero-bounce metering at constant speed matches target spacing."""
    cfg = load_sim_config(build_id="standard_mvp", scenario_id="dry_loam_flat", master_seed=1)
    sm = SeedManager(1)
    env = Environment(cfg, sm)
    seeder = SeedMeteringSimulator(cfg, sm.stream("ideal_seed"))
    seeder.restitution = 0.0
    # Force deterministic single-cell drops by monkeypatching cell fill for analytic test
    seeder._evaluate_cell_fill = lambda _p, _e: (SeedOutcome.GOOD, 1)  # type: ignore[method-assign]

    target_sp = float(cfg.seed_spec["seed_spacing_m"])
    v = 0.44
    stepper_hz = (v / target_sp) * seeder.steps_per_cell
    dt = 0.005
    plant = PlantState(
        t_s=0.0,
        vx_body_m_s=v,
        wheels=[WheelState("FL", sinkage_m=0.0)],
    )
    pwr = PowerState(v_batt_v=13.2)

    for k in range(2000):  # 10 s -> 4.4 m -> ~20 seeds
        plant.t_s = (k + 1) * dt
        plant.x_m += v * dt
        seeder.step(dt, stepper_hz, True, 0.03, 0, plant, pwr, env)

    metrics = compute_seeding_metrics(seeder.events, target_sp, total_planted_distance_m=4.4)
    assert metrics.total_events >= 18
    assert abs(metrics.mean_spacing_m - target_sp) < 0.025
    assert metrics.quality_of_feed_index >= 0.95


def test_back_of_envelope_power_endurance_and_gnss_checks() -> None:
    """Section 11 sanity check: 60-120 W driving on tilled soil, 1-3 h pack life, GNSS > row spacing."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="phase1_straight_line",
        master_seed=11,
        dt_plant_s=0.005,
    )
    sm = SeedManager(11)
    env = Environment(cfg, sm)
    plant = RoverPlant(cfg, initial_x=2.5, initial_y=1.0, initial_yaw=0.0)
    cmd = ActuatorCommand(pwm_left=0.52, pwm_right=0.52, stepper_rate_hz=200.0, tine_deployed=True)

    powers = []
    speeds = []
    for k in range(2000):  # 10 s settled driving on freshly tilled loam
        ps, pw = plant.step(0.005, cmd, env)
        if k > 600:
            powers.append(pw.p_load_w)
            speeds.append(ps.vx_body_m_s)

    avg_p = float(np.mean(powers))
    avg_v = float(np.mean(speeds))
    assert 0.30 <= avg_v <= 0.65
    assert 50.0 <= avg_p <= 130.0

    # 12 Ah * 12.8 V = 153.6 Wh => usable (to 20% SoC reserve) ~ 122.9 Wh => 1-3 hours
    usable_wh = 12.0 * 12.8 * 0.80
    endurance_h = usable_wh / avg_p
    assert 0.9 <= endurance_h <= 3.5

    # Risk #1: u-blox NEO-M8N 2.5 m CEP is larger than 0.3-0.9 m crop row spacing
    assert 2.5 > float(cfg.seed_spec["row_spacing_m"])


def test_stack_a_multi_row_mission() -> None:
    """Stack A completes a 3-row boustrophedon pass on flat dry loam with bounded CTE & smooth power."""
    cfg = load_sim_config(
        build_id="lean_test_mule",
        scenario_id="dry_loam_flat",
        stack_id="stack_a",
        master_seed=42,
        dt_plant_s=0.005,
    )
    runner = SimulationRunner(cfg, max_rows=3, max_time_s=450.0)
    res = runner.run()
    assert res.kpis.mission_success
    assert res.kpis.duration_s > 60.0
    assert len(res.seed_events) > 100
    assert res.kpis.cte_rms_m < 0.25
    assert res.kpis.end_soc > 0.50

    # Verify steady row-following load power is smooth (not chattering 15-105 W)
    in_row = res.telemetry[res.telemetry["in_row"] & (res.telemetry["t_s"] > 4.0)]
    assert float(in_row["p_load_w"].std()) < 15.0
