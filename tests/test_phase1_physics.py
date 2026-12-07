"""Phase 1 physics, terramechanics, power, sensor, and determinism unit tests."""

from __future__ import annotations

import math
import numpy as np

from actuators.motor_drivers import create_motor_driver
from actuators.motors import DCGearMotor
from configs.loader import load_sim_config
from core.params import GRAVITY_M_S2, PA_PER_PSI
from core.rng import SeedManager
from core.types import ActuatorCommand
from environment.soil import LocalSoilProps
from environment.world import Environment
from plant.terramechanics import compute_wheel_soil_interaction
from plant.vehicle import RoverPlant
from power.battery import LiFePO4Battery
from sensors.sensor_suite import SensorSuite


def test_determinism_identical_logs() -> None:
    """Same master seed must produce identical trajectory and sensor streams."""
    outputs: list[tuple[float, float, float, float]] = []
    for _ in range(2):
        cfg = load_sim_config(build_id="standard_mvp", scenario_id="phase1_straight_line", master_seed=123)
        sm = SeedManager(cfg.master_seed)
        env = Environment(cfg, sm)
        plant = RoverPlant(cfg, initial_x=2.5, initial_y=1.0, initial_yaw=0.0)
        sensors = SensorSuite(cfg, sm)
        cmd = ActuatorCommand(pwm_left=0.5, pwm_right=0.5, tine_deployed=True)
        for _step in range(200):
            ps, pw = plant.step(0.005, cmd, env)
            sf = sensors.step(ps, pw, env, target_row_idx=0)
        outputs.append((ps.x_m, ps.y_m, pw.soc, sf.gnss_x_m))

    assert outputs[0] == outputs[1]


def test_static_ground_pressure_20kg_2_5_psi() -> None:
    """20 kg on four 8 cm wheels with 3.6 cm contact length gives ~2.47 PSI (<= 2.5 PSI static)."""
    fz_per_wheel = (20.0 * GRAVITY_M_S2) / 4.0
    # Rigid/compacted hardpan where sinkage z0 -> 0 so contact length equals static 3.6 cm footprint
    hardpan = LocalSoilProps(
        k_c=50000.0,
        k_phi=3.0e7,
        n=1.0,
        cohesion_pa=8000.0,
        friction_rad=math.radians(34.0),
        shear_k_m=0.015,
        bulk_density_kg_m3=1650.0,
        moisture=0.10,
        stickiness=0.02,
        rolling_res_base=0.02,
    )
    res_hard = compute_wheel_soil_interaction(
        normal_load_n=fz_per_wheel,
        wheel_radius_m=0.12,
        wheel_width_m=0.08,
        min_contact_length_m=0.036,
        wheel_omega_rad_s=3.5,
        wheel_ground_speed_m_s=0.42,
        soil=hardpan,
        is_driven=True,
        mud_mass_kg=0.0,
    )
    assert 2.35 <= res_hard.ground_pressure_psi <= 2.55

    # On compressible firm loam, sinkage increases contact arc so pressure stays < 2.5 PSI
    firm_soil = LocalSoilProps(
        k_c=5000.0,
        k_phi=1.5e6,
        n=1.0,
        cohesion_pa=6500.0,
        friction_rad=math.radians(32.0),
        shear_k_m=0.02,
        bulk_density_kg_m3=1500.0,
        moisture=0.16,
        stickiness=0.1,
        rolling_res_base=0.04,
    )
    res_firm = compute_wheel_soil_interaction(
        normal_load_n=fz_per_wheel,
        wheel_radius_m=0.12,
        wheel_width_m=0.08,
        min_contact_length_m=0.036,
        wheel_omega_rad_s=3.5,
        wheel_ground_speed_m_s=0.42,
        soil=firm_soil,
        is_driven=True,
        mud_mass_kg=0.0,
    )
    assert res_firm.ground_pressure_psi < 2.5

    # Passive narrow caster carrying 35 N exceeds 2.5 PSI locally (Risk #4)
    caster_res = compute_wheel_soil_interaction(
        normal_load_n=35.0,
        wheel_radius_m=0.04,
        wheel_width_m=0.025,
        min_contact_length_m=0.015,
        wheel_omega_rad_s=10.0,
        wheel_ground_speed_m_s=0.40,
        soil=hardpan,
        is_driven=False,
        mud_mass_kg=0.0,
    )
    assert caster_res.ground_pressure_psi > 2.5


def test_terramechanics_zero_slip_and_wet_clay_degradation() -> None:
    """Zero slip produces zero thrust smoothly; wet clay sinks deeper than firm loam."""
    firm = LocalSoilProps(4800.0, 1.25e6, 0.95, 6500.0, math.radians(32.0), 0.018, 1520.0, 0.18, 0.10, 0.04)
    mud = LocalSoilProps(420.0, 28000.0, 0.62, 2400.0, math.radians(7.5), 0.055, 1450.0, 0.46, 0.95, 0.22)

    zero_slip = compute_wheel_soil_interaction(
        normal_load_n=45.0,
        wheel_radius_m=0.12,
        wheel_width_m=0.08,
        min_contact_length_m=0.036,
        wheel_omega_rad_s=4.0,
        wheel_ground_speed_m_s=0.48,
        soil=firm,
        is_driven=True,
        mud_mass_kg=0.0,
    )
    assert math.isfinite(zero_slip.tractive_force_n)
    assert abs(zero_slip.tractive_force_n) < 1e-6

    slip_firm = compute_wheel_soil_interaction(45.0, 0.12, 0.08, 0.036, 4.5, 0.36, firm, True, 0.0)
    slip_mud = compute_wheel_soil_interaction(45.0, 0.12, 0.08, 0.036, 4.5, 0.36, mud, True, 0.3)
    assert slip_mud.sinkage_m > slip_firm.sinkage_m
    assert slip_mud.tractive_force_n < slip_firm.tractive_force_n
    assert slip_mud.motion_resistance_n > slip_firm.motion_resistance_n


def test_battery_and_motor_driver_limits() -> None:
    """Battery Coulomb-counting & L298N current/voltage limits behave consistently."""
    batt = LiFePO4Battery(capacity_ah=12.0, initial_soc=1.0)
    v_term, cutoff = batt.step(dt_s=3600.0, i_net_a=6.0, ambient_temp_c=25.0)
    assert not cutoff
    assert abs(batt.soc - 0.50) < 1e-6
    assert 12.6 < v_term < 13.3

    drv_bts = create_motor_driver("bts7960")
    drv_l298 = create_motor_driver("l298n")
    v_bts, cap_bts = drv_bts.compute_output_voltage(0.8, 13.0, 5.0)
    v_l298, cap_l298 = drv_l298.compute_output_voltage(0.8, 13.0, 2.0)
    assert v_bts > v_l298 + 1.5
    assert cap_bts > cap_l298

    motor = DCGearMotor()
    tau, cur = motor.step(0.001, v_applied_v=10.0, wheel_omega_rad_s=0.0, ambient_temp_c=25.0)
    assert tau > 0.0 and cur > 0.0


def test_straight_line_motion_flat_firm_soil() -> None:
    """Rover drives forward along +X cleanly on flat firm soil with equal left/right PWM."""
    cfg = load_sim_config(
        build_id="standard_mvp",
        scenario_id="dry_loam_flat",
        master_seed=7,
        overrides={"slope_x_deg": 0.0, "slope_y_deg": 0.0, "roughness_m": 0.0},
    )
    sm = SeedManager(7)
    env = Environment(cfg, sm)
    plant = RoverPlant(cfg, initial_x=2.5, initial_y=5.0, initial_yaw=0.0)
    cmd = ActuatorCommand(pwm_left=0.55, pwm_right=0.55, tine_deployed=False)
    for _ in range(2000):
        ps, pw = plant.step(0.005, cmd, env)
    assert ps.x_m > 6.0
    assert abs(ps.y_m - 5.0) < 0.35
    assert 40.0 < pw.p_load_w < 140.0
