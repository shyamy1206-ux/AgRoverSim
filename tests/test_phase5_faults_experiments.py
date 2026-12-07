"""Phase 5 tests: Section 8 fault-injection engine, StallGuard detection, E1-E6 runners, and FMEA."""

from __future__ import annotations

from types import SimpleNamespace
import pandas as pd
import pytest

from configs.loader import load_sim_config
from core.runner import SimulationRunner
from experiments import (
    run_e1_baseline_matrix,
    run_e2_terrain_soil_boundaries,
    run_e3_lean_ablation,
    run_e4_weather_thermal_stress,
    run_e5_seeding_metering_accuracy,
    run_e6_addon_roi,
    run_fmea_catalogue,
    run_single_mission,
)
from faults import FAULT_CATALOGUE, FaultInjector, FaultSpec, build_fault_injector


def test_fault_injector_transient_toggle_and_unknown_error() -> None:
    """FaultInjector toggles every catalogue fault inside [start_s, start_s+duration_s] cleanly."""
    dummy_bias_calls: list[float] = []
    plant = SimpleNamespace(
        mud_mass_kg=[0.0, 0.0, 0.0, 0.0],
        driver_left=SimpleNamespace(junction_temp_c=25.0),
        driver_right=SimpleNamespace(junction_temp_c=25.0),
    )
    sensors = SimpleNamespace(
        gnss=SimpleNamespace(fault_outage=False),
        camera=SimpleNamespace(fault_glare_or_blur=False),
        range_arr=SimpleNamespace(fault_dropout=False),
        encoders=SimpleNamespace(fault_dropout=False),
        imu=SimpleNamespace(
            fault_dropout=False,
            bno_cal_lost=False,
            inject_bias_jump=lambda delta_rad_s=0.03: dummy_bias_calls.append(delta_rad_s),
        ),
        soil_probe=SimpleNamespace(fault_dropout=False),
    )
    seeder = SimpleNamespace(jammed=False, clear_jam=lambda: setattr(seeder, "jammed", False))
    env = SimpleNamespace(weather=SimpleNamespace(dust_index=0.1, rain_start_s=-1.0, rain_rate_mm_hr=0.0))

    specs = [FaultSpec(fault_id=fid, start_s=5.0, duration_s=10.0) for fid in FAULT_CATALOGUE]
    inj = FaultInjector(specs)

    inj.apply(2.0, plant, sensors, seeder, env)
    assert len(inj.events) == 0

    inj.apply(5.0, plant, sensors, seeder, env)
    assert sensors.gnss.fault_outage is True
    assert sensors.camera.fault_glare_or_blur is True
    assert sensors.range_arr.fault_dropout is True
    assert sensors.encoders.fault_dropout is True
    assert sensors.imu.fault_dropout is True
    assert sensors.imu.bno_cal_lost is True
    assert sensors.soil_probe.fault_dropout is True
    assert seeder.jammed is True
    assert sum(plant.mud_mass_kg) > 0.0
    assert env.weather.dust_index >= 0.85
    assert env.weather.rain_rate_mm_hr >= 5.0
    assert plant.driver_left.junction_temp_c > 100.0
    assert len(dummy_bias_calls) == 1

    inj.apply(15.5, plant, sensors, seeder, env)
    assert sensors.gnss.fault_outage is False
    assert sensors.camera.fault_glare_or_blur is False
    assert sensors.imu.fault_dropout is False
    assert seeder.jammed is False
    assert sum(plant.mud_mass_kg) == 0.0
    assert abs(env.weather.dust_index - 0.1) < 1e-6

    with pytest.raises(KeyError):
        FaultInjector([FaultSpec(fault_id="nonexistent_fault", start_s=0.0)]).apply(
            1.0, plant, sensors, seeder, env
        )


def test_stallguard_jam_detection_with_addon() -> None:
    """StallGuard add-on detects metering jam in supervisor telemetry while bare build stays silent."""
    inj_no_sg = build_fault_injector("seeder_jam", start_s=15.0, duration_s=15.0)
    res_no_sg = SimulationRunner(
        load_sim_config("standard_mvp", "dry_loam_flat", "stack_c", master_seed=42, dt_plant_s=0.005),
        max_rows=1,
        max_time_s=60.0,
    ).run(fault_injector=inj_no_sg)

    inj_sg = build_fault_injector("seeder_jam", start_s=15.0, duration_s=15.0)
    res_sg = SimulationRunner(
        load_sim_config(
            "standard_mvp",
            "dry_loam_flat",
            "stack_c",
            addons=["stallguard_wire"],
            master_seed=42,
            dt_plant_s=0.005,
        ),
        max_rows=1,
        max_time_s=60.0,
    ).run(fault_injector=inj_sg)

    ev_no_sg = {e.event_type for e in res_no_sg.supervisor_events}
    ev_sg = {e.event_type for e in res_sg.supervisor_events}
    assert "SEEDER_JAM" not in ev_no_sg
    assert "SEEDER_JAM" in ev_sg
    assert res_sg.kpis.seeding.total_seeds_dropped < 250


def test_stack_c_recovers_from_transient_gnss_and_imu_dropouts() -> None:
    """Stack C survives mid-row GNSS blackout + brief IMU dropout and completes planting safely."""
    inj = FaultInjector(
        [
            FaultSpec(fault_id="gnss_outage", start_s=20.0, duration_s=18.0),
            FaultSpec(fault_id="imu_dropout", start_s=45.0, duration_s=1.8),
        ]
    )
    row = run_single_mission(
        build_id="standard_mvp",
        scenario_id="dry_loam_flat",
        stack_id="stack_c",
        seed=42,
        fault_injector=inj,
        max_rows=2,
        max_time_s=300.0,
    )
    assert row["mission_success"] is True
    assert row["cte_rms_m"] < 0.08
    assert "IMU_DROPOUT" in row["supervisor_events"]
    assert "gnss_outage" in row["fault_events"]


def test_experiment_runners_e1_to_e6_and_fmea() -> None:
    """E1-E6 experiment helpers and FMEA runner produce valid, deterministic KPI tables."""
    df_e1 = run_e1_baseline_matrix(
        stacks=["stack_b", "stack_c"], scenarios=["dry_loam_flat"], seeds=[42], max_rows=1, n_jobs=-1
    )
    assert isinstance(df_e1, pd.DataFrame) and len(df_e1) == 2
    assert set(df_e1["stack_id"]) == {"stack_b", "stack_c"}
    assert df_e1["mission_success"].all()

    df_e2 = run_e2_terrain_soil_boundaries(
        slopes_y_deg=[0.5, 10.0], moistures=[0.10], stack_ids=["stack_c"], seed=7, max_rows=1, n_jobs=-1
    )
    assert len(df_e2) == 3
    assert df_e2["mission_success"].all()

    df_e3 = run_e3_lean_ablation(
        lean_combos=[[], ["opt_c_pvc_hdpe_body"]], stack_id="stack_b", seed=42, max_rows=1, n_jobs=-1
    )
    assert len(df_e3) == 3
    assert float(df_e3.loc[df_e3["label"] == "E3:standard_mvp", "cost_inr"].iloc[0]) > float(
        df_e3.loc[df_e3["label"] == "E3:lean:opt_c_pvc_hdpe_body", "cost_inr"].iloc[0]
    )

    df_e4 = run_e4_weather_thermal_stress(seed=42, max_rows=1, n_jobs=-1)
    assert len(df_e4) == 3

    df_e5 = run_e5_seeding_metering_accuracy(speeds_m_s=[0.48], seed=42, max_rows=1, n_jobs=-1)
    assert len(df_e5) == 3
    jam_sg = df_e5.loc[df_e5["label"] == "E5:jam:with_stallguard"].iloc[0]
    assert "SEEDER_JAM" in jam_sg["supervisor_events"]

    df_e6 = run_e6_addon_roi(
        addons_list=["ir_drop_beam", "stallguard_wire"],
        scenario_id="dry_loam_flat",
        stack_id="stack_c",
        max_rows=1,
        n_jobs=-1,
    )
    assert len(df_e6) == 3
    assert float(df_e6.loc[df_e6["addons"] == "stallguard_wire", "cost_inr"].iloc[0]) > float(
        df_e6.loc[df_e6["addons"] == "", "cost_inr"].iloc[0]
    )

    df_fmea = run_fmea_catalogue(
        fault_ids=["gnss_outage", "imu_dropout", "seeder_jam", "driver_thermal_derate"],
        stack_id="stack_c",
        max_rows=1,
        n_jobs=-1,
    )
    assert len(df_fmea) == 4
    assert df_fmea["rpn"].is_monotonic_decreasing
    assert (df_fmea["severity"].between(1, 10)).all()
    assert (df_fmea["occurrence"].between(1, 10)).all()
    assert (df_fmea["detection"].between(1, 10)).all()
