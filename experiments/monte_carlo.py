"""Monte Carlo, ablation, terrain failure-boundary, and add-on ROI experiments (E1-E6)."""

from __future__ import annotations

from typing import Any
from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from configs.loader import load_sim_config
from core.runner import SimulationRunner
from faults.fault_engine import FaultInjector, build_fault_injector


def run_single_mission(
    build_id: str = "standard_mvp",
    scenario_id: str = "dry_loam_flat",
    stack_id: str = "stack_c",
    seed: int = 42,
    lean_options: list[str] | None = None,
    addons: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
    fault_injector: FaultInjector | None = None,
    max_rows: int | None = 3,
    max_time_s: float = 450.0,
    dt_plant_s: float = 0.005,
    label: str = "",
) -> dict[str, Any]:
    """Execute one deterministic mission and return flat KPI + hardware metadata record."""
    cfg = load_sim_config(
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id=stack_id,
        master_seed=seed,
        lean_options=lean_options,
        addons=addons,
        dt_plant_s=dt_plant_s,
        overrides=overrides,
    )
    if fault_injector is not None:
        fault_injector.reset()
    res = SimulationRunner(cfg, max_rows=max_rows, max_time_s=max_time_s).run(
        fault_injector=fault_injector
    )
    k = res.kpis
    sup_flags = sorted({e.event_type for e in res.supervisor_events})
    fault_events = [e.fault_id for e in fault_injector.events] if fault_injector is not None else []
    max_batt_temp = float(res.telemetry["p_load_w"].max()) if len(res.telemetry) else 0.0  # Peak load proxy
    return {
        "label": label or f"{build_id}:{stack_id}:{scenario_id}",
        "config_hash": k.config_hash,
        "build_id": build_id,
        "scenario_id": scenario_id,
        "stack_id": stack_id,
        "seed": seed,
        "cost_inr": float(cfg.build["cost_inr"]),
        "mass_kg": float(cfg.build["base_mass_kg"]),
        "lean_options": ",".join(lean_options or []),
        "addons": ",".join(addons or []),
        "mission_success": bool(k.mission_success),
        "interventions": int(k.interventions),
        "duration_s": float(k.duration_s),
        "area_acres": float(k.area_covered_acres),
        "cte_rms_m": float(k.cte_rms_m),
        "cte_p95_m": float(k.cte_p95_m),
        "cte_spike_dur_s": float(k.cte_max_spike_dur_s),
        "row_spacing_err_max_m": float(k.row_spacing_err_max_m),
        "ate_m": float(k.ate_m),
        "mean_slip": float(k.mean_slip),
        "bogged_occurred": bool(k.bogged_occurred),
        "max_static_psi": float(k.max_static_psi),
        "max_dynamic_psi": float(k.max_dynamic_psi),
        "qfi": float(k.seeding.quality_of_feed_index),
        "miss_index": float(k.seeding.miss_index),
        "multiples_index": float(k.seeding.multiples_index),
        "spacing_cv": float(k.seeding.spacing_cv),
        "coverage_rate": float(k.seeding.coverage_rate),
        "energy_used_wh": float(k.energy_used_wh),
        "energy_solar_wh": float(k.energy_solar_wh),
        "wh_per_acre": float(k.wh_per_acre),
        "end_soc": float(k.end_soc),
        "deadline_miss_rate": float(k.deadline_miss_rate),
        "peak_power_w": max_batt_temp,
        "supervisor_events": ",".join(sup_flags),
        "fault_events": ",".join(sorted(set(fault_events))),
    }


def _parallel_run(tasks: list[dict[str, Any]], n_jobs: int = 1) -> pd.DataFrame:
    if n_jobs == 1 or len(tasks) <= 1:
        rows = [run_single_mission(**t) for t in tasks]
    else:
        rows = Parallel(n_jobs=n_jobs)(delayed(run_single_mission)(**t) for t in tasks)
    return pd.DataFrame(rows)


def run_e1_baseline_matrix(
    stacks: list[str] | None = None,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    build_id: str = "standard_mvp",
    max_rows: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """E1: Multi-seed baseline comparison across autonomy stacks and benchmark scenarios."""
    stacks = stacks or ["stack_a", "stack_b", "stack_c", "rtk_ref", "oracle"]
    scenarios = scenarios or ["dry_loam_flat", "sandy_slope_10deg", "standing_crop_monitoring"]
    seeds = seeds or [7, 42]
    tasks = [
        {
            "build_id": build_id,
            "scenario_id": sc,
            "stack_id": st,
            "seed": sd,
            "max_rows": max_rows,
            "label": f"E1:{st}:{sc}",
        }
        for sc in scenarios
        for st in stacks
        for sd in seeds
    ]
    return _parallel_run(tasks, n_jobs=n_jobs)


def run_e2_terrain_soil_boundaries(
    slopes_y_deg: list[float] | None = None,
    moistures: list[float] | None = None,
    stack_ids: list[str] | None = None,
    seed: int = 7,
    max_rows: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """E2: Parametric failure-boundary sweep over side-slope angle and soil moisture."""
    slopes = slopes_y_deg if slopes_y_deg is not None else [0.5, 5.0, 10.0, 15.0]
    moistures = moistures if moistures is not None else [0.10, 0.25, 0.36]
    stack_ids = stack_ids or ["stack_b", "stack_c"]
    tasks: list[dict[str, Any]] = []
    for st in stack_ids:
        for slp in slopes:
            tasks.append(
                {
                    "build_id": "standard_mvp",
                    "scenario_id": "dry_loam_flat",
                    "stack_id": st,
                    "seed": seed,
                    "overrides": {"slope_y_deg": float(slp)},
                    "max_rows": max_rows,
                    "label": f"E2_slope:{st}:{slp:.1f}deg",
                }
            )
        for mst in moistures:
            tasks.append(
                {
                    "build_id": "standard_mvp",
                    "scenario_id": "wet_clay_flat",
                    "stack_id": st,
                    "seed": seed,
                    "overrides": {"soil.moisture_nom": float(mst)},
                    "max_rows": max_rows,
                    "label": f"E2_moist:{st}:{mst:.2f}",
                }
            )
    return _parallel_run(tasks, n_jobs=n_jobs)


def run_e3_lean_ablation(
    lean_combos: list[list[str]] | None = None,
    scenario_id: str = "dry_loam_flat",
    stack_id: str = "stack_b",
    seed: int = 42,
    max_rows: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """E3: Lean cost/mass ablation across individual & combined lean hardware options."""
    combos = (
        lean_combos
        if lean_combos is not None
        else [
            [],
            ["opt_a_esp32_s3"],
            ["opt_b_2wd_casters"],
            ["opt_c_pvc_hdpe_body"],
            ["opt_d_phone_bt_gnss"],
            ["opt_l298n_driver"],
            ["opt_a_esp32_s3", "opt_b_2wd_casters", "opt_c_pvc_hdpe_body"],
        ]
    )
    tasks: list[dict[str, Any]] = [
        {
            "build_id": "standard_mvp",
            "scenario_id": scenario_id,
            "stack_id": stack_id,
            "seed": seed,
            "max_rows": max_rows,
            "label": "E3:standard_mvp",
        }
    ]
    for opts in combos:
        tasks.append(
            {
                "build_id": "lean_test_mule",
                "scenario_id": scenario_id,
                "stack_id": stack_id,
                "seed": seed,
                "lean_options": opts,
                "max_rows": max_rows,
                "label": f"E3:lean:{'+'.join(opts) if opts else 'base'}",
            }
        )
    return _parallel_run(tasks, n_jobs=n_jobs)


def run_e4_weather_thermal_stress(
    seed: int = 42,
    max_rows: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """E4: Thermal envelope & monsoon stress across drivers and solar configurations."""
    tasks = [
        {
            "build_id": "standard_mvp",
            "scenario_id": "hot_dusty_summer",
            "stack_id": "stack_c",
            "seed": seed,
            "max_rows": max_rows,
            "label": "E4:summer:bts7960_solar",
        },
        {
            "build_id": "lean_test_mule",
            "scenario_id": "hot_dusty_summer",
            "stack_id": "stack_b",
            "lean_options": ["opt_l298n_driver"],
            "seed": seed,
            "max_rows": max_rows,
            "label": "E4:summer:l298n_nosolar",
        },
        {
            "build_id": "standard_mvp",
            "scenario_id": "monsoon_mud_rain",
            "stack_id": "stack_c",
            "seed": seed,
            "overrides": {"rain_start_s": 40.0, "rain_rate_mm_hr": 20.0},
            "max_rows": max_rows,
            "label": "E4:monsoon_early_rain:stack_c",
        },
    ]
    return _parallel_run(tasks, n_jobs=n_jobs)


def run_e5_seeding_metering_accuracy(
    speeds_m_s: list[float] | None = None,
    seed: int = 42,
    max_rows: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """E5: Seeding ISO-7256 uniformity across cruise speeds and StallGuard jam injection."""
    speeds = speeds_m_s if speeds_m_s is not None else [0.35, 0.48, 0.65]
    tasks: list[dict[str, Any]] = [
        {
            "build_id": "standard_mvp",
            "scenario_id": "dry_loam_flat",
            "stack_id": "stack_c",
            "seed": seed,
            "overrides": {"cruise_speed_m_s": float(v)},
            "max_rows": max_rows,
            "label": f"E5:speed:{v:.2f}",
        }
        for v in speeds
    ]
    # Include transient metering jam with vs without StallGuard wiring
    tasks.append(
        {
            "build_id": "standard_mvp",
            "scenario_id": "dry_loam_flat",
            "stack_id": "stack_c",
            "seed": seed,
            "fault_injector": build_fault_injector("seeder_jam", start_s=25.0, duration_s=12.0),
            "max_rows": max_rows,
            "label": "E5:jam:no_stallguard",
        }
    )
    tasks.append(
        {
            "build_id": "standard_mvp",
            "scenario_id": "dry_loam_flat",
            "stack_id": "stack_c",
            "addons": ["stallguard_wire"],
            "seed": seed,
            "fault_injector": build_fault_injector("seeder_jam", start_s=25.0, duration_s=12.0),
            "max_rows": max_rows,
            "label": "E5:jam:with_stallguard",
        }
    )
    return _parallel_run(tasks, n_jobs=n_jobs)


def run_e6_addon_roi(
    addons_list: list[str] | None = None,
    build_id: str = "lean_test_mule",
    scenario_id: str = "standing_crop_monitoring",
    stack_id: str = "stack_b",
    seed: int = 42,
    max_rows: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """E6: Cost/benefit ROI ranking for individual optional sensor/hardware add-ons."""
    addons_list = addons_list or [
        "ir_drop_beam",
        "ina226_current_sense",
        "stallguard_wire",
        "headland_markers",
        "waterproof_ultrasonic",
    ]
    tasks: list[dict[str, Any]] = [
        {
            "build_id": build_id,
            "scenario_id": scenario_id,
            "stack_id": stack_id,
            "seed": seed,
            "max_rows": max_rows,
            "label": f"E6:base:{build_id}",
        }
    ]
    for ad in addons_list:
        tasks.append(
            {
                "build_id": build_id,
                "scenario_id": scenario_id,
                "stack_id": stack_id,
                "addons": [ad],
                "seed": seed,
                "max_rows": max_rows,
                "label": f"E6:addon:{ad}",
            }
        )
    return _parallel_run(tasks, n_jobs=n_jobs)


def run_monte_carlo_sweep(
    param_names: list[str],
    samples: np.ndarray,
    build_id: str = "standard_mvp",
    scenario_id: str = "dry_loam_flat",
    stack_id: str = "stack_c",
    base_seed: int = 100,
    max_rows: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Evaluate a parameter sample matrix (e.g., SALib Sobol/Morris samples) for sensitivity analysis."""
    tasks = []
    for idx, row in enumerate(samples):
        ov = {name: float(val) for name, val in zip(param_names, row)}
        tasks.append(
            {
                "build_id": build_id,
                "scenario_id": scenario_id,
                "stack_id": stack_id,
                "seed": base_seed + idx,
                "overrides": ov,
                "max_rows": max_rows,
                "label": f"MC:{idx}",
            }
        )
    df = _parallel_run(tasks, n_jobs=n_jobs)
    for j, name in enumerate(param_names):
        df[f"param_{name}"] = samples[:, j]
    return df
