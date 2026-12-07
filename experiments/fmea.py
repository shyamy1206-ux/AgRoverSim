"""Automated FMEA (Failure Modes and Effects Analysis) runner over Section 8 fault catalogue."""

from __future__ import annotations

import pandas as pd
from joblib import Parallel, delayed

from experiments.monte_carlo import run_single_mission
from faults.fault_engine import FAULT_CATALOGUE, FaultSpec, FaultInjector


# Occurrence ratings [1-10] reflecting smallholder agricultural field exposure
DEFAULT_OCCURRENCE: dict[str, int] = {
    "gnss_outage": 6,
    "camera_glare_blur": 8,
    "range_dropout": 7,
    "encoder_dropout": 3,
    "imu_dropout": 2,
    "imu_bias_jump": 5,
    "bno055_cal_loss": 6,
    "soil_probe_dropout": 4,
    "seeder_jam": 7,
    "mud_buildup": 6,
    "dust_storm": 6,
    "rain_squall": 5,
    "driver_thermal_derate": 4,
}


def _score_severity_detection(base_row: dict, faulty_row: dict, fault_id: str) -> tuple[int, int]:
    """Compute FMEA Severity [1-10] and Detection [1-10] from closed-loop impact & supervisor flags."""
    if not faulty_row["mission_success"] or faulty_row["bogged_occurred"]:
        severity = 9 if faulty_row["interventions"] > 0 else 8
    else:
        d_cte = max(0.0, faulty_row["cte_rms_m"] - base_row["cte_rms_m"])
        d_qfi = max(0.0, base_row["qfi"] - faulty_row["qfi"])
        severity = 2
        if d_cte > 0.08 or d_qfi > 0.10:
            severity = 7
        elif d_cte > 0.03 or d_qfi > 0.04:
            severity = 5
        elif d_cte > 0.01 or d_qfi > 0.01:
            severity = 3

    sup_ev = str(faulty_row.get("supervisor_events", ""))
    detected_by_sup = bool(sup_ev)
    # Lower Detection score = easier to detect (1 = certain supervisor alert, 9 = silent failure)
    if detected_by_sup:
        detection = 2
    elif fault_id in ("seeder_jam", "soil_probe_dropout", "camera_glare_blur"):
        # Hard to observe without optional add-on (e.g., StallGuard wire or drop sensor)
        detection = 7
    elif abs(faulty_row["cte_rms_m"] - base_row["cte_rms_m"]) > 0.05:
        detection = 5
    else:
        detection = 4
    return int(severity), int(detection)


def _eval_fault_case(
    fault_id: str,
    base_row: dict,
    build_id: str,
    scenario_id: str,
    stack_id: str,
    seed: int,
    start_s: float,
    duration_s: float | None,
    max_rows: int,
) -> dict:
    overrides = {"imu_type": "bno055"} if fault_id == "bno055_cal_loss" else None
    inj = FaultInjector([FaultSpec(fault_id=fault_id, start_s=start_s, duration_s=duration_s, severity=1.0)])
    row = run_single_mission(
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id=stack_id,
        seed=seed,
        overrides=overrides,
        fault_injector=inj,
        max_rows=max_rows,
        label=f"FMEA:{stack_id}:{fault_id}",
    )
    sev, det = _score_severity_detection(base_row, row, fault_id)
    occ = DEFAULT_OCCURRENCE.get(fault_id, 5)
    rpn = sev * occ * det
    return {
        "fault_id": fault_id,
        "description": FAULT_CATALOGUE[fault_id],
        "stack_id": stack_id,
        "scenario_id": scenario_id,
        "mission_success": row["mission_success"],
        "base_cte_rms_m": base_row["cte_rms_m"],
        "faulty_cte_rms_m": row["cte_rms_m"],
        "delta_cte_m": row["cte_rms_m"] - base_row["cte_rms_m"],
        "base_qfi": base_row["qfi"],
        "faulty_qfi": row["qfi"],
        "delta_qfi": row["qfi"] - base_row["qfi"],
        "interventions": row["interventions"],
        "supervisor_events": row["supervisor_events"],
        "severity": sev,
        "occurrence": occ,
        "detection": det,
        "rpn": rpn,
    }


def run_fmea_catalogue(
    fault_ids: list[str] | None = None,
    build_id: str = "standard_mvp",
    scenario_id: str = "dry_loam_flat",
    stack_id: str = "stack_c",
    seed: int = 42,
    start_s: float = 20.0,
    duration_s: float | None = 15.0,
    max_rows: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Run baseline + per-fault closed-loop simulations and rank by RPN = Severity * Occurrence * Detection."""
    fault_ids = fault_ids or list(FAULT_CATALOGUE.keys())
    base_row = run_single_mission(
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id=stack_id,
        seed=seed,
        max_rows=max_rows,
        label=f"FMEA:{stack_id}:nominal",
    )
    if n_jobs == 1 or len(fault_ids) <= 1:
        records = [
            _eval_fault_case(fid, base_row, build_id, scenario_id, stack_id, seed, start_s, duration_s, max_rows)
            for fid in fault_ids
        ]
    else:
        records = Parallel(n_jobs=n_jobs)(
            delayed(_eval_fault_case)(
                fid, base_row, build_id, scenario_id, stack_id, seed, start_s, duration_s, max_rows
            )
            for fid in fault_ids
        )
    df = pd.DataFrame(records).sort_values("rpn", ascending=False).reset_index(drop=True)
    return df
