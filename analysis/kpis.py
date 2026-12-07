"""Mission KPI computation against Section 10 thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from configs.loader import SimConfig
from core.params import M2_PER_ACRE
from core.types import SeedDropEvent
from seeding.metrics import SeedingMetrics, compute_seeding_metrics


@dataclass
class MissionKPIs:
    """Complete KPI summary for one simulation run."""

    config_hash: str
    stack_id: str
    build_id: str
    scenario_id: str
    seed: int
    mission_success: bool
    interventions: int
    duration_s: float
    area_covered_acres: float
    cte_rms_m: float
    cte_p95_m: float
    cte_max_spike_dur_s: float
    row_spacing_err_max_m: float
    mean_slip: float
    bogged_occurred: bool
    max_static_psi: float
    max_dynamic_psi: float
    energy_used_wh: float
    energy_solar_wh: float
    wh_per_acre: float
    minutes_per_acre: float
    end_soc: float
    ate_m: float
    deadline_miss_rate: float
    seeding: SeedingMetrics


def evaluate_mission_kpis(
    cfg: SimConfig,
    telemetry: pd.DataFrame,
    seed_events: list[SeedDropEvent],
    completed_rows: int,
    total_target_rows: int,
    interventions: int,
    deadline_misses: int,
    control_ticks: int,
) -> MissionKPIs:
    """Compute Section 10 KPIs from logged telemetry and seed drop events."""
    th: dict[str, Any] = cfg.thresholds
    row_df = telemetry[telemetry["in_row"] == True] if "in_row" in telemetry.columns else telemetry
    if len(row_df) == 0:
        row_df = telemetry

    cte_vals = np.abs(row_df["true_cte_m"].to_numpy(dtype=float))
    cte_rms = float(np.sqrt(np.mean(cte_vals ** 2))) if len(cte_vals) else 0.0
    cte_p95 = float(np.percentile(cte_vals, 95)) if len(cte_vals) else 0.0

    # Longest contiguous duration where |CTE| > 0.10 m
    dt_log = float(np.median(np.diff(telemetry["t_s"].to_numpy()))) if len(telemetry) > 1 else 0.05
    spike_limit = float(th["cross_track_spike_limit_m"])
    max_spike_dur = 0.0
    cur_dur = 0.0
    for val in cte_vals:
        if val > spike_limit:
            cur_dur += dt_log
            max_spike_dur = max(max_spike_dur, cur_dur)
        else:
            cur_dur = 0.0

    # Pass-to-pass row-spacing error
    row_means = row_df.groupby("row_idx")["y_m"].mean() if "row_idx" in row_df.columns else pd.Series(dtype=float)
    if len(row_means) >= 2:
        spacings = np.diff(row_means.to_numpy())
        row_spacing_err_max = float(np.max(np.abs(spacings - float(cfg.seed_spec["row_spacing_m"]))))
    else:
        row_spacing_err_max = 0.0

    # Seeding ISO 7256-1 metrics
    planted_dist = max(0.0, len(row_df) * float(row_df["vx_m_s"].abs().mean() if len(row_df) else 0.0) * dt_log)
    seeding = compute_seeding_metrics(
        seed_events, float(cfg.seed_spec["seed_spacing_m"]), planted_dist
    )

    mean_slip = float(telemetry["mean_slip"].mean()) if len(telemetry) else 0.0
    bogged = bool(telemetry["is_bogged"].any()) if "is_bogged" in telemetry.columns else False
    max_stat_psi = float(telemetry["p_static_psi"].max()) if len(telemetry) else 0.0
    max_dyn_psi = float(telemetry["p_dynamic_psi"].max()) if len(telemetry) else 0.0

    duration_s = float(telemetry["t_s"].iloc[-1]) if len(telemetry) else 0.0
    energy_used = float(telemetry["energy_used_wh"].iloc[-1]) if len(telemetry) else 0.0
    energy_solar = float(telemetry["energy_solar_wh"].iloc[-1]) if len(telemetry) else 0.0
    end_soc = float(telemetry["soc"].iloc[-1]) if len(telemetry) else 0.0

    row_len = float(cfg.scenario["plot_length_m"]) - 2.0 * float(cfg.scenario["headland_m"])
    area_m2 = max(1.0, completed_rows * row_len * float(cfg.seed_spec["row_spacing_m"]))
    area_acres = area_m2 / M2_PER_ACRE
    wh_per_acre = (energy_used - energy_solar) / max(1e-4, area_acres)
    min_per_acre = (duration_s / 60.0) / max(1e-4, area_acres)

    ate_m = float(
        np.sqrt(np.mean((telemetry["x_m"] - telemetry["est_x_m"]) ** 2 + (telemetry["y_m"] - telemetry["est_y_m"]) ** 2))
    ) if "est_x_m" in telemetry.columns and len(telemetry) else 0.0

    plot_done = completed_rows >= total_target_rows
    mission_success = bool(
        plot_done and interventions == 0 and end_soc >= float(th["min_end_soc"]) and not bogged
    )

    return MissionKPIs(
        config_hash=cfg.config_hash,
        stack_id=cfg.stack_id,
        build_id=cfg.build_id,
        scenario_id=cfg.scenario_id,
        seed=cfg.master_seed,
        mission_success=mission_success,
        interventions=interventions,
        duration_s=duration_s,
        area_covered_acres=area_acres,
        cte_rms_m=cte_rms,
        cte_p95_m=cte_p95,
        cte_max_spike_dur_s=max_spike_dur,
        row_spacing_err_max_m=row_spacing_err_max,
        mean_slip=mean_slip,
        bogged_occurred=bogged,
        max_static_psi=max_stat_psi,
        max_dynamic_psi=max_dyn_psi,
        energy_used_wh=energy_used,
        energy_solar_wh=energy_solar,
        wh_per_acre=wh_per_acre,
        minutes_per_acre=min_per_acre,
        end_soc=end_soc,
        ate_m=ate_m,
        deadline_miss_rate=deadline_misses / max(1, control_ticks),
        seeding=seeding,
    )
