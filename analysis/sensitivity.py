"""SALib Morris elementary-effects & Sobol variance-based global sensitivity analysis (Phase 6)."""

from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_analyze
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import morris as morris_sample
from SALib.sample import sobol as sobol_sample


DEFAULT_SENSITIVITY_BOUNDS: dict[str, tuple[float, float]] = {
    "slope_y_deg": (0.0, 10.0),
    "soil.moisture_nom": (0.10, 0.34),
    "roughness_m": (0.008, 0.030),
    "weed_density": (0.02, 0.35),
    "sky_visibility": (0.50, 0.95),
    "cruise_speed_m_s": (0.35, 0.60),
}

DEFAULT_SENSITIVITY_OUTPUTS: tuple[str, ...] = (
    "cte_rms_m",
    "mean_slip",
    "qfi",
    "wh_per_acre",
)


def build_salib_problem(
    param_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """Create a SALib problem dictionary from {parameter_name: (low, high)}."""
    bounds_map = dict(param_bounds or DEFAULT_SENSITIVITY_BOUNDS)
    names = list(bounds_map.keys())
    bounds = [list(bounds_map[k]) for k in names]
    return {
        "num_vars": len(names),
        "names": names,
        "bounds": bounds,
    }


def run_morris_sensitivity(
    param_bounds: dict[str, tuple[float, float]] | None = None,
    outputs: Sequence[str] = DEFAULT_SENSITIVITY_OUTPUTS,
    num_trajectories: int = 6,
    num_levels: int = 4,
    build_id: str = "standard_mvp",
    scenario_id: str = "dry_loam_flat",
    stack_id: str = "stack_c",
    seed: int = 42,
    max_rows: int = 1,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run SALib Morris screening and return (sample_results_df, morris_indices_df)."""
    from experiments.monte_carlo import run_monte_carlo_sweep

    problem = build_salib_problem(param_bounds)
    X = morris_sample.sample(
        problem,
        N=num_trajectories,
        num_levels=num_levels,
        seed=seed,
    )
    samples_df = run_monte_carlo_sweep(
        param_names=problem["names"],
        samples=X,
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id=stack_id,
        base_seed=seed + 1000,
        max_rows=max_rows,
        n_jobs=n_jobs,
    )

    records: list[dict] = []
    for out_col in outputs:
        if out_col not in samples_df.columns:
            continue
        Y = samples_df[out_col].to_numpy(dtype=float)
        res = morris_analyze.analyze(
            problem,
            X,
            Y,
            num_levels=num_levels,
            conf_level=0.95,
            seed=seed,
        )
        for i, name in enumerate(problem["names"]):
            records.append(
                {
                    "output": out_col,
                    "parameter": name,
                    "mu": float(res["mu"][i]),
                    "mu_star": float(res["mu_star"][i]),
                    "mu_star_conf": float(res["mu_star_conf"][i]),
                    "sigma": float(res["sigma"][i]),
                }
            )

    morris_df = (
        pd.DataFrame(records)
        .sort_values(["output", "mu_star"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return samples_df, morris_df


def run_sobol_sensitivity(
    param_bounds: dict[str, tuple[float, float]] | None = None,
    outputs: Sequence[str] = DEFAULT_SENSITIVITY_OUTPUTS,
    n_base: int = 8,
    build_id: str = "standard_mvp",
    scenario_id: str = "dry_loam_flat",
    stack_id: str = "stack_c",
    seed: int = 42,
    max_rows: int = 1,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run SALib first/total-order Sobol sensitivity analysis (N*(D+2) Saltelli samples)."""
    from experiments.monte_carlo import run_monte_carlo_sweep

    problem = build_salib_problem(param_bounds)
    X = sobol_sample.sample(
        problem,
        N=n_base,
        calc_second_order=False,
        seed=seed,
    )
    samples_df = run_monte_carlo_sweep(
        param_names=problem["names"],
        samples=X,
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id=stack_id,
        base_seed=seed + 2000,
        max_rows=max_rows,
        n_jobs=n_jobs,
    )

    records: list[dict] = []
    for out_col in outputs:
        if out_col not in samples_df.columns:
            continue
        Y = samples_df[out_col].to_numpy(dtype=float)
        # Constant output produces zero variance (guard division warnings cleanly)
        if float(np.std(Y)) < 1e-12:
            for name in problem["names"]:
                records.append(
                    {
                        "output": out_col,
                        "parameter": name,
                        "S1": 0.0,
                        "S1_conf": 0.0,
                        "ST": 0.0,
                        "ST_conf": 0.0,
                    }
                )
            continue
        res = sobol_analyze.analyze(
            problem,
            Y,
            calc_second_order=False,
            conf_level=0.95,
            seed=seed,
        )
        for i, name in enumerate(problem["names"]):
            records.append(
                {
                    "output": out_col,
                    "parameter": name,
                    "S1": float(np.nan_to_num(res["S1"][i], nan=0.0)),
                    "S1_conf": float(np.nan_to_num(res["S1_conf"][i], nan=0.0)),
                    "ST": float(max(0.0, np.nan_to_num(res["ST"][i], nan=0.0))),
                    "ST_conf": float(np.nan_to_num(res["ST_conf"][i], nan=0.0)),
                }
            )

    sobol_df = (
        pd.DataFrame(records)
        .sort_values(["output", "ST"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return samples_df, sobol_df
