"""Morris elementary-effects & Sobol variance-based global sensitivity analysis (Phase 6).

Uses SALib when installed, with an automatic pure-NumPy fallback for slim standalone builds.
"""

from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd

try:
    from SALib.analyze import morris as morris_analyze
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import morris as morris_sample
    from SALib.sample import sobol as sobol_sample
    _HAS_SALIB = True
except ImportError:
    _HAS_SALIB = False


def _scale_samples(unit_samples: np.ndarray, bounds: list[list[float]]) -> np.ndarray:
    b = np.asarray(bounds, dtype=np.float64)
    return b[:, 0] + unit_samples * (b[:, 1] - b[:, 0])


def _morris_sample_numpy(
    problem: dict, N: int, num_levels: int, seed: int
) -> np.ndarray:
    """Pure-NumPy Morris OAT trajectory sampler producing N*(D+1) samples."""
    rng = np.random.default_rng(seed)
    d = int(problem["num_vars"])
    p = max(2, int(num_levels))
    delta = p / (2.0 * (p - 1)) if p % 2 == 0 else (p + 1) / (2.0 * p)
    grid_vals = np.linspace(0.0, 1.0 - delta, max(1, p // 2))
    rows: list[np.ndarray] = []
    for _ in range(int(N)):
        base = rng.choice(grid_vals, size=d).astype(np.float64)
        perm = rng.permutation(d)
        traj = np.zeros((d + 1, d), dtype=np.float64)
        traj[0] = base
        cur = base.copy()
        for step_idx, col in enumerate(perm):
            cur[col] = min(1.0, cur[col] + delta) if cur[col] + delta <= 1.0 + 1e-9 else max(0.0, cur[col] - delta)
            traj[step_idx + 1] = cur
        rows.append(traj)
    unit = np.vstack(rows)
    return _scale_samples(unit, problem["bounds"])


def _morris_analyze_numpy(
    problem: dict, X: np.ndarray, Y: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    """Pure-NumPy Morris Elementary Effects analyzer."""
    rng = np.random.default_rng(seed)
    d = int(problem["num_vars"])
    b = np.asarray(problem["bounds"], dtype=np.float64)
    span = np.maximum(1e-12, b[:, 1] - b[:, 0])
    unit_x = (X - b[:, 0]) / span
    n_traj = len(X) // (d + 1)

    ees = np.zeros((n_traj, d), dtype=np.float64)
    for r in range(n_traj):
        off = r * (d + 1)
        for j in range(d):
            dx = unit_x[off + j + 1] - unit_x[off + j]
            col = int(np.argmax(np.abs(dx)))
            step = dx[col] if abs(dx[col]) > 1e-12 else 1.0
            ees[r, col] = (Y[off + j + 1] - Y[off + j]) / step

    mu = np.mean(ees, axis=0)
    abs_ee = np.abs(ees)
    mu_star = np.mean(abs_ee, axis=0)
    sigma = np.std(ees, axis=0, ddof=1) if n_traj > 1 else np.zeros(d)
    if n_traj > 1:
        boot = np.array(
            [np.mean(abs_ee[rng.integers(0, n_traj, size=n_traj)], axis=0) for _ in range(100)]
        )
        mu_star_conf = 1.96 * np.std(boot, axis=0, ddof=1)
    else:
        mu_star_conf = np.zeros(d)
    return {"mu": mu, "mu_star": mu_star, "mu_star_conf": mu_star_conf, "sigma": sigma}


def _sobol_sample_numpy(problem: dict, N: int, seed: int) -> np.ndarray:
    """Pure-NumPy Saltelli Sobol sampler producing N*(D+2) interleaved rows."""
    rng = np.random.default_rng(seed)
    d = int(problem["num_vars"])
    # Stratified Latin-Hypercube style base matrices A, B for low variance
    a_unit = np.empty((N, d), dtype=np.float64)
    b_unit = np.empty((N, d), dtype=np.float64)
    for col in range(d):
        a_unit[:, col] = (rng.permutation(N) + rng.random(N)) / max(1, N)
        b_unit[:, col] = (rng.permutation(N) + rng.random(N)) / max(1, N)
    rows: list[np.ndarray] = []
    for r in range(N):
        rows.append(a_unit[r])
        for col in range(d):
            ab = a_unit[r].copy()
            ab[col] = b_unit[r, col]
            rows.append(ab)
        rows.append(b_unit[r])
    return _scale_samples(np.vstack(rows), problem["bounds"])


def _sobol_analyze_numpy(problem: dict, Y: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Pure-NumPy Jansen/Saltelli S1 and ST Sobol index estimator."""
    rng = np.random.default_rng(seed)
    d = int(problem["num_vars"])
    stride = d + 2
    n = len(Y) // stride
    y_mat = Y[: n * stride].reshape(n, stride)
    f_a = y_mat[:, 0]
    f_b = y_mat[:, d + 1]
    var_y = float(np.var(np.concatenate([f_a, f_b]), ddof=1)) if n > 1 else 0.0
    if var_y < 1e-12:
        z = np.zeros(d)
        return {"S1": z, "S1_conf": z.copy(), "ST": z.copy(), "ST_conf": z.copy()}

    s1 = np.zeros(d)
    st = np.zeros(d)
    s1_conf = np.zeros(d)
    st_conf = np.zeros(d)
    for i in range(d):
        f_ab = y_mat[:, i + 1]
        s1[i] = float(np.mean(f_b * (f_ab - f_a)) / var_y)
        st[i] = float(0.5 * np.mean((f_a - f_ab) ** 2) / var_y)
        if n > 2:
            b_s1, b_st = [], []
            for _ in range(100):
                idx = rng.integers(0, n, size=n)
                v = float(np.var(np.concatenate([f_a[idx], f_b[idx]]), ddof=1))
                if v > 1e-12:
                    b_s1.append(float(np.mean(f_b[idx] * (f_ab[idx] - f_a[idx])) / v))
                    b_st.append(float(0.5 * np.mean((f_a[idx] - f_ab[idx]) ** 2) / v))
            if len(b_s1) > 1:
                s1_conf[i] = 1.96 * float(np.std(b_s1, ddof=1))
                st_conf[i] = 1.96 * float(np.std(b_st, ddof=1))
    return {"S1": s1, "S1_conf": s1_conf, "ST": st, "ST_conf": st_conf}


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
    if _HAS_SALIB:
        X = morris_sample.sample(
            problem,
            N=num_trajectories,
            num_levels=num_levels,
            seed=seed,
        )
    else:
        X = _morris_sample_numpy(problem, N=num_trajectories, num_levels=num_levels, seed=seed)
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
        if _HAS_SALIB:
            res = morris_analyze.analyze(
                problem,
                X,
                Y,
                num_levels=num_levels,
                conf_level=0.95,
                seed=seed,
            )
        else:
            res = _morris_analyze_numpy(problem, X, Y, seed=seed)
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
    if _HAS_SALIB:
        X = sobol_sample.sample(
            problem,
            N=n_base,
            calc_second_order=False,
            seed=seed,
        )
    else:
        X = _sobol_sample_numpy(problem, N=n_base, seed=seed)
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
        if _HAS_SALIB:
            res = sobol_analyze.analyze(
                problem,
                Y,
                calc_second_order=False,
                conf_level=0.95,
                seed=seed,
            )
        else:
            res = _sobol_analyze_numpy(problem, Y, seed=seed)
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
