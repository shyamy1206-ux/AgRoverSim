"""Phase 6 tests: SALib Morris/Sobol sensitivity analysis and HTML report generation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from analysis import (
    build_salib_problem,
    generate_html_report,
    run_morris_sensitivity,
    run_sobol_sensitivity,
)


def test_salib_problem_and_morris_sobol_sensitivity() -> None:
    """SALib Morris screening and Sobol indices compute physically sensible rankings."""
    bounds = {
        "slope_y_deg": (0.0, 10.0),
        "soil.moisture_nom": (0.10, 0.28),
    }
    prob = build_salib_problem(bounds)
    assert prob["num_vars"] == 2
    assert prob["names"] == ["slope_y_deg", "soil.moisture_nom"]

    m_samples, morris_df = run_morris_sensitivity(
        param_bounds=bounds,
        outputs=("cte_rms_m", "mean_slip"),
        num_trajectories=2,
        num_levels=4,
        stack_id="stack_c",
        max_rows=1,
        n_jobs=-1,
    )
    assert len(m_samples) == 6  # N * (D + 1) = 2 * 3
    assert set(morris_df["output"]) == {"cte_rms_m", "mean_slip"}
    assert (morris_df["mu_star"] >= 0.0).all()

    # Soil moisture has measurable effect on mean wheel slip
    slip_morris = morris_df.loc[
        (morris_df["output"] == "mean_slip") & (morris_df["parameter"] == "soil.moisture_nom"),
        "mu_star",
    ].iloc[0]
    assert float(slip_morris) > 0.005

    s_samples, sobol_df = run_sobol_sensitivity(
        param_bounds=bounds,
        outputs=("mean_slip",),
        n_base=2,
        stack_id="stack_c",
        max_rows=1,
        n_jobs=-1,
    )
    assert len(s_samples) == 8  # N * (D + 2) = 2 * 4
    assert set(sobol_df["parameter"]) == {"slope_y_deg", "soil.moisture_nom"}
    assert (sobol_df["ST"] >= 0.0).all()


def test_generate_html_report_creates_standalone_artifact(tmp_path: Path) -> None:
    """HTML report generator outputs standalone HTML + chart PNG assets with all sections."""
    e1_df = pd.DataFrame(
        [
            {"label": "E1:stack_a", "stack_id": "stack_a", "scenario_id": "dry_loam_flat", "seed": 42, "mission_success": True, "cte_rms_m": 0.22, "cte_p95_m": 0.53, "row_spacing_err_max_m": 0.13, "ate_m": 0.45, "mean_slip": 0.11, "qfi": 0.97, "wh_per_acre": 395.0},
            {"label": "E1:stack_c", "stack_id": "stack_c", "scenario_id": "dry_loam_flat", "seed": 42, "mission_success": True, "cte_rms_m": 0.022, "cte_p95_m": 0.037, "row_spacing_err_max_m": 0.017, "ate_m": 0.33, "mean_slip": 0.11, "qfi": 0.974, "wh_per_acre": 366.0},
        ]
    )
    e3_df = pd.DataFrame(
        [
            {"label": "E3:standard_mvp", "cost_inr": 34000.0, "mass_kg": 16.0, "mission_success": True, "cte_rms_m": 0.022, "mean_slip": 0.11, "qfi": 0.974, "wh_per_acre": 366.0, "supervisor_events": ""},
            {"label": "E3:lean:opt_b_2wd_casters", "cost_inr": 19500.0, "mass_kg": 9.0, "mission_success": False, "cte_rms_m": 0.376, "mean_slip": 0.62, "qfi": 0.13, "wh_per_acre": 28745.0, "supervisor_events": "OFF_PATH_DEVIATION"},
        ]
    )
    e6_df = pd.DataFrame(
        [
            {"label": "E6:addon:stallguard_wire", "addons": "stallguard_wire", "cost_inr": 22560.0, "mass_kg": 10.505, "mission_success": True, "cte_rms_m": 0.006, "qfi": 0.97, "wh_per_acre": 213.0},
        ]
    )
    fmea_df = pd.DataFrame(
        [
            {"fault_id": "imu_bias_jump", "mission_success": True, "severity": 5, "occurrence": 5, "detection": 7, "rpn": 175, "delta_cte_m": 0.04, "delta_qfi": 0.0, "supervisor_events": ""},
        ]
    )
    morris_df = pd.DataFrame(
        [
            {"output": "cte_rms_m", "parameter": "slope_y_deg", "mu": 0.03, "mu_star": 0.03, "mu_star_conf": 0.01, "sigma": 0.01},
        ]
    )
    sobol_df = pd.DataFrame(
        [
            {"output": "cte_rms_m", "parameter": "slope_y_deg", "S1": 0.75, "S1_conf": 0.10, "ST": 0.82, "ST_conf": 0.12},
        ]
    )

    out_html = tmp_path / "report.html"
    res_path = generate_html_report(
        out_html_path=out_html,
        e1_df=e1_df,
        e3_df=e3_df,
        e6_df=e6_df,
        fmea_df=fmea_df,
        morris_df=morris_df,
        sobol_df=sobol_df,
    )
    assert res_path.exists()
    content = res_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in content
    assert "E1 — Baseline Autonomy Stack Matrix" in content
    assert "Section 8 — Automated FMEA Table" in content
    assert "SALib Morris Elementary Effects" in content
    assert "SALib Sobol First & Total-Order Indices" in content
    assert (tmp_path / "assets" / "e1_stacks.png").exists()
    assert (tmp_path / "assets" / "fmea_rpn.png").exists()


def test_numpy_filter_and_sensitivity_fallback(monkeypatch) -> None:
    """Pure-NumPy Gaussian filter and Morris/Sobol fallback work without SciPy/SALib."""
    import numpy as np
    from scipy.ndimage import gaussian_filter
    import analysis.sensitivity as sens
    from environment._filters import gaussian_filter_2d

    rng = np.random.default_rng(11)
    arr = rng.normal(size=(30, 20))
    diff = float(np.max(np.abs(gaussian_filter(arr, sigma=2.0) - gaussian_filter_2d(arr, sigma=2.0))))
    assert diff < 1e-12

    monkeypatch.setattr(sens, "_HAS_SALIB", False)
    bounds = {"slope_y_deg": (0.0, 8.0), "soil.moisture_nom": (0.12, 0.26)}
    m_df, morris_df = sens.run_morris_sensitivity(
        param_bounds=bounds,
        outputs=("mean_slip",),
        num_trajectories=2,
        num_levels=4,
        stack_id="stack_c",
        max_rows=1,
        n_jobs=1,
    )
    assert len(m_df) == 6
    assert (morris_df["mu_star"] >= 0.0).all()

    s_df, sobol_df = sens.run_sobol_sensitivity(
        param_bounds=bounds,
        outputs=("mean_slip",),
        n_base=2,
        stack_id="stack_c",
        max_rows=1,
        n_jobs=1,
    )
    assert len(s_df) == 8
    assert (sobol_df["ST"] >= 0.0).all()
