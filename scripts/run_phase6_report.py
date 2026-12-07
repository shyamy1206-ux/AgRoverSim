"""Phase 6 CLI runner: SALib Morris/Sobol sensitivity + complete standalone HTML report."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from analysis import generate_html_report, run_morris_sensitivity, run_sobol_sensitivity
from experiments import (
    run_e1_baseline_matrix,
    run_e3_lean_ablation,
    run_e6_addon_roi,
    run_fmea_catalogue,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 6 SALib sensitivity & HTML verification report.")
    parser.add_argument("--rows", type=int, default=2, help="Rows per benchmark simulation.")
    parser.add_argument("--jobs", type=int, default=-1, help="joblib worker count (-1 = all cores).")
    parser.add_argument("--morris-n", type=int, default=4, help="Morris trajectories N.")
    parser.add_argument("--sobol-n", type=int, default=0, help="Optional Sobol base sample count N (0 skips Sobol).")
    parser.add_argument("--reuse-phase5", action="store_true", help="Load outputs/phase5 CSVs for E3/E6/FMEA if present.")
    parser.add_argument("--out-dir", default="outputs/phase6", help="Directory for report.html, CSVs, and chart PNGs.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p5_dir = Path("outputs/phase5")

    print("=== Running E1 Baseline Stack Matrix ===")
    e1_df = run_e1_baseline_matrix(
        stacks=["stack_a", "stack_b", "stack_c", "rtk_ref", "oracle"],
        scenarios=["dry_loam_flat", "sandy_slope_10deg"],
        seeds=[42],
        max_rows=args.rows,
        n_jobs=args.jobs,
    )
    e1_df.to_csv(out_dir / "e1.csv", index=False)

    if args.reuse_phase5 and (p5_dir / "e3.csv").exists():
        e3_df = pd.read_csv(p5_dir / "e3.csv")
    else:
        print("=== Running E3 Lean Ablation ===")
        e3_df = run_e3_lean_ablation(max_rows=1, n_jobs=args.jobs)
    e3_df.to_csv(out_dir / "e3.csv", index=False)

    if args.reuse_phase5 and (p5_dir / "e6.csv").exists():
        e6_df = pd.read_csv(p5_dir / "e6.csv")
    else:
        print("=== Running E6 Add-On ROI ===")
        e6_df = run_e6_addon_roi(max_rows=1, n_jobs=args.jobs)
    e6_df.to_csv(out_dir / "e6.csv", index=False)

    if args.reuse_phase5 and (p5_dir / "fmea.csv").exists():
        fmea_df = pd.read_csv(p5_dir / "fmea.csv")
    else:
        print("=== Running Section 8 FMEA ===")
        fmea_df = run_fmea_catalogue(max_rows=1, n_jobs=args.jobs)
    fmea_df.to_csv(out_dir / "fmea.csv", index=False)

    print(f"=== Running SALib Morris Screening (N={args.morris_n}) ===")
    m_samples, morris_df = run_morris_sensitivity(
        num_trajectories=args.morris_n,
        max_rows=1,
        n_jobs=args.jobs,
    )
    m_samples.to_csv(out_dir / "morris_samples.csv", index=False)
    morris_df.to_csv(out_dir / "morris_indices.csv", index=False)
    print(morris_df.head(12).to_string(index=False))

    sobol_df = None
    if args.sobol_n > 0:
        print(f"=== Running SALib Sobol Indices (N={args.sobol_n}) ===")
        s_samples, sobol_df = run_sobol_sensitivity(
            n_base=args.sobol_n,
            max_rows=1,
            n_jobs=args.jobs,
        )
        s_samples.to_csv(out_dir / "sobol_samples.csv", index=False)
        sobol_df.to_csv(out_dir / "sobol_indices.csv", index=False)
        print(sobol_df.head(12).to_string(index=False))

    report_path = generate_html_report(
        out_html_path=out_dir / "digital_twin_report.html",
        e1_df=e1_df,
        e3_df=e3_df,
        e6_df=e6_df,
        fmea_df=fmea_df,
        morris_df=morris_df,
        sobol_df=sobol_df,
    )
    print(f"\nReport generated -> {report_path.resolve()}")


if __name__ == "__main__":
    main()
