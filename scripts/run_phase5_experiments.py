"""Phase 5 experiment suite CLI: E1-E6 Monte Carlo / ablation / boundary & Section 8 FMEA."""

from __future__ import annotations

import argparse
from pathlib import Path
from experiments import (
    run_e1_baseline_matrix,
    run_e2_terrain_soil_boundaries,
    run_e3_lean_ablation,
    run_e4_weather_thermal_stress,
    run_e5_seeding_metering_accuracy,
    run_e6_addon_roi,
    run_fmea_catalogue,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 experiments E1-E6 and FMEA.")
    parser.add_argument(
        "--which",
        nargs="+",
        default=["E1", "E2", "E3", "E4", "E5", "E6", "FMEA"],
        choices=["E1", "E2", "E3", "E4", "E5", "E6", "FMEA"],
    )
    parser.add_argument("--jobs", type=int, default=1, help="joblib parallel worker count (-1 for all cores).")
    parser.add_argument("--rows", type=int, default=2, help="Row count per simulation.")
    parser.add_argument("--out-dir", default="outputs/phase5", help="Directory to save CSV summaries.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "E1": lambda: run_e1_baseline_matrix(seeds=[7, 42], max_rows=args.rows, n_jobs=args.jobs),
        "E2": lambda: run_e2_terrain_soil_boundaries(max_rows=args.rows, n_jobs=args.jobs),
        "E3": lambda: run_e3_lean_ablation(max_rows=args.rows, n_jobs=args.jobs),
        "E4": lambda: run_e4_weather_thermal_stress(max_rows=args.rows, n_jobs=args.jobs),
        "E5": lambda: run_e5_seeding_metering_accuracy(max_rows=args.rows, n_jobs=args.jobs),
        "E6": lambda: run_e6_addon_roi(max_rows=args.rows, n_jobs=args.jobs),
        "FMEA": lambda: run_fmea_catalogue(max_rows=args.rows, n_jobs=args.jobs),
    }

    for name in args.which:
        print(f"\n=== Running {name} (jobs={args.jobs}, rows={args.rows}) ===")
        df = runners[name]()
        csv_path = out_dir / f"{name.lower()}.csv"
        df.to_csv(csv_path, index=False)
        cols = [
            c
            for c in (
                "label",
                "fault_id",
                "mission_success",
                "cte_rms_m",
                "mean_slip",
                "qfi",
                "wh_per_acre",
                "cost_inr",
                "rpn",
                "supervisor_events",
            )
            if c in df.columns
        ]
        print(df[cols].to_string(index=False))
        print(f"Saved -> {csv_path}")


if __name__ == "__main__":
    main()
