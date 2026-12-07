"""Phase 2 Stack A closed-loop mission runner & Section 11 sanity-check report."""

from __future__ import annotations

import argparse
from pathlib import Path
from configs.loader import load_sim_config
from core.runner import SimulationRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Stack A (Lean Reactive) mission.")
    parser.add_argument("--build", default="lean_test_mule", choices=["standard_mvp", "lean_test_mule"])
    parser.add_argument("--scenario", default="dry_loam_flat")
    parser.add_argument("--rows", type=int, default=4, help="Number of passes to simulate (None = full plot).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    cfg = load_sim_config(
        build_id=args.build,
        scenario_id=args.scenario,
        stack_id="stack_a",
        master_seed=args.seed,
        dt_plant_s=0.005,
    )
    out_png = f"outputs/phase2_stack_a_{args.build}.png"
    out_csv = Path(f"outputs/phase2_stack_a_{args.build}.csv")
    runner = SimulationRunner(
        cfg,
        max_rows=args.rows,
        max_time_s=1200.0,
        show_viewer=args.show,
        save_plot_path=out_png,
    )
    res = runner.run()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.telemetry.to_csv(out_csv, index=False)

    k = res.kpis
    print(f"=== Stack A ({args.build} | {args.scenario} | seed={args.seed}) ===")
    print(f"Success: {k.mission_success} | Duration: {k.duration_s:.1f}s | Area: {k.area_covered_acres:.3f} ac")
    print(f"CTE RMS: {k.cte_rms_m*100:.2f} cm | P95: {k.cte_p95_m*100:.2f} cm | RowErrMax: {k.row_spacing_err_max_m*100:.2f} cm")
    print(
        f"Seeding QFI: {k.seeding.quality_of_feed_index*100:.1f}% | "
        f"Miss: {k.seeding.miss_index*100:.1f}% | Mult: {k.seeding.multiples_index*100:.1f}% | "
        f"CV: {k.seeding.spacing_cv*100:.1f}%"
    )
    print(
        f"Mean Slip: {k.mean_slip*100:.1f}% | Max Static/Dyn PSI: {k.max_static_psi:.2f} / {k.max_dynamic_psi:.2f} | "
        f"Energy: {k.wh_per_acre:.1f} Wh/ac | End SoC: {k.end_soc*100:.1f}%"
    )


if __name__ == "__main__":
    main()
