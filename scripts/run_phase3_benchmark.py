"""Phase 3 head-to-head benchmark: Stack A vs Stack B on shared seed."""

from __future__ import annotations

import argparse
from configs.loader import load_sim_config
from core.runner import SimulationRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stack A vs Stack B on shared seed.")
    parser.add_argument("--build", default="standard_mvp", choices=["standard_mvp", "lean_test_mule"])
    parser.add_argument("--scenario", default="dry_loam_flat")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    for stack_id in ("stack_a", "stack_b"):
        cfg = load_sim_config(
            build_id=args.build,
            scenario_id=args.scenario,
            stack_id=stack_id,
            master_seed=args.seed,
            dt_plant_s=0.005,
        )
        res = SimulationRunner(
            cfg,
            max_rows=args.rows,
            max_time_s=900.0,
            show_viewer=args.show,
            save_plot_path=f"outputs/phase3_{stack_id}_{args.scenario}.png",
        ).run()
        k = res.kpis
        print(
            f"[{stack_id.upper()}] success={k.mission_success} | t={k.duration_s:.1f}s | "
            f"CTE_RMS={k.cte_rms_m*100:.2f}cm | P95={k.cte_p95_m*100:.2f}cm | "
            f"RowErr={k.row_spacing_err_max_m*100:.2f}cm | ATE={k.ate_m:.2f}m | "
            f"QFI={k.seeding.quality_of_feed_index*100:.1f}% | Wh/ac={k.wh_per_acre:.1f}"
        )


if __name__ == "__main__":
    main()
