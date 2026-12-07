"""Phase 4 benchmark: Stack A vs B vs C (UKF + LTV-MPC) vs RTK Reference vs Oracle."""

from __future__ import annotations

import argparse
from configs.loader import load_sim_config
from core.runner import SimulationRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Stack A, Stack B, Stack C, RTK Reference, and Oracle on shared seed."
    )
    parser.add_argument("--build", default="standard_mvp", choices=["standard_mvp", "lean_test_mule"])
    parser.add_argument("--scenario", default="dry_loam_flat")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stacks",
        nargs="+",
        default=["stack_a", "stack_b", "stack_c", "rtk_ref", "oracle"],
        choices=["stack_a", "stack_b", "stack_c", "rtk_ref", "oracle"],
    )
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-plots", action="store_true")
    args = parser.parse_args()

    print(f"=== Phase 4 Benchmark | {args.build} | {args.scenario} | rows={args.rows} | seed={args.seed} ===")
    for stack_id in args.stacks:
        cfg = load_sim_config(
            build_id=args.build,
            scenario_id=args.scenario,
            stack_id=stack_id,
            master_seed=args.seed,
            dt_plant_s=0.005,
        )
        plot_path = f"outputs/phase4_{stack_id}_{args.scenario}.png" if args.save_plots else None
        res = SimulationRunner(
            cfg,
            max_rows=args.rows,
            max_time_s=600.0,
            show_viewer=args.show,
            save_plot_path=plot_path,
        ).run()
        k = res.kpis
        print(
            f"[{stack_id.upper():<7}] ok={k.mission_success!s:<5} | t={k.duration_s:5.1f}s | "
            f"CTE_RMS={k.cte_rms_m*100:5.2f}cm | P95={k.cte_p95_m*100:5.2f}cm | "
            f"RowErr={k.row_spacing_err_max_m*100:5.2f}cm | ATE={k.ate_m:5.2f}m | "
            f"Slip={k.mean_slip*100:4.1f}% | QFI={k.seeding.quality_of_feed_index*100:5.1f}% | "
            f"Wh/ac={k.wh_per_acre:6.1f} | dl_miss={k.deadline_miss_rate*100:4.1f}%"
        )


if __name__ == "__main__":
    main()
