"""Phase 1 straight-line drive demonstration with plant, environment, sensors, and live viewer."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from configs.loader import load_sim_config
from core.rng import SeedManager
from core.types import ActuatorCommand
from environment.world import Environment
from plant.vehicle import RoverPlant
from sensors.sensor_suite import SensorSuite
from viz.live_viewer import LiveRoverViewer


def run_straight_line(
    build_id: str = "standard_mvp",
    scenario_id: str = "phase1_straight_line",
    duration_s: float = 65.0,
    pwm: float = 0.55,
    seed: int = 42,
    show: bool = False,
    save_plot: str = "outputs/phase1_straight_line.png",
    save_csv: str = "outputs/phase1_straight_line.csv",
) -> pd.DataFrame:
    """Execute an open-loop straight-line drive across the configured plot."""
    cfg = load_sim_config(
        build_id=build_id,
        scenario_id=scenario_id,
        stack_id="open_loop",
        master_seed=seed,
        dt_plant_s=0.001,
    )
    seed_mgr = SeedManager(cfg.master_seed)
    env = Environment(cfg, seed_mgr)
    start_x = env.plot.row_start_x_m
    start_y = env.plot.row_y_m(0)
    plant = RoverPlant(cfg, initial_x=start_x, initial_y=start_y, initial_yaw=0.0)
    sensors = SensorSuite(cfg, seed_mgr)

    planned = np.array(
        [[start_x, start_y], [env.plot.row_end_x_m, start_y]], dtype=float
    )
    viewer = LiveRoverViewer(env, planned_path_xy=planned, show=show, save_path=save_plot)

    n_steps = int(round(duration_s / cfg.dt_plant_s))
    cmd = ActuatorCommand(
        pwm_left=pwm,
        pwm_right=pwm,
        stepper_rate_hz=120.0,
        tine_deployed=True,
        tine_depth_m=0.03,
    )

    records: list[dict[str, float | str | int | bool]] = []
    for step_idx in range(n_steps):
        p_state, pwr_state = plant.step(cfg.dt_plant_s, cmd, env)
        s_frame = sensors.step(p_state, pwr_state, env, target_row_idx=0)

        # Log at 20 Hz and redraw viewer at 5 Hz for responsive speed
        if step_idx % 50 == 0:
            mean_slip = float(np.mean([abs(w.slip_ratio) for w in p_state.wheels if w.is_driven]))
            records.append(
                {
                    "config_hash": cfg.config_hash,
                    "seed": cfg.master_seed,
                    "t_s": p_state.t_s,
                    "x_m": p_state.x_m,
                    "y_m": p_state.y_m,
                    "yaw_deg": float(np.degrees(p_state.yaw_rad)),
                    "vx_m_s": p_state.vx_body_m_s,
                    "mean_slip": mean_slip,
                    "tine_draft_n": p_state.tine_draft_n,
                    "p_static_psi": p_state.static_max_pressure_psi,
                    "p_dynamic_psi": p_state.dynamic_max_pressure_psi,
                    "p_load_w": pwr_state.p_load_w,
                    "v_batt_v": pwr_state.v_batt_v,
                    "soc": pwr_state.soc,
                    "gnss_valid": s_frame.gnss_valid,
                    "gnss_x_m": s_frame.gnss_x_m,
                    "gnss_y_m": s_frame.gnss_y_m,
                }
            )
        if step_idx % 200 == 0:
            viewer.update(p_state, est=None, power=pwr_state, supervisor=None, draw=True)

        if p_state.x_m >= env.plot.row_end_x_m or pwr_state.bms_cutoff or p_state.is_tipped:
            viewer.update(p_state, est=None, power=pwr_state, supervisor=None, draw=True)
            break

    viewer.finalize()
    df = pd.DataFrame(records)
    out_csv = Path(save_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 straight-line rover verification.")
    parser.add_argument("--build", default="standard_mvp", choices=["standard_mvp", "lean_test_mule"])
    parser.add_argument("--scenario", default="phase1_straight_line")
    parser.add_argument("--duration", type=float, default=65.0)
    parser.add_argument("--pwm", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true", help="Display interactive Matplotlib window.")
    args = parser.parse_args()

    df = run_straight_line(
        build_id=args.build,
        scenario_id=args.scenario,
        duration_s=args.duration,
        pwm=args.pwm,
        seed=args.seed,
        show=args.show,
    )
    last = df.iloc[-1]
    print(
        f"Phase 1 run finished at t={last['t_s']:.1f}s | x={last['x_m']:.2f}m, "
        f"y={last['y_m']:.2f}m | avg_power={df['p_load_w'].mean():.1f}W | "
        f"max_p_stat={df['p_static_psi'].max():.2f} PSI | max_p_dyn={df['p_dynamic_psi'].max():.2f} PSI"
    )


if __name__ == "__main__":
    main()
