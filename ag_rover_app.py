"""Desktop Windows GUI & worker entry point for the Agricultural Rover Digital Twin."""

from __future__ import annotations

import argparse
import multiprocessing
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Any

# Ensure bundled root is importable when invoked as a standalone script
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configs.loader import _load_yaml, load_sim_config  # noqa: E402
from core.paths import get_outputs_dir, is_frozen  # noqa: E402
from core.runner import SimulationRunner  # noqa: E402
from faults import FAULT_CATALOGUE, FaultInjector, FaultSpec  # noqa: E402


class _SafeStream:
    """Wrap stdout/stderr so invalid handles or broken pipes never crash windowed workers."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def _fallback(self) -> None:
        self._stream = open(os.devnull, "w", encoding="utf-8")

    def write(self, data: str) -> int:
        try:
            return self._stream.write(data)
        except (OSError, ValueError):
            self._fallback()
            return len(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except (OSError, ValueError):
            self._fallback()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _ensure_std_streams() -> None:
    """Protect PyInstaller --windowed builds where stdout/stderr can be None or invalid handles."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # type: ignore[assignment]
    if not isinstance(sys.stdout, _SafeStream):
        sys.stdout = _SafeStream(sys.stdout)  # type: ignore[assignment]
    if not isinstance(sys.stderr, _SafeStream):
        sys.stderr = _SafeStream(sys.stderr)  # type: ignore[assignment]


def run_worker_sim(args: argparse.Namespace) -> int:
    """Run one simulation (headless or live Matplotlib window) on the worker main thread."""
    out_dir = get_outputs_dir("runs")
    lean_opts = [x for x in args.lean_options if x]
    addons = [x for x in args.addons if x]

    fault_inj = None
    if args.fault_id and args.fault_id != "None":
        fault_inj = FaultInjector(
            [
                FaultSpec(
                    fault_id=args.fault_id,
                    start_s=float(args.fault_start_s),
                    duration_s=None if args.fault_dur_s <= 0 else float(args.fault_dur_s),
                )
            ]
        )

    save_plot = (
        str(out_dir / f"{args.stack}_{args.build}_{args.scenario}_seed{args.seed}.png")
        if args.save_plot
        else None
    )

    print(
        f"Starting {args.stack.upper()} | build={args.build} | scenario={args.scenario} | "
        f"rows={args.rows} | seed={args.seed} | fault={args.fault_id}",
        flush=True,
    )
    cfg = load_sim_config(
        build_id=args.build,
        scenario_id=args.scenario,
        stack_id=args.stack,
        master_seed=int(args.seed),
        lean_options=lean_opts,
        addons=addons,
        dt_plant_s=0.005,
    )
    res = SimulationRunner(
        cfg,
        max_rows=int(args.rows),
        max_time_s=600.0,
        show_viewer=bool(args.show),
        save_plot_path=save_plot,
    ).run(fault_injector=fault_inj)

    k = res.kpis
    csv_path = out_dir / f"{args.stack}_{args.build}_{args.scenario}_seed{args.seed}.csv"
    res.telemetry.to_csv(csv_path, index=False)

    print(
        f"DONE | success={k.mission_success} | duration={k.duration_s:.1f}s | "
        f"CTE_RMS={k.cte_rms_m * 100:.2f}cm | CTE_P95={k.cte_p95_m * 100:.2f}cm | "
        f"RowErr={k.row_spacing_err_max_m * 100:.2f}cm | ATE={k.ate_m:.2f}m | "
        f"Slip={k.mean_slip * 100:.1f}% | QFI={k.seeding.quality_of_feed_index * 100:.1f}% | "
        f"EndSoC={k.end_soc * 100:.1f}% | Wh/ac={k.wh_per_acre:.1f}",
        flush=True,
    )
    if res.supervisor_events:
        flags = ", ".join(f"{e.t_s:.1f}s:{e.event_type}" for e in res.supervisor_events[:6])
        print(f"Supervisor events: {flags}", flush=True)
    if cfg.scenario.get("mode") == "monitoring":
        sev_cnt = sum(1 for a in res.crop_alerts if a.severity == "SEVERE")
        mild_cnt = sum(1 for a in res.crop_alerts if a.severity == "MILD")
        print(
            f"CropHealth | unhealthy_spots={len(res.crop_alerts)} (severe={sev_cnt}, mild={mild_cnt})",
            flush=True,
        )
        for alert in res.crop_alerts[:8]:
            ndvi_s = f"{alert.ndvi:.2f}" if alert.ndvi is not None else "N/A"
            print(
                f"  - Row {alert.row_idx + 1} @ ({alert.x_m:.1f}m, {alert.y_m:.1f}m): "
                f"{alert.severity} | {alert.cause} | NDVI={ndvi_s}",
                flush=True,
            )
    print(f"Telemetry CSV -> {csv_path}", flush=True)
    if save_plot:
        print(f"Snapshot PNG -> {save_plot}", flush=True)
    return 0


def run_worker_report(args: argparse.Namespace) -> int:
    """Run multi-stack E1/E3/E6/FMEA/SALib Morris suite and emit HTML report."""
    from analysis import generate_html_report, run_morris_sensitivity
    from experiments import (
        run_e1_baseline_matrix,
        run_e3_lean_ablation,
        run_e6_addon_roi,
        run_fmea_catalogue,
    )

    out_dir = get_outputs_dir("report")
    jobs = 1 if is_frozen() else -1  # Single-process inside frozen EXE avoids worker window issues

    print(f"Generating engineering verification report in {out_dir} ...", flush=True)
    print("[1/5] Running E1 baseline comparison (Stack A, B, C)...", flush=True)
    e1_df = run_e1_baseline_matrix(
        stacks=["stack_a", "stack_b", "stack_c"],
        scenarios=["dry_loam_flat", "sandy_slope_10deg"],
        seeds=[42],
        max_rows=int(args.rows),
        n_jobs=jobs,
    )
    print("[2/5] Running E3 lean hardware ablation...", flush=True)
    e3_df = run_e3_lean_ablation(max_rows=1, n_jobs=jobs)
    print("[3/5] Running E6 optional add-on ROI...", flush=True)
    e6_df = run_e6_addon_roi(max_rows=1, n_jobs=jobs)
    print("[4/5] Running Section 8 FMEA fault catalogue...", flush=True)
    fmea_df = run_fmea_catalogue(max_rows=1, n_jobs=jobs)
    print("[5/5] Running SALib Morris sensitivity analysis...", flush=True)
    _, morris_df = run_morris_sensitivity(num_trajectories=3, max_rows=1, n_jobs=jobs)

    report_path = generate_html_report(
        out_html_path=out_dir / "digital_twin_report.html",
        e1_df=e1_df,
        e3_df=e3_df,
        e6_df=e6_df,
        fmea_df=fmea_df,
        morris_df=morris_df,
    )
    print(f"REPORT_READY:{report_path}", flush=True)
    return 0


class AgRoverLauncherApp:
    """Tkinter desktop GUI for launching simulations, fault tests, and HTML reports."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Agricultural Rover Digital Twin — AgRoverSim")
        self.root.geometry("860x660")
        self.root.minsize(780, 580)

        builds_doc = _load_yaml("builds.yaml")
        scenarios_doc = _load_yaml("scenarios.yaml")

        self.build_ids = list(builds_doc["builds"].keys())
        self.scenario_ids = list(scenarios_doc["scenarios"].keys())
        self.stack_ids = ["stack_c", "stack_b", "stack_a", "rtk_ref", "oracle"]
        self.fault_ids = ["None"] + list(FAULT_CATALOGUE.keys())
        self.addon_keys = list(builds_doc.get("addons", {}).keys())
        self.lean_keys = list(builds_doc.get("lean_options", {}).keys())

        self._log_queue: queue.Queue[str] = queue.Queue()
        self._active_proc: subprocess.Popen[str] | None = None
        self._latest_report: Path | None = None

        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_logs)

    def _on_close(self) -> None:
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        self.root.destroy()

    def _build_widgets(self) -> None:
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        header = ttk.Label(
            main,
            text="Agricultural Rover Digital Twin",
            font=("Segoe UI", 15, "bold"),
        )
        header.pack(anchor=tk.W)
        sub = ttk.Label(
            main,
            text=f"Outputs saved to: {get_outputs_dir()}",
            foreground="#4a5568",
        )
        sub.pack(anchor=tk.W, pady=(0, 10))

        # Configuration Grid
        cfg_frame = ttk.LabelFrame(main, text="Simulation Configuration", padding=10)
        cfg_frame.pack(fill=tk.X, pady=(0, 10))

        self.var_stack = tk.StringVar(value="stack_c")
        self.var_scenario = tk.StringVar(value="sandy_slope_10deg" if "sandy_slope_10deg" in self.scenario_ids else self.scenario_ids[0])
        self.var_build = tk.StringVar(value=self.build_ids[0])
        self.var_rows = tk.IntVar(value=3)
        self.var_seed = tk.IntVar(value=7)
        self.var_save_plot = tk.BooleanVar(value=True)
        self.var_fault = tk.StringVar(value="None")
        self.var_fault_start = tk.DoubleVar(value=20.0)
        self.var_fault_dur = tk.DoubleVar(value=15.0)

        row_items = [
            ("Autonomy Stack:", ttk.Combobox(cfg_frame, textvariable=self.var_stack, values=self.stack_ids, state="readonly", width=24)),
            ("Scenario:", ttk.Combobox(cfg_frame, textvariable=self.var_scenario, values=self.scenario_ids, state="readonly", width=28)),
            ("Hardware Build:", ttk.Combobox(cfg_frame, textvariable=self.var_build, values=self.build_ids, state="readonly", width=24)),
        ]
        for col, (lbl, widget) in enumerate(row_items):
            ttk.Label(cfg_frame, text=lbl).grid(row=0, column=col * 2, sticky=tk.W, padx=(0, 6), pady=4)
            widget.grid(row=0, column=col * 2 + 1, sticky=tk.W, padx=(0, 14), pady=4)

        ttk.Label(cfg_frame, text="Rows:").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Spinbox(cfg_frame, from_=1, to=20, textvariable=self.var_rows, width=10).grid(row=1, column=1, sticky=tk.W, pady=4)

        ttk.Label(cfg_frame, text="Seed:").grid(row=1, column=2, sticky=tk.W, pady=4)
        ttk.Entry(cfg_frame, textvariable=self.var_seed, width=12).grid(row=1, column=3, sticky=tk.W, pady=4)

        ttk.Checkbutton(cfg_frame, text="Save Dashboard PNG & CSV", variable=self.var_save_plot).grid(
            row=1, column=4, columnspan=2, sticky=tk.W, pady=4
        )

        # Fault Injection row
        ttk.Label(cfg_frame, text="Inject Fault:").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Combobox(cfg_frame, textvariable=self.var_fault, values=self.fault_ids, state="readonly", width=24).grid(
            row=2, column=1, sticky=tk.W, padx=(0, 14), pady=4
        )
        ttk.Label(cfg_frame, text="Fault Start [s]:").grid(row=2, column=2, sticky=tk.W, pady=4)
        ttk.Entry(cfg_frame, textvariable=self.var_fault_start, width=12).grid(row=2, column=3, sticky=tk.W, pady=4)
        ttk.Label(cfg_frame, text="Duration [s] (0=perm):").grid(row=2, column=4, sticky=tk.W, pady=4)
        ttk.Entry(cfg_frame, textvariable=self.var_fault_dur, width=10).grid(row=2, column=5, sticky=tk.W, pady=4)

        # Optional Add-ons & Lean Flags
        opt_frame = ttk.LabelFrame(main, text="Optional Hardware Add-Ons & Lean Cuts", padding=10)
        opt_frame.pack(fill=tk.X, pady=(0, 10))
        self.addon_vars: dict[str, tk.BooleanVar] = {}
        self.lean_vars: dict[str, tk.BooleanVar] = {}

        ttk.Label(opt_frame, text="Add-Ons:", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky=tk.W, padx=(0, 8))
        for i, key in enumerate(self.addon_keys):
            v = tk.BooleanVar(value=False)
            self.addon_vars[key] = v
            ttk.Checkbutton(opt_frame, text=key, variable=v).grid(row=0, column=i + 1, sticky=tk.W, padx=4)

        ttk.Label(opt_frame, text="Lean Cuts:", font=("Segoe UI", 9, "bold")).grid(row=1, column=0, sticky=tk.W, padx=(0, 8), pady=(6, 0))
        for i, key in enumerate(self.lean_keys):
            v = tk.BooleanVar(value=False)
            self.lean_vars[key] = v
            ttk.Checkbutton(opt_frame, text=key, variable=v).grid(row=1, column=i + 1, sticky=tk.W, padx=4, pady=(6, 0))

        # Action Buttons
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.btn_live = ttk.Button(btn_frame, text="Launch Live 2D Simulation", command=lambda: self._start_sim(show=True))
        self.btn_live.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_fast = ttk.Button(btn_frame, text="Run Headless (Fast)", command=lambda: self._start_sim(show=False))
        self.btn_fast.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_report = ttk.Button(btn_frame, text="Generate Full HTML Report", command=self._start_report)
        self.btn_report.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_open_report = ttk.Button(btn_frame, text="Open HTML Report", command=self._open_report)
        self.btn_open_report.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_open_out = ttk.Button(btn_frame, text="Open Outputs Folder", command=self._open_outputs)
        self.btn_open_out.pack(side=tk.RIGHT)

        # Log Console
        log_frame = ttk.LabelFrame(main, text="Simulation Output", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.txt_log = scrolledtext.ScrolledText(log_frame, height=14, font=("Consolas", 9), state=tk.DISABLED)
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def _append_log(self, msg: str) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, msg + "\n")
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _build_worker_cmd(self, mode_flag: str, extra_args: list[str]) -> list[str]:
        if is_frozen():
            return [sys.executable, mode_flag, *extra_args]
        return [sys.executable, str(Path(__file__).resolve()), mode_flag, *extra_args]

    def _set_busy(self, busy: bool) -> None:
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_live.configure(state=state)
        self.btn_fast.configure(state=state)
        self.btn_report.configure(state=state)

    def _launch_subprocess(self, cmd: list[str]) -> None:
        if self._active_proc is not None and self._active_proc.poll() is None:
            messagebox.showinfo("Task Running", "A simulation or report task is already running.")
            return
        self._set_busy(True)

        def _runner() -> None:
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    creationflags=creation_flags,
                )
                self._active_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.rstrip()
                    if clean.startswith("REPORT_READY:"):
                        self._latest_report = Path(clean.split("REPORT_READY:", 1)[1].strip())
                    self._log_queue.put(clean)
                rc = proc.wait()
                self._log_queue.put(f"[Process exited with code {rc}]")
            except Exception as exc:  # pragma: no cover
                self._log_queue.put(f"ERROR: {exc}")
            finally:
                self._active_proc = None
                self._log_queue.put("__TASK_DONE__")

        threading.Thread(target=_runner, daemon=True).start()

    def _start_sim(self, show: bool) -> None:
        addons = [k for k, v in self.addon_vars.items() if v.get()]
        leans = [k for k, v in self.lean_vars.items() if v.get()]
        extra = [
            "--build", self.var_build.get(),
            "--scenario", self.var_scenario.get(),
            "--stack", self.var_stack.get(),
            "--rows", str(self.var_rows.get()),
            "--seed", str(self.var_seed.get()),
            "--fault-id", self.var_fault.get(),
            "--fault-start-s", str(self.var_fault_start.get()),
            "--fault-dur-s", str(self.var_fault_dur.get()),
        ]
        if show:
            extra.append("--show")
        if self.var_save_plot.get():
            extra.append("--save-plot")
        if addons:
            extra.extend(["--addons", *addons])
        if leans:
            extra.extend(["--lean-options", *leans])
        self._append_log(f">>> Launching {'live' if show else 'headless'} simulation...")
        self._launch_subprocess(self._build_worker_cmd("--worker-sim", extra))

    def _start_report(self) -> None:
        self._append_log(">>> Generating Phase 6 HTML report (E1/E3/E6/FMEA/Morris)...")
        self._launch_subprocess(
            self._build_worker_cmd("--worker-report", ["--rows", str(max(1, min(3, self.var_rows.get())))])
        )

    def _open_path(self, path: Path) -> None:
        if hasattr(os, "startfile"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:  # pragma: no cover
            messagebox.showinfo("Path", str(path))

    def _open_outputs(self) -> None:
        self._open_path(get_outputs_dir())

    def _open_report(self) -> None:
        candidate = self._latest_report or (get_outputs_dir("report") / "digital_twin_report.html")
        if candidate.exists():
            self._open_path(candidate)
        else:
            messagebox.showinfo(
                "Report Not Found",
                "Click 'Generate Full HTML Report' first to build digital_twin_report.html.",
            )

    def _poll_logs(self) -> None:
        while not self._log_queue.empty():
            msg = self._log_queue.get_nowait()
            if msg == "__TASK_DONE__":
                self._set_busy(False)
            else:
                self._append_log(msg)
        self.root.after(100, self._poll_logs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AgRoverSim Windows Desktop & CLI Entry Point")
    parser.add_argument("--worker-sim", action="store_true", help="Internal simulation worker mode")
    parser.add_argument("--worker-report", action="store_true", help="Internal HTML report worker mode")
    parser.add_argument("--build", default="standard_mvp")
    parser.add_argument("--scenario", default="sandy_slope_10deg")
    parser.add_argument("--stack", default="stack_c")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-plot", action="store_true")
    parser.add_argument("--fault-id", default="None")
    parser.add_argument("--fault-start-s", type=float, default=20.0)
    parser.add_argument("--fault-dur-s", type=float, default=15.0)
    parser.add_argument("--addons", nargs="*", default=[])
    parser.add_argument("--lean-options", nargs="*", default=[])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    _ensure_std_streams()
    try:
        args = parse_args(argv)
        if args.worker_sim:
            return run_worker_sim(args)
        if args.worker_report:
            return run_worker_report(args)

        root = tk.Tk()
        AgRoverLauncherApp(root)
        root.mainloop()
        return 0
    except Exception:
        import traceback

        tb = traceback.format_exc()
        try:
            sys.stderr.write(tb + "\n")
        except Exception:
            pass
        try:
            err_path = get_outputs_dir() / "ag_rover_error.log"
            err_path.write_text(tb, encoding="utf-8")
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
