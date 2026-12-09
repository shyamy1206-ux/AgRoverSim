"""Live top-down field & telemetry viewer for the agricultural rover digital twin."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon
import numpy as np
from core.types import (
    CropHealthAlert,
    EstimatedState,
    OperatingMode,
    PlantState,
    PowerState,
    SeedDropEvent,
    SeedOutcome,
    SupervisorReport,
)
from environment.world import Environment


class LiveRoverViewer:
    """Renders top-down field, rover footprint, moisture field, seed drops, and gauges."""

    def __init__(
        self,
        env: Environment,
        planned_path_xy: np.ndarray | None = None,
        show: bool = True,
        save_path: str | Path | None = None,
    ) -> None:
        self.env = env
        self.show = show
        self.save_path = Path(save_path) if save_path is not None else None
        if not show:
            plt.switch_backend("Agg")
        elif matplotlib.get_backend().lower() == "agg":
            plt.switch_backend("TkAgg")

        self.fig = plt.figure(figsize=(14, 7.5), constrained_layout=True)
        gs = self.fig.add_gridspec(3, 3, width_ratios=[2.3, 1.0, 1.0])

        self.ax_map = self.fig.add_subplot(gs[:, 0])
        self.ax_slip = self.fig.add_subplot(gs[0, 1])
        self.ax_press = self.fig.add_subplot(gs[1, 1])
        self.ax_power = self.fig.add_subplot(gs[2, 1])
        self.ax_power_v = self.ax_power.twinx()
        self.ax_status = self.fig.add_subplot(gs[:, 2])

        # Field moisture background
        m_grid = env.soil.moisture_grid.T
        self.ax_map.imshow(
            m_grid,
            origin="lower",
            extent=[0.0, env.plot.length_m, 0.0, env.plot.width_m],
            cmap="YlGnBu",
            alpha=0.35,
            aspect="equal",
            vmin=0.05,
            vmax=0.50,
        )
        # Draw ideal crop rows inside headlands
        for r in range(env.plot.num_rows):
            ry = env.plot.row_y_m(r)
            self.ax_map.plot(
                [env.plot.row_start_x_m, env.plot.row_end_x_m],
                [ry, ry],
                linestyle=":",
                linewidth=0.7,
                color="#777777",
                alpha=0.6,
            )
        # Headland lines
        self.ax_map.axvline(env.plot.row_start_x_m, color="#996633", linestyle="--", lw=0.9, alpha=0.6)
        self.ax_map.axvline(env.plot.row_end_x_m, color="#996633", linestyle="--", lw=0.9, alpha=0.6)

        if planned_path_xy is not None and len(planned_path_xy) > 0:
            self.ax_map.plot(
                planned_path_xy[:, 0],
                planned_path_xy[:, 1],
                "--",
                color="#1f77b4",
                lw=1.3,
                label="Planned",
            )

        (self.line_true,) = self.ax_map.plot([], [], "-", color="#111111", lw=1.8, label="True")
        (self.line_est,) = self.ax_map.plot([], [], "-.", color="#d62728", lw=1.3, label="Estimated")
        self.is_monitoring = env.plot.mode == OperatingMode.MONITORING
        if self.is_monitoring:
            (self.pts_good,) = self.ax_map.plot([], [], "^", color="#f39c12", ms=6.5, label="Crop Mild Stress")
            (self.pts_double,) = self.ax_map.plot([], [], "*", color="#d62728", ms=9.0, label="Crop Unhealthy")
            (self.pts_miss,) = self.ax_map.plot([], [], "x", color="#d62728", ms=0.0)
            title_suffix = "Crop Health & Stress Alerts"
        else:
            (self.pts_good,) = self.ax_map.plot([], [], "o", color="#2ca02c", ms=3.5, label="Seed Good")
            (self.pts_double,) = self.ax_map.plot([], [], "s", color="#ff7f0e", ms=4.0, label="Double")
            (self.pts_miss,) = self.ax_map.plot([], [], "x", color="#d62728", ms=4.5, label="Miss")
            title_suffix = "Moisture Underlay"

        self.rover_patch = Polygon([[0, 0]], closed=True, facecolor="#2b5c8f", edgecolor="black", alpha=0.85)
        self.ax_map.add_patch(self.rover_patch)
        self.cov_ellipse = Ellipse((0, 0), width=0.1, height=0.1, angle=0.0, fill=False, edgecolor="#d62728", lw=1.2)
        self.ax_map.add_patch(self.cov_ellipse)

        self.ax_map.set_xlim(0.0, env.plot.length_m)
        self.ax_map.set_ylim(0.0, env.plot.width_m)
        self.ax_map.set_xlabel("Plot X [m]")
        self.ax_map.set_ylabel("Plot Y [m]")
        self.ax_map.set_title(f"Top-Down Digital Twin View ({title_suffix})")
        self.ax_map.legend(loc="upper right", fontsize=8, ncol=2)

        self.true_hist: list[tuple[float, float]] = []
        self.est_hist: list[tuple[float, float]] = []
        self.t_hist: list[float] = []
        self.v_hist: list[float] = []
        self.p_hist: list[float] = []

        if self.show:
            plt.ion()
            self.fig.show()

    def update(
        self,
        plant: PlantState,
        est: EstimatedState | None = None,
        power: PowerState | None = None,
        supervisor: SupervisorReport | None = None,
        seeds: Sequence[SeedDropEvent] = (),
        crop_alerts: Sequence[CropHealthAlert] = (),
        crop_status: tuple[float | None, str, str, float | None, float | None] | None = None,
        draw: bool = True,
    ) -> None:
        """Append latest state and redraw live viewer panels."""
        self.true_hist.append((plant.x_m, plant.y_m))
        if est is not None:
            self.est_hist.append((est.x_m, est.y_m))
        if power is not None:
            self.t_hist.append(plant.t_s)
            self.v_hist.append(power.v_batt_v)
            self.p_hist.append(power.p_load_w)

        if not draw:
            return
        if self.show and not plt.fignum_exists(self.fig.number):
            return

        th = np.asarray(self.true_hist)
        self.line_true.set_data(th[:, 0], th[:, 1])
        if self.est_hist:
            eh = np.asarray(self.est_hist)
            self.line_est.set_data(eh[:, 0], eh[:, 1])

        # Crop stress markers in monitoring mode, or seed drop markers in planting mode
        if self.is_monitoring:
            mild_x = [a.x_m for a in crop_alerts if a.severity == "MILD"]
            mild_y = [a.y_m for a in crop_alerts if a.severity == "MILD"]
            sev_x = [a.x_m for a in crop_alerts if a.severity == "SEVERE"]
            sev_y = [a.y_m for a in crop_alerts if a.severity == "SEVERE"]
            self.pts_good.set_data(mild_x, mild_y)
            self.pts_double.set_data(sev_x, sev_y)
        elif seeds:
            gx = [s.x_m for s in seeds if s.outcome == SeedOutcome.GOOD]
            gy = [s.y_m for s in seeds if s.outcome == SeedOutcome.GOOD]
            dx = [s.x_m for s in seeds if s.outcome == SeedOutcome.DOUBLE]
            dy = [s.y_m for s in seeds if s.outcome == SeedOutcome.DOUBLE]
            mx = [s.x_m for s in seeds if s.outcome == SeedOutcome.MISS]
            my = [s.y_m for s in seeds if s.outcome == SeedOutcome.MISS]
            self.pts_good.set_data(gx, gy)
            self.pts_double.set_data(dx, dy)
            self.pts_miss.set_data(mx, my)

        # Rover chassis polygon (0.52 m x 0.46 m)
        c, s = math.cos(plant.yaw_rad), math.sin(plant.yaw_rad)
        corners_b = np.array([[0.28, 0.23], [0.28, -0.23], [-0.28, -0.23], [-0.28, 0.23]])
        rot = np.array([[c, -s], [s, c]])
        corners_w = corners_b @ rot.T + np.array([plant.x_m, plant.y_m])
        self.rover_patch.set_xy(corners_w)

        # 2-sigma covariance ellipse
        if est is not None:
            cov2 = est.covariance_xy_yaw[:2, :2]
            vals, vecs = np.linalg.eigh(cov2)
            vals = np.maximum(vals, 1e-6)
            ang = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
            self.cov_ellipse.set_center((est.x_m, est.y_m))
            self.cov_ellipse.set_width(4.0 * math.sqrt(vals[0]))
            self.cov_ellipse.set_height(4.0 * math.sqrt(vals[1]))
            self.cov_ellipse.set_angle(ang)

        # Wheel slip & sinkage bar chart
        self.ax_slip.clear()
        if plant.wheels:
            names = [w.name for w in plant.wheels]
            slips = [abs(w.slip_ratio) * 100.0 for w in plant.wheels]
            sinks = [w.sinkage_m * 1000.0 for w in plant.wheels]
            x_idx = np.arange(len(names))
            self.ax_slip.bar(x_idx - 0.18, slips, width=0.35, label="Slip [%]", color="#e67e22")
            self.ax_slip.bar(x_idx + 0.18, sinks, width=0.35, label="Sink [mm]", color="#3498db")
            self.ax_slip.axhline(15.0, color="red", linestyle="--", lw=0.8)
            self.ax_slip.set_xticks(x_idx)
            self.ax_slip.set_xticklabels(names, fontsize=8)
            self.ax_slip.set_ylim(0, max(50.0, max(slips + sinks) * 1.15))
            self.ax_slip.legend(fontsize=7, loc="upper right")
        self.ax_slip.set_title("Per-Wheel Slip & Sinkage", fontsize=9)

        # Ground pressure vs 2.5 PSI limit
        self.ax_press.clear()
        if plant.wheels:
            names = [w.name for w in plant.wheels]
            press = [w.ground_pressure_psi for w in plant.wheels]
            colors = ["#c0392b" if p > 2.5 else "#27ae60" for p in press]
            self.ax_press.bar(names, press, color=colors)
            self.ax_press.axhline(2.5, color="#c0392b", linestyle="--", lw=1.0, label="2.5 PSI limit")
            self.ax_press.axhline(4.0, color="#7f0000", linestyle=":", lw=0.9, label="4.0 PSI dyn")
            self.ax_press.set_ylim(0, max(4.5, max(press) * 1.15))
            self.ax_press.legend(fontsize=7, loc="upper right")
        self.ax_press.set_title("Dynamic Ground Pressure [PSI]", fontsize=9)

        # Power & Voltage curve (reuse pre-created twinx axis so Tk doesn't leak subplots)
        self.ax_power.clear()
        self.ax_power_v.clear()
        self.ax_power_v.yaxis.set_label_position("right")
        self.ax_power_v.yaxis.tick_right()
        if self.t_hist:
            self.ax_power.plot(self.t_hist, self.p_hist, color="#8e44ad", lw=1.2, label="Power [W]")
            self.ax_power.set_ylabel("Power [W]", fontsize=8)
            self.ax_power_v.plot(self.t_hist, self.v_hist, color="#16a085", lw=1.0, linestyle="--", label="V_batt [V]")
            self.ax_power_v.set_ylim(9.5, 14.2)
            self.ax_power_v.tick_params(axis="y", labelsize=7)
        self.ax_power.set_title("Load Power & Bus Voltage", fontsize=9)

        # Status text panel
        self.ax_status.clear()
        self.ax_status.axis("off")
        sup_mode = supervisor.state.value if supervisor else "N/A"
        flags = ", ".join(supervisor.active_flags) if (supervisor and supervisor.active_flags) else "None"
        p_txt = (
            f"Time: {plant.t_s:6.1f} s\n"
            f"Pose: ({plant.x_m:5.2f}, {plant.y_m:5.2f}) m\n"
            f"Yaw:  {math.degrees(plant.yaw_rad):6.1f} deg\n"
            f"Speed:{plant.vx_body_m_s:6.2f} m/s\n"
            f"Pitch:{math.degrees(plant.pitch_rad):5.1f} deg\n"
            f"Roll: {math.degrees(plant.roll_rad):5.1f} deg\n"
            f"Mass: {plant.total_mass_kg:5.2f} kg (Seed {plant.seed_mass_kg:4.2f})\n"
            f"Tine draft: {plant.tine_draft_n:5.1f} N\n"
            f"Max P_stat: {plant.static_max_pressure_psi:4.2f} PSI\n"
            f"Max P_dyn:  {plant.dynamic_max_pressure_psi:4.2f} PSI\n"
            f"Bogged: {plant.is_bogged} | Tipped: {plant.is_tipped}\n\n"
        )
        if power is not None:
            p_txt += (
                f"Battery SoC: {power.soc * 100.0:5.1f} %\n"
                f"V_batt: {power.v_batt_v:5.2f} V | 5V: {power.v_5v_rail_v:4.2f} V\n"
                f"Load: {power.p_load_w:5.1f} W | Solar: {power.p_solar_w:4.1f} W\n"
                f"Energy used: {power.energy_used_wh:5.2f} Wh\n"
                f"Enc T: {power.enclosure_temp_c:4.1f} C | CPU: {power.pi_cpu_temp_c:4.1f} C\n"
                f"Drv T: {power.driver_left_temp_c:4.1f}/{power.driver_right_temp_c:4.1f} C\n"
                f"BMS Cut: {power.bms_cutoff} | Brownout: {power.pi_brownout}\n\n"
            )
        p_txt += f"Supervisor: {sup_mode}\nFlags: {flags}"
        if crop_status is not None:
            c_ndvi, c_sev, c_cause, c_moist, c_temp = crop_status
            ndvi_s = f"{c_ndvi:.2f}" if c_ndvi is not None else "N/A (no cam)"
            m_s = f"{c_moist:.2f}" if c_moist is not None else "--"
            t_s = f"{c_temp:.1f} C" if c_temp is not None else "--"
            sev_cnt = sum(1 for a in crop_alerts if a.severity == "SEVERE")
            mild_cnt = sum(1 for a in crop_alerts if a.severity == "MILD")
            p_txt += (
                f"\n\nCrop Health: {c_sev}"
                f"{f' ({c_cause})' if c_cause != 'NONE' else ''}\n"
                f"NDVI: {ndvi_s} | Moist: {m_s} | T: {t_s}\n"
                f"Sick spots: {len(crop_alerts)} ({sev_cnt} severe, {mild_cnt} mild)"
            )
        self.ax_status.text(
            0.03, 0.97, p_txt, va="top", ha="left", family="monospace", fontsize=8.5
        )

        if self.show:
            self.fig.canvas.draw_idle()
            plt.pause(0.001)

    def finalize(self) -> None:
        """Save snapshot if save_path is configured and close interactive mode cleanly."""
        if self.save_path is not None:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            if plt.fignum_exists(self.fig.number):
                self.fig.savefig(self.save_path, dpi=150)
        if self.show:
            plt.ioff()
            if plt.fignum_exists(self.fig.number):
                plt.show()
        else:
            plt.close(self.fig)
