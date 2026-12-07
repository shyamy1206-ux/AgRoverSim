"""Automated Phase 6 HTML engineering report & high-DPI visualization generator."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import html
from pathlib import Path
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


def _fig_to_base64(fig: Figure, save_path: Path | None = None) -> str:
    """Save matplotlib figure via offscreen Agg canvas and return base64 PNG data URI."""
    FigureCanvasAgg(fig)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        raw = save_path.read_bytes()
    else:
        import io

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        raw = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _plot_e1_stacks(e1_df: pd.DataFrame, out_path: Path) -> str:
    agg = (
        e1_df.groupby("stack_id", as_index=False)[["cte_rms_m", "cte_p95_m", "row_spacing_err_max_m", "ate_m"]]
        .mean()
    )
    order = [s for s in ["stack_a", "stack_b", "stack_c", "rtk_ref", "oracle"] if s in set(agg["stack_id"])]
    agg = agg.set_index("stack_id").loc[order].reset_index()

    fig = Figure(figsize=(10.5, 4.0))
    axes = fig.subplots(1, 2)
    x = np.arange(len(agg))
    w = 0.28
    axes[0].bar(x - w, agg["cte_rms_m"] * 100.0, width=w, label="CTE RMS [cm]", color="#2b6cb0")
    axes[0].bar(x, agg["cte_p95_m"] * 100.0, width=w, label="CTE P95 [cm]", color="#38a169")
    axes[0].bar(x + w, agg["row_spacing_err_max_m"] * 100.0, width=w, label="Row Err [cm]", color="#dd6b20")
    axes[0].axhline(3.0, color="#c53030", ls="--", lw=1.0, label="RMS Limit (3 cm)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.upper() for s in agg["stack_id"]])
    axes[0].set_ylabel("Error [cm]")
    axes[0].set_title("Cross-Track & Row-Spacing Comparison")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, agg["ate_m"], color="#6b46c1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.upper() for s in agg["stack_id"]])
    axes[1].set_ylabel("Mean ATE [m]")
    axes[1].set_title("Absolute Trajectory Estimation Error (ATE)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig, out_path)


def _plot_e3_pareto(e3_df: pd.DataFrame, out_path: Path) -> str:
    fig = Figure(figsize=(6.8, 4.2))
    ax = fig.subplots()
    ok = e3_df[e3_df["mission_success"] == True]
    fail = e3_df[e3_df["mission_success"] == False]
    if len(ok):
        ax.scatter(ok["cost_inr"], ok["cte_rms_m"] * 100.0, s=75, c="#2f855a", label="Success", zorder=3)
    if len(fail):
        ax.scatter(fail["cost_inr"], fail["cte_rms_m"] * 100.0, s=85, marker="X", c="#c53030", label="Failed/Bogged", zorder=3)
    for _, r in e3_df.iterrows():
        lbl = str(r["label"]).replace("E3:lean:", "").replace("E3:", "")
        ax.annotate(lbl, (r["cost_inr"], r["cte_rms_m"] * 100.0), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Build BOM Cost [INR]")
    ax.set_ylabel("CTE RMS [cm]")
    ax.set_title("Cost vs Tracking Accuracy Pareto (Lean Ablation)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_base64(fig, out_path)


def _plot_fmea(fmea_df: pd.DataFrame, out_path: Path) -> str:
    top = fmea_df.sort_values("rpn", ascending=True).tail(13)
    fig = Figure(figsize=(7.2, 4.4))
    ax = fig.subplots()
    colors = ["#c53030" if v >= 100 else ("#dd6b20" if v >= 60 else "#3182ce") for v in top["rpn"]]
    ax.barh(top["fault_id"], top["rpn"], color=colors)
    ax.set_xlabel("Risk Priority Number (RPN = Severity x Occurrence x Detection)")
    ax.set_title("Section 8 Fault-Injection FMEA Ranking")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig, out_path)


def _plot_sensitivity(sens_df: pd.DataFrame, metric_col: str, target_output: str, title: str, out_path: Path) -> str:
    sub = sens_df[sens_df["output"] == target_output].sort_values(metric_col, ascending=True)
    fig = Figure(figsize=(6.8, 3.8))
    ax = fig.subplots()
    ax.barh(sub["parameter"], sub[metric_col], color="#2b6cb0")
    ax.set_xlabel(metric_col)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig, out_path)


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p><em>No data supplied for this section.</em></p>"
    view = df.head(max_rows).copy()
    for col in view.select_dtypes(include=["float", "float64", "float32"]).columns:
        view[col] = view[col].map(lambda x: f"{x:.4g}")
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in view.columns)
    rows_html = []
    for _, row in view.iterrows():
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row.tolist())
        rows_html.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"


def generate_html_report(
    out_html_path: str | Path,
    e1_df: pd.DataFrame | None = None,
    e3_df: pd.DataFrame | None = None,
    e6_df: pd.DataFrame | None = None,
    fmea_df: pd.DataFrame | None = None,
    morris_df: pd.DataFrame | None = None,
    sobol_df: pd.DataFrame | None = None,
    title: str = "Agricultural Rover Digital Twin — Phase 6 Verification Report",
) -> Path:
    """Compile charts + formatted KPI, Pareto, FMEA, and SALib sensitivity tables into one HTML file."""
    out_path = Path(out_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    assets_dir = out_path.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    charts_html: list[str] = []
    sections_html: list[str] = []
    summary_cards: list[str] = []

    if e1_df is not None and not e1_df.empty:
        uri = _plot_e1_stacks(e1_df, assets_dir / "e1_stacks.png")
        charts_html.append(f'<div class="card"><h3>E1: Autonomy Stack Comparison</h3><img src="{uri}" alt="E1 Stack Comparison"/></div>')
        cols = [c for c in ("label", "stack_id", "scenario_id", "seed", "mission_success", "cte_rms_m", "cte_p95_m", "row_spacing_err_max_m", "ate_m", "mean_slip", "qfi", "wh_per_acre") if c in e1_df.columns]
        sections_html.append(f"<section><h2>E1 — Baseline Autonomy Stack Matrix</h2>{_df_to_html_table(e1_df[cols])}</section>")
        if "stack_c" in set(e1_df["stack_id"]):
            sc_df = e1_df[e1_df["stack_id"] == "stack_c"]
            summary_cards.append(f'<div class="kpi"><span>Stack C Mean CTE RMS</span><strong>{sc_df["cte_rms_m"].mean()*100:.2f} cm</strong></div>')
            summary_cards.append(f'<div class="kpi"><span>Stack C Pass Rate</span><strong>{sc_df["mission_success"].mean()*100:.0f}%</strong></div>')
            summary_cards.append(f'<div class="kpi"><span>Stack C Mean QFI</span><strong>{sc_df["qfi"].mean()*100:.1f}%</strong></div>')

    if e3_df is not None and not e3_df.empty:
        uri = _plot_e3_pareto(e3_df, assets_dir / "e3_pareto.png")
        charts_html.append(f'<div class="card"><h3>E3: Lean Cost vs CTE Pareto</h3><img src="{uri}" alt="E3 Pareto"/></div>')
        cols = [c for c in ("label", "cost_inr", "mass_kg", "mission_success", "cte_rms_m", "mean_slip", "qfi", "wh_per_acre", "supervisor_events") if c in e3_df.columns]
        sections_html.append(f"<section><h2>E3 — Lean Hardware Ablation</h2>{_df_to_html_table(e3_df[cols])}</section>")

    if e6_df is not None and not e6_df.empty:
        cols = [c for c in ("label", "addons", "cost_inr", "mass_kg", "mission_success", "cte_rms_m", "qfi", "wh_per_acre") if c in e6_df.columns]
        sections_html.append(f"<section><h2>E6 — Optional Add-On ROI Matrix</h2>{_df_to_html_table(e6_df[cols])}</section>")

    if fmea_df is not None and not fmea_df.empty:
        uri = _plot_fmea(fmea_df, assets_dir / "fmea_rpn.png")
        charts_html.append(f'<div class="card"><h3>Section 8 FMEA Risk Priority</h3><img src="{uri}" alt="FMEA Ranking"/></div>')
        cols = [c for c in ("fault_id", "mission_success", "severity", "occurrence", "detection", "rpn", "delta_cte_m", "delta_qfi", "supervisor_events") if c in fmea_df.columns]
        sections_html.append(f"<section><h2>Section 8 — Automated FMEA Table</h2>{_df_to_html_table(fmea_df[cols])}</section>")
        summary_cards.append(f'<div class="kpi"><span>Top FMEA Risk (RPN)</span><strong>{html.escape(str(fmea_df.iloc[0]["fault_id"]))} ({int(fmea_df.iloc[0]["rpn"])})</strong></div>')

    if morris_df is not None and not morris_df.empty:
        target_out = "cte_rms_m" if "cte_rms_m" in set(morris_df["output"]) else str(morris_df["output"].iloc[0])
        uri = _plot_sensitivity(morris_df, "mu_star", target_out, f"Morris mu* Sensitivity ({target_out})", assets_dir / "morris_sensitivity.png")
        charts_html.append(f'<div class="card"><h3>SALib Morris Screening</h3><img src="{uri}" alt="Morris Sensitivity"/></div>')
        sections_html.append(f"<section><h2>SALib Morris Elementary Effects</h2>{_df_to_html_table(morris_df)}</section>")

    if sobol_df is not None and not sobol_df.empty:
        target_out = "cte_rms_m" if "cte_rms_m" in set(sobol_df["output"]) else str(sobol_df["output"].iloc[0])
        uri = _plot_sensitivity(sobol_df, "ST", target_out, f"Sobol Total-Order ST ({target_out})", assets_dir / "sobol_sensitivity.png")
        charts_html.append(f'<div class="card"><h3>SALib Sobol Variance Indices</h3><img src="{uri}" alt="Sobol Sensitivity"/></div>')
        sections_html.append(f"<section><h2>SALib Sobol First & Total-Order Indices</h2>{_df_to_html_table(sobol_df)}</section>")

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 28px; background: #f7fafc; color: #1a202c; }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.65rem; }}
    .meta {{ color: #4a5568; margin-bottom: 20px; font-size: 0.9rem; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 22px; }}
    .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    .kpi span {{ display: block; font-size: 0.8rem; color: #718096; text-transform: uppercase; }}
    .kpi strong {{ font-size: 1.3rem; color: #2b6cb0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
    .card h3 {{ margin: 0 0 10px 0; font-size: 1.05rem; }}
    .card img {{ width: 100%; height: auto; border-radius: 4px; }}
    section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 18px; overflow-x: auto; }}
    section h2 {{ margin: 0 0 12px 0; font-size: 1.15rem; color: #2d3748; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; white-space: nowrap; }}
    th {{ background: #edf2f7; font-weight: 600; }}
    tr:hover {{ background: #f7fafc; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="meta">Generated: {ts}</div>
  <div class="kpis">{''.join(summary_cards)}</div>
  <div class="grid">{''.join(charts_html)}</div>
  {''.join(sections_html)}
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
