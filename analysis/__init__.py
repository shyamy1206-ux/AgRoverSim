"""KPI computation, SALib Sobol/Morris analysis, and HTML report generation (Phase 2 & 6)."""

from analysis.kpis import MissionKPIs, evaluate_mission_kpis
from analysis.report_gen import generate_html_report
from analysis.sensitivity import (
    DEFAULT_SENSITIVITY_BOUNDS,
    DEFAULT_SENSITIVITY_OUTPUTS,
    build_salib_problem,
    run_morris_sensitivity,
    run_sobol_sensitivity,
)

__all__ = [
    "DEFAULT_SENSITIVITY_BOUNDS",
    "DEFAULT_SENSITIVITY_OUTPUTS",
    "MissionKPIs",
    "build_salib_problem",
    "evaluate_mission_kpis",
    "generate_html_report",
    "run_morris_sensitivity",
    "run_sobol_sensitivity",
]
