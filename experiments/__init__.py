"""Monte Carlo, sensitivity, failure-boundary, and FMEA experiment runners (Phase 5)."""

from experiments.fmea import DEFAULT_OCCURRENCE, run_fmea_catalogue
from experiments.monte_carlo import (
    run_e1_baseline_matrix,
    run_e2_terrain_soil_boundaries,
    run_e3_lean_ablation,
    run_e4_weather_thermal_stress,
    run_e5_seeding_metering_accuracy,
    run_e6_addon_roi,
    run_monte_carlo_sweep,
    run_single_mission,
)

__all__ = [
    "DEFAULT_OCCURRENCE",
    "run_e1_baseline_matrix",
    "run_e2_terrain_soil_boundaries",
    "run_e3_lean_ablation",
    "run_e4_weather_thermal_stress",
    "run_e5_seeding_metering_accuracy",
    "run_e6_addon_roi",
    "run_fmea_catalogue",
    "run_monte_carlo_sweep",
    "run_single_mission",
]
