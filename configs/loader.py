"""Loads and merges build, soil, seed, scenario, and threshold YAML configurations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml

from core.paths import get_resource_path


CONFIG_DIR = get_resource_path("configs")


def _load_yaml(filename: str) -> dict[str, Any]:
    with (CONFIG_DIR / filename).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class SimConfig:
    """Fully resolved simulation configuration with deterministic provenance hash."""

    build_id: str
    build: dict[str, Any]
    scenario_id: str
    scenario: dict[str, Any]
    soil: dict[str, Any]
    seed_spec: dict[str, Any]
    thresholds: dict[str, Any]
    stack_id: str = "open_loop"
    master_seed: int = 42
    dt_plant_s: float = 0.001  # 1 kHz default; 0.005 (200 Hz) allowed for Monte Carlo
    lean_options: list[str] = field(default_factory=list)
    addons: list[str] = field(default_factory=list)

    @property
    def config_hash(self) -> str:
        """Short SHA-256 hash uniquely identifying the resolved configuration."""
        payload = {
            "build_id": self.build_id,
            "build": self.build,
            "scenario_id": self.scenario_id,
            "scenario": self.scenario,
            "soil": self.soil,
            "seed_spec": self.seed_spec,
            "stack_id": self.stack_id,
            "dt_plant_s": self.dt_plant_s,
            "lean_options": self.lean_options,
            "addons": self.addons,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]


def load_sim_config(
    build_id: str = "standard_mvp",
    scenario_id: str = "phase1_straight_line",
    stack_id: str = "open_loop",
    master_seed: int = 42,
    lean_options: list[str] | None = None,
    addons: list[str] | None = None,
    dt_plant_s: float = 0.001,
    overrides: dict[str, Any] | None = None,
) -> SimConfig:
    """Resolve a complete SimConfig by merging base build, lean options, add-ons, and scenario."""
    builds_doc = _load_yaml("builds.yaml")
    soils_doc = _load_yaml("soils.yaml")
    seeds_doc = _load_yaml("seeds.yaml")
    scenarios_doc = _load_yaml("scenarios.yaml")
    thresholds_doc = _load_yaml("thresholds.yaml")

    if build_id not in builds_doc["builds"]:
        raise KeyError(f"Unknown build_id '{build_id}'.")
    if scenario_id not in scenarios_doc["scenarios"]:
        raise KeyError(f"Unknown scenario_id '{scenario_id}'.")

    build = dict(builds_doc["builds"][build_id])
    # Defaults for optional caster geometry if Lean 2WD option is later applied
    build.setdefault("caster_width_m", 0.025)
    build.setdefault("caster_radius_m", 0.040)
    build.setdefault("caster_min_contact_m", 0.015)
    build.setdefault("compute_latency_scale", 1.0)

    applied_lean = list(lean_options or [])
    for opt_name in applied_lean:
        opt = builds_doc["lean_options"][opt_name]
        build["cost_inr"] = build["cost_inr"] + opt.get("delta_cost_inr", 0)
        build["base_mass_kg"] = max(4.0, build["base_mass_kg"] + opt.get("delta_mass_kg", 0.0))
        for k, v in opt.items():
            if k not in ("description", "delta_cost_inr", "delta_mass_kg"):
                build[k] = v

    applied_addons = list(addons or [])
    for addon_name in applied_addons:
        addon = builds_doc["addons"][addon_name]
        build["cost_inr"] = build["cost_inr"] + addon.get("delta_cost_inr", 0)
        build["base_mass_kg"] = build["base_mass_kg"] + addon.get("delta_mass_kg", 0.0)
        for k, v in addon.items():
            if k not in ("description", "delta_cost_inr", "delta_mass_kg"):
                build[k] = v

    scenario = dict(scenarios_doc["scenarios"][scenario_id])
    extra_soil: dict[str, Any] = {}
    extra_seed: dict[str, Any] = {}
    if overrides:
        for k, v in overrides.items():
            if k.startswith("soil."):
                extra_soil[k[5:]] = v
            elif k.startswith("seed."):
                extra_seed[k[5:]] = v
            elif k in build:
                build[k] = v
            else:
                scenario[k] = v

    soil = dict(soils_doc["soils"][scenario["soil"]])
    soil.update(extra_soil)
    seed_spec = dict(seeds_doc["seeds"][scenario["seed"]])
    seed_spec.update(extra_seed)
    thresholds = dict(thresholds_doc["thresholds"])

    return SimConfig(
        build_id=build_id,
        build=build,
        scenario_id=scenario_id,
        scenario=scenario,
        soil=soil,
        seed_spec=seed_spec,
        thresholds=thresholds,
        stack_id=stack_id,
        master_seed=master_seed,
        dt_plant_s=dt_plant_s,
        lean_options=applied_lean,
        addons=applied_addons,
    )
