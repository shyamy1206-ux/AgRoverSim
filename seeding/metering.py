"""Physical seed metering, drop-tube transport, furrow bounce/roll, and coverage model."""

from __future__ import annotations

import math
import numpy as np
from configs.loader import SimConfig
from core.types import PlantState, PowerState, SeedDropEvent, SeedOutcome
from environment.world import Environment


class SeedMeteringSimulator:
    """Simulates gravity-fed hopper, NEMA 17 + TMC2209 metering wheel, and furrow placement."""

    def __init__(self, cfg: SimConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        sp = cfg.seed_spec

        self.seed_name = str(sp["name"])
        self.seed_diam_mm = float(sp["diameter_mm"])
        self.seed_diam_std_mm = float(sp["diameter_std_mm"])
        self.seed_mass_kg = float(sp["thousand_seed_mass_g"]) * 1e-6  # 1000-seed mass -> 1 seed kg
        self.target_spacing_m = float(sp["seed_spacing_m"])
        self.target_depth_m = float(sp["target_depth_m"])
        self.n_cells = int(sp["metering_cells"])
        self.restitution = float(sp["bounce_restitution"])

        # Stepper geometry: 200 full steps/rev * 16x microstepping = 3200 microsteps/rev
        self.microsteps_per_rev = 3200.0
        self.steps_per_cell = self.microsteps_per_rev / self.n_cells

        # Add-on flags (Risk #3 fixes)
        self.has_drop_sensor = bool(cfg.build.get("has_drop_sensor", False))
        self.has_stallguard = bool(cfg.build.get("has_stallguard", False))

        # Internal physical state
        self.hopper_seeds_remaining = int(round(float(cfg.scenario.get("initial_seed_kg", 2.0)) / max(1e-7, self.seed_mass_kg)))
        self.metered_count_est = 0
        self.step_accumulator = 0.0
        self.missed_step_accum = 0.0
        self.along_track_m = 0.0
        self.prev_drop_along_by_row: dict[int, float] = {}

        # Fault states
        self.jammed = False
        self.sticky_wet_seed = False
        self.drop_sensor_failed = False

        # Drop-tube in-flight queue: (release_t_s, row_idx, x_rel, y_rel, outcome, depth, covered)
        self._in_flight: list[tuple[float, int, SeedOutcome, float, bool]] = []
        self.events: list[SeedDropEvent] = []
        self.drop_pulses_this_step = 0
        self.stallguard_tripped = False

    def clear_jam(self) -> None:
        """Attempt mechanical unjamming by reversing stepper briefly."""
        self.jammed = False
        self.stallguard_tripped = False

    def step(
        self,
        dt_s: float,
        stepper_rate_hz: float,
        tine_deployed: bool,
        tine_depth_cmd_m: float,
        row_idx: int,
        plant: PlantState,
        power: PowerState,
        env: Environment,
    ) -> tuple[int, bool, float]:
        """Advance metering wheel and drop-tube physics by dt_s.

        Returns:
          (drop_pulse_count, stallguard_jam_flag, consumed_seed_mass_kg)
        """
        self.drop_pulses_this_step = 0
        consumed_mass = 0.0

        # Update distance traveled along current row
        self.along_track_m += abs(plant.vx_body_m_s) * dt_s

        # 1. Stepper missed-step & StallGuard jam dynamics
        if abs(stepper_rate_hz) > 1.0 and tine_deployed:
            # Missed-step probability grows with high step rate, low bus voltage, and vibration
            vib_level = abs(plant.vx_body_m_s) * 1.5 + abs(plant.ax_body_m_s2) * 0.2
            volt_deficit = max(0.0, 11.5 - power.v_batt_v)
            rate_excess = max(0.0, abs(stepper_rate_hz) - 1800.0) / 1500.0
            p_miss_step = float(np.clip(0.002 + 0.04 * rate_excess + 0.06 * volt_deficit + 0.015 * vib_level, 0.0, 0.5))

            if self.jammed:
                # Meter wheel is blocked -> no effective cell advance; StallGuard detects high back-EMF load
                self.stallguard_tripped = self.has_stallguard
            else:
                self.stallguard_tripped = False
                eff_steps = abs(stepper_rate_hz) * dt_s * (1.0 - p_miss_step)
                self.step_accumulator += eff_steps

                # Cell release occurs every `steps_per_cell` microsteps
                while self.step_accumulator >= self.steps_per_cell:
                    self.step_accumulator -= self.steps_per_cell
                    self.metered_count_est += 1
                    outcome, n_seeds = self._evaluate_cell_fill(plant, env)
                    if n_seeds > 0:
                        self.hopper_seeds_remaining = max(0, self.hopper_seeds_remaining - n_seeds)
                        consumed_mass += n_seeds * self.seed_mass_kg

                    # Drop-tube transit delay + bounce variance (~0.14 s nominal)
                    delay_s = float(np.clip(0.14 + self.rng.normal(0.0, 0.012), 0.08, 0.24))
                    soil = env.soil_at(plant.x_m, plant.y_m)
                    # Furrow depth varies with sinkage & clods; press wheel covers poorly in cloddy/sticky soil
                    depth_m = max(0.005, tine_depth_cmd_m + float(self.rng.normal(0.0, 0.005)) - 0.2 * plant.wheels[0].sinkage_m if plant.wheels else tine_depth_cmd_m)
                    p_cover = float(np.clip(0.96 - 0.15 * soil.stickiness - 0.08 * env.weed_density, 0.45, 0.99))
                    covered = bool(self.rng.random() < p_cover)
                    self._in_flight.append((plant.t_s + delay_s, row_idx, outcome, depth_m, covered))

        # 2. Deliver seeds reaching the furrow at `plant.t_s`
        still_flying: list[tuple[float, int, SeedOutcome, float, bool]] = []
        for rel_t, r_idx, outcome, depth_m, covered in self._in_flight:
            if plant.t_s >= rel_t:
                # Seed bounce/roll in furrow along travel direction
                roll_m = float(self.rng.normal(0.0, 0.012 * (1.0 + self.restitution) * (1.0 + abs(plant.vx_body_m_s))))
                drop_x = plant.x_m - 0.22 * math.cos(plant.yaw_rad) + roll_m * math.cos(plant.yaw_rad)
                drop_y = plant.y_m - 0.22 * math.sin(plant.yaw_rad) + roll_m * math.sin(plant.yaw_rad)

                if outcome != SeedOutcome.MISS:
                    if self.has_drop_sensor and not self.drop_sensor_failed:
                        self.drop_pulses_this_step += 1 if outcome == SeedOutcome.GOOD else 2

                prev_s = self.prev_drop_along_by_row.get(r_idx)
                cur_s = self.along_track_m + roll_m
                spacing = (cur_s - prev_s) if (prev_s is not None and outcome != SeedOutcome.MISS) else None
                if outcome != SeedOutcome.MISS:
                    self.prev_drop_along_by_row[r_idx] = cur_s

                self.events.append(
                    SeedDropEvent(
                        t_s=plant.t_s,
                        x_m=drop_x,
                        y_m=drop_y,
                        row_idx=r_idx,
                        along_track_m=cur_s,
                        outcome=outcome,
                        depth_m=depth_m,
                        covered=covered,
                        spacing_from_prev_m=spacing,
                    )
                )
            else:
                still_flying.append((rel_t, r_idx, outcome, depth_m, covered))
        self._in_flight = still_flying

        return self.drop_pulses_this_step, self.stallguard_tripped, consumed_mass

    def _evaluate_cell_fill(self, plant: PlantState, env: Environment) -> tuple[SeedOutcome, int]:
        """Probabilistic single / double / miss cell fill model.

        Depends on:
          - empty hopper (guaranteed miss)
          - hopper bridging / sticky wet seed
          - tilt (pitch/roll degrades gravity feed into cells)
          - wheel angular velocity (high RPM shortens cell fill time)
          - seed diameter CV (tiny mustard seeds double easily; oversized seeds bridge)
        """
        if self.hopper_seeds_remaining <= 0:
            return SeedOutcome.MISS, 0

        # Base miss probability increases with tilt, high fill rate, low hopper level, sticky seed
        tilt_rad = math.hypot(plant.pitch_rad, plant.roll_rad)
        tilt_pen = max(0.0, (tilt_rad - math.radians(6.0)) * 0.45)
        level_frac = min(1.0, self.hopper_seeds_remaining / 500.0)
        low_level_pen = 0.08 * (1.0 - level_frac)
        speed_pen = max(0.0, abs(plant.vx_body_m_s) - 0.55) * 0.14
        wet_pen = 0.22 if self.sticky_wet_seed else 0.0
        size_cv = self.seed_diam_std_mm / max(0.5, self.seed_diam_mm)

        p_miss = float(np.clip(0.02 + tilt_pen + low_level_pen + speed_pen + wet_pen, 0.01, 0.75))

        # Doubles happen more with tiny seeds (e.g. mustard) or high vibration
        tiny_factor = max(0.0, (4.0 - self.seed_diam_mm) / 4.0)
        p_double = float(np.clip(0.015 + 0.08 * tiny_factor + 0.05 * size_cv, 0.005, 0.25))

        u = float(self.rng.random())
        if u < p_miss:
            return SeedOutcome.MISS, 0
        if u < p_miss + p_double:
            n_seeds = min(2, self.hopper_seeds_remaining)
            return SeedOutcome.DOUBLE, n_seeds
        return SeedOutcome.GOOD, 1
