"""ISO 7256-1 / Kachman-Smith seeding uniformity metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from core.types import SeedDropEvent, SeedOutcome


@dataclass(frozen=True)
class SeedingMetrics:
    """Standard ISO 7256-1 planter spacing & accuracy indices."""

    total_events: int
    total_seeds_dropped: int
    quality_of_feed_index: float  # Fraction in [0.5 * X_ref, 1.5 * X_ref]
    miss_index: float             # Fraction > 1.5 * X_ref (or missed cells)
    multiples_index: float        # Fraction < 0.5 * X_ref (or doubles)
    spacing_cv: float             # Coefficient of variation among quality-of-feed spacings
    mean_spacing_m: float
    count_error_frac: float       # (dropped - expected) / expected
    coverage_rate: float


def compute_seeding_metrics(
    events: Sequence[SeedDropEvent],
    target_spacing_m: float,
    total_planted_distance_m: float,
) -> SeedingMetrics:
    """Compute ISO 7256-1 spacing quality indices from logged SeedDropEvents."""
    if not events:
        return SeedingMetrics(0, 0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0)

    n_ev = len(events)
    n_good = sum(1 for e in events if e.outcome == SeedOutcome.GOOD)
    n_double = sum(1 for e in events if e.outcome == SeedOutcome.DOUBLE)
    n_miss = sum(1 for e in events if e.outcome == SeedOutcome.MISS)
    total_seeds = n_good + 2 * n_double
    covered_frac = sum(1 for e in events if e.covered) / n_ev

    spacings = np.array(
        [e.spacing_from_prev_m for e in events if e.spacing_from_prev_m is not None and e.spacing_from_prev_m > 0.0],
        dtype=float,
    )
    if len(spacings) > 0:
        lo = 0.5 * target_spacing_m
        hi = 1.5 * target_spacing_m
        in_band = spacings[(spacings >= lo) & (spacings <= hi)]
        qfi = float(len(in_band) / len(spacings))
        miss_idx = float(np.sum(spacings > hi) / len(spacings))
        mult_idx = float(np.sum(spacings < lo) / len(spacings))
        # Blend in explicit cell-level doubles/misses when spacing collapses
        mult_idx = max(mult_idx, n_double / max(1, n_ev))
        miss_idx = max(miss_idx, n_miss / max(1, n_ev))
        qfi = float(np.clip(1.0 - miss_idx - mult_idx, 0.0, 1.0))
        cv = float(np.std(in_band) / np.mean(in_band)) if len(in_band) > 1 else 0.0
        mean_sp = float(np.mean(spacings))
    else:
        qfi = n_good / n_ev
        miss_idx = n_miss / n_ev
        mult_idx = n_double / n_ev
        cv = 0.0
        mean_sp = 0.0

    expected_seeds = max(1.0, total_planted_distance_m / max(1e-3, target_spacing_m))
    count_err = (total_seeds - expected_seeds) / expected_seeds

    return SeedingMetrics(
        total_events=n_ev,
        total_seeds_dropped=total_seeds,
        quality_of_feed_index=qfi,
        miss_index=miss_idx,
        multiples_index=mult_idx,
        spacing_cv=cv,
        mean_spacing_m=mean_sp,
        count_error_frac=float(count_err),
        coverage_rate=float(covered_frac),
    )
