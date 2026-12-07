"""Lightweight pure-NumPy 2D spatial filters (removes runtime SciPy dependency)."""

from __future__ import annotations

import math
import numpy as np


def gaussian_filter_2d(
    grid: np.ndarray,
    sigma: float,
    truncate: float = 4.0,
) -> np.ndarray:
    """Separable 2D Gaussian filter with reflect padding matching scipy.ndimage.gaussian_filter."""
    arr = np.asarray(grid, dtype=np.float64)
    if sigma <= 0.0:
        return arr.copy()

    radius = max(1, int(truncate * float(sigma) + 0.5))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))

    def _convolve_axis0(data: np.ndarray) -> np.ndarray:
        # Match scipy reflect ('d c b a | a b c d | d c b a') boundary extension
        padded = np.pad(data, ((radius, radius), (0, 0)), mode="symmetric")
        out = np.zeros_like(data, dtype=np.float64)
        n = data.shape[0]
        for idx, weight in enumerate(kernel):
            out += weight * padded[idx : idx + n, :]
        return out

    temp = _convolve_axis0(arr)
    return _convolve_axis0(temp.T).T
