"""2D field terrain heightmap: macro slope, ridge-and-furrow microrelief, ruts, clods, and rocks."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from environment._filters import gaussian_filter_2d as gaussian_filter


@dataclass(frozen=True)
class RockObstacle:
    """Discrete stone or root that can spike tine draft or jostle a wheel."""

    x_m: float
    y_m: float
    radius_m: float
    height_m: float


class TerrainMap:
    """Gridded heightfield with bilinear height and slope-gradient queries."""

    def __init__(
        self,
        length_m: float,
        width_m: float,
        slope_x_deg: float,
        slope_y_deg: float,
        roughness_m: float,
        row_spacing_m: float,
        ab_origin_y_m: float,
        rock_count: int,
        rng: np.random.Generator,
        grid_res_m: float = 0.10,
        ridge_amplitude_m: float = 0.025,
    ) -> None:
        self.length_m = float(length_m)
        self.width_m = float(width_m)
        self.res_m = float(grid_res_m)
        self.nx = int(math.ceil(self.length_m / self.res_m)) + 1
        self.ny = int(math.ceil(self.width_m / self.res_m)) + 1

        xs = np.linspace(0.0, self.length_m, self.nx)
        ys = np.linspace(0.0, self.width_m, self.ny)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")

        # 1. Macro slope plane: z_slope = x * tan(slope_x) + y * tan(slope_y)
        tan_sx = math.tan(math.radians(slope_x_deg))
        tan_sy = math.tan(math.radians(slope_y_deg))
        z = xx * tan_sx + yy * tan_sy

        # 2. Ridge-and-furrow microrelief across crop rows
        # Equation: z_ridge = A * cos(2*pi * (y - y0) / row_spacing)
        if ridge_amplitude_m > 0.0 and row_spacing_m > 0.0:
            phase = 2.0 * math.pi * (yy - ab_origin_y_m) / row_spacing_m
            z += ridge_amplitude_m * np.cos(phase)

        # 3. Correlated soil roughness (clods & wheel ruts) via Gaussian-filtered noise
        if roughness_m > 0.0:
            raw_noise = rng.normal(0.0, 1.0, size=(self.nx, self.ny))
            # Clods (~0.25 m correlation) + broader undulations (~1.2 m correlation)
            clods = gaussian_filter(raw_noise, sigma=max(1.0, 0.20 / self.res_m))
            undul = gaussian_filter(
                rng.normal(0.0, 1.0, size=(self.nx, self.ny)),
                sigma=max(1.0, 1.0 / self.res_m),
            )
            clods /= max(1e-6, float(np.std(clods)))
            undul /= max(1e-6, float(np.std(undul)))
            z += roughness_m * (0.65 * clods + 0.35 * undul)

        # 4. Discrete rocks / roots embedded in the field
        self.rocks: list[RockObstacle] = []
        for _ in range(int(rock_count)):
            rx = float(rng.uniform(3.0, max(3.5, self.length_m - 3.0)))
            ry = float(rng.uniform(1.5, max(2.0, self.width_m - 1.5)))
            rr = float(rng.uniform(0.06, 0.14))
            rh = float(rng.uniform(0.03, 0.07))
            self.rocks.append(RockObstacle(rx, ry, rr, rh))
            dist2 = (xx - rx) ** 2 + (yy - ry) ** 2
            z += rh * np.exp(-dist2 / (2.0 * (rr * 0.6) ** 2))

        self.z_grid = z.astype(np.float64)
        # Precompute spatial derivatives dz/dx and dz/dy using central finite differences
        self.dz_dx_grid, self.dz_dy_grid = np.gradient(self.z_grid, self.res_m, self.res_m)

    def _bilinear(self, grid: np.ndarray, x_m: float, y_m: float) -> float:
        fx = float(np.clip(x_m / self.res_m, 0.0, self.nx - 1.0001))
        fy = float(np.clip(y_m / self.res_m, 0.0, self.ny - 1.0001))
        ix = int(fx)
        iy = int(fy)
        tx = fx - ix
        ty = fy - iy
        v00 = grid[ix, iy]
        v10 = grid[ix + 1, iy]
        v01 = grid[ix, iy + 1]
        v11 = grid[ix + 1, iy + 1]
        return float(
            (1.0 - tx) * (1.0 - ty) * v00
            + tx * (1.0 - ty) * v10
            + (1.0 - tx) * ty * v01
            + tx * ty * v11
        )

    def height_at(self, x_m: float, y_m: float) -> float:
        """Query terrain elevation z(x, y) [m]."""
        return self._bilinear(self.z_grid, x_m, y_m)

    def gradient_at(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Query local terrain slope (dz/dx, dz/dy) [-]."""
        return (
            self._bilinear(self.dz_dx_grid, x_m, y_m),
            self._bilinear(self.dz_dy_grid, x_m, y_m),
        )

    def is_rock_hit(self, x_m: float, y_m: float) -> bool:
        """Return True if a point (e.g. furrow tine) intersects a buried rock/root."""
        for rock in self.rocks:
            if (x_m - rock.x_m) ** 2 + (y_m - rock.y_m) ** 2 <= rock.radius_m ** 2:
                return True
        return False
