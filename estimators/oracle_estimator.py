"""Oracle ground-truth state pass-through estimator (benchmark upper bound only)."""

from __future__ import annotations

import numpy as np
from core.interfaces import StateEstimator
from core.types import ActuatorCommand, EstimatedState, PlantState, SensorFrame


class OracleEstimator(StateEstimator):
    """Returns exact ground-truth PlantState pose/velocity/slip with zero estimation error."""

    def __init__(self) -> None:
        self._plant: PlantState | None = None
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self._plant = None
        self._x = float(x_m)
        self._y = float(y_m)
        self._yaw = float(yaw_rad)

    def set_plant_state(self, plant: PlantState) -> None:
        """Supply latest ground-truth PlantState prior to estimator.step()."""
        self._plant = plant

    def step(self, dt_s: float, sensors: SensorFrame, cmd: ActuatorCommand) -> EstimatedState:
        p = self._plant
        if p is None:
            return EstimatedState(t_s=sensors.t_s, x_m=self._x, y_m=self._y, yaw_rad=self._yaw)
        driven = [abs(w.slip_ratio) for w in p.wheels if w.is_driven]
        slip = float(np.mean(driven)) if driven else 0.0
        return EstimatedState(
            t_s=p.t_s,
            x_m=p.x_m,
            y_m=p.y_m,
            yaw_rad=p.yaw_rad,
            vx_m_s=p.vx_body_m_s,
            vy_m_s=p.vy_body_m_s,
            yaw_rate_rad_s=p.yaw_rate_rad_s,
            slip_est=slip,
            covariance_xy_yaw=np.diag([1e-6, 1e-6, 1e-6]),
            nis=0.0,
        )
