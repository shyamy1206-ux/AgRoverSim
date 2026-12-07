"""Hot-swappable interfaces for estimators, planners, controllers, and stacks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from core.types import (
    ActuatorCommand,
    EstimatedState,
    GuidanceSetpoint,
    PowerState,
    SensorFrame,
    SupervisorReport,
)


class StateEstimator(ABC):
    """Estimates rover pose, velocity, slip, and uncertainty covariance."""

    @abstractmethod
    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        """Reset estimator state to initial pose."""

    @abstractmethod
    def step(self, dt_s: float, sensors: SensorFrame, cmd: ActuatorCommand) -> EstimatedState:
        """Advance estimator by dt_s using latest sensor frame and control command."""


class MissionPlanner(ABC):
    """Generates row-following, headland turn, and checkpoint setpoints."""

    @abstractmethod
    def reset(self) -> None:
        """Reset mission progress to pass 0."""

    @abstractmethod
    def step(
        self,
        dt_s: float,
        est: EstimatedState,
        sensors: SensorFrame,
    ) -> GuidanceSetpoint:
        """Compute current guidance setpoint."""


class Controller(ABC):
    """Converts guidance setpoint and estimated state into actuator commands."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal integrators and solver warm-starts."""

    @abstractmethod
    def step(
        self,
        dt_s: float,
        est: EstimatedState,
        setpoint: GuidanceSetpoint,
        sensors: SensorFrame,
    ) -> ActuatorCommand:
        """Compute wheel PWM and seeder command."""


class AutonomyStack(ABC):
    """Unified wrapper representing Stack A, B, C, Oracle, or RTK Reference."""

    name: str
    estimator: StateEstimator
    planner: MissionPlanner
    controller: Controller

    @abstractmethod
    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        """Reset all stack components."""

    @abstractmethod
    def step(
        self,
        dt_s: float,
        sensors: SensorFrame,
        power: PowerState,
        supervisor: SupervisorReport,
    ) -> tuple[EstimatedState, GuidanceSetpoint, ActuatorCommand, float]:
        """Run one autonomy cycle and return (est, setpoint, cmd, compute_time_s)."""
