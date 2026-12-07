"""Vehicle plant dynamics and Bekker/Janosi-Hanamoto terramechanics."""

from plant.terramechanics import WheelInteractionResult, compute_wheel_soil_interaction
from plant.vehicle import RoverPlant

__all__ = [
    "WheelInteractionResult",
    "compute_wheel_soil_interaction",
    "RoverPlant",
]
