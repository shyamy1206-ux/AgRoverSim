"""H-bridge motor driver models: BTS7960 (side-paired) and L298N."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class DriverSpec:
    """Electrical and thermal limits for an H-bridge motor driver channel."""

    name: str
    v_drop_fixed_v: float      # Fixed bipolar V_CEsat drop (0 for MOSFET, ~2.2 V for L298N)
    r_on_ohm: float            # MOSFET Rds(on) path resistance
    current_limit_a: float     # Continuous/peak current cap per board
    deadband_pwm: float        # Minimum PWM duty below which H-bridge output is zero
    thermal_derate_c: float
    thermal_shutdown_c: float
    c_thermal_j_k: float
    r_thermal_k_w: float


BTS7960_SPEC = DriverSpec(
    name="bts7960",
    v_drop_fixed_v=0.0,
    r_on_ohm=0.016,
    current_limit_a=43.0,
    deadband_pwm=0.025,
    thermal_derate_c=125.0,
    thermal_shutdown_c=150.0,
    c_thermal_j_k=18.0,
    r_thermal_k_w=5.5,  # With small PCB heatsink inside IP65 box
)

L298N_SPEC = DriverSpec(
    name="l298n",
    v_drop_fixed_v=2.2,
    r_on_ohm=0.45,
    current_limit_a=2.2,  # Undersized for high-torque gear motors (Risk #5)
    deadband_pwm=0.06,
    thermal_derate_c=105.0,
    thermal_shutdown_c=130.0,
    c_thermal_j_k=12.0,
    r_thermal_k_w=8.0,
)


class MotorDriverModel:
    """Simulates one side-channel driver (driving 1 or 2 motors in parallel)."""

    def __init__(self, spec: DriverSpec, ambient_temp_c: float = 25.0) -> None:
        self.spec = spec
        self.junction_temp_c = float(ambient_temp_c)
        self.thermal_tripped = False
        self.last_current_a = 0.0

    def compute_output_voltage(self, pwm_cmd: float, v_bus_v: float, est_current_a: float) -> tuple[float, float | None]:
        """Compute motor terminal voltage [V] and current cap [A] given PWM in [-1, 1].

        Equation:
          V_out = sign(pwm) * max(0, |pwm| * V_bus - V_drop_fixed - |I| * R_on)
        Thermal shutdown trips when T_j >= thermal_shutdown_c and resets with 20 C hysteresis.
        """
        if self.junction_temp_c >= self.spec.thermal_shutdown_c:
            self.thermal_tripped = True
        elif self.junction_temp_c <= self.spec.thermal_shutdown_c - 20.0:
            self.thermal_tripped = False

        if self.thermal_tripped or abs(pwm_cmd) < self.spec.deadband_pwm:
            return 0.0, self.spec.current_limit_a

        # Linear thermal derating between thermal_derate_c and thermal_shutdown_c
        derate = 1.0
        if self.junction_temp_c > self.spec.thermal_derate_c:
            span = max(1.0, self.spec.thermal_shutdown_c - self.spec.thermal_derate_c)
            derate = max(0.25, 1.0 - 0.75 * (self.junction_temp_c - self.spec.thermal_derate_c) / span)

        eff_limit_a = self.spec.current_limit_a * derate
        duty = min(1.0, abs(pwm_cmd))
        v_raw = duty * v_bus_v - self.spec.v_drop_fixed_v - abs(est_current_a) * self.spec.r_on_ohm
        v_mag = max(0.0, v_raw)
        return math.copysign(v_mag, pwm_cmd), eff_limit_a

    def step_thermal(self, dt_s: float, total_channel_current_a: float, ambient_temp_c: float) -> float:
        """Update driver junction temperature from conduction losses."""
        self.last_current_a = abs(total_channel_current_a)
        p_loss = (
            self.spec.v_drop_fixed_v * self.last_current_a
            + (self.last_current_a ** 2) * self.spec.r_on_ohm
        )
        p_cool = (self.junction_temp_c - ambient_temp_c) / self.spec.r_thermal_k_w
        self.junction_temp_c += dt_s * (p_loss - p_cool) / self.spec.c_thermal_j_k
        return self.junction_temp_c


def create_motor_driver(driver_type: str, ambient_temp_c: float = 25.0) -> MotorDriverModel:
    """Factory for BTS7960 or L298N driver instances."""
    key = driver_type.lower()
    if key == "l298n":
        return MotorDriverModel(L298N_SPEC, ambient_temp_c=ambient_temp_c)
    return MotorDriverModel(BTS7960_SPEC, ambient_temp_c=ambient_temp_c)
