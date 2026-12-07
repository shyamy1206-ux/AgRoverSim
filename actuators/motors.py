"""Brushed DC planetary/spur gear motor electrical, mechanical, and thermal model."""

from __future__ import annotations

from dataclasses import dataclass
import math


COPPER_TEMP_COEFF_PER_K: float = 0.00393
REF_TEMP_C: float = 25.0


@dataclass
class MotorParams:
    """Electro-mechanical and thermal parameters of one DC gear motor."""

    r_armature_25c_ohm: float = 1.45
    l_armature_h: float = 0.0018
    k_t_nm_a: float = 0.024
    k_e_v_s_rad: float = 0.024
    gear_ratio: float = 64.0
    gear_efficiency: float = 0.78
    no_load_friction_nm: float = 0.08  # Output shaft coulomb + seal friction [N*m]
    viscous_damping_nm_s_rad: float = 0.015
    c_thermal_j_k: float = 85.0
    r_thermal_k_w: float = 3.2


class DCGearMotor:
    """Simulates a single brushed DC gear motor at 1 kHz / 200 Hz."""

    def __init__(self, params: MotorParams | None = None, ambient_temp_c: float = 25.0) -> None:
        self.p = params or MotorParams()
        self.winding_temp_c = float(ambient_temp_c)
        self.current_a = 0.0
        self.output_torque_nm = 0.0

    def effective_resistance_ohm(self) -> float:
        """Copper winding resistance rises linearly with temperature: R(T) = R0*(1 + alpha*(T-25))."""
        return self.p.r_armature_25c_ohm * (
            1.0 + COPPER_TEMP_COEFF_PER_K * (self.winding_temp_c - REF_TEMP_C)
        )

    def step(
        self,
        dt_s: float,
        v_applied_v: float,
        wheel_omega_rad_s: float,
        ambient_temp_c: float,
        current_cap_a: float | None = None,
    ) -> tuple[float, float]:
        """Compute output wheel torque [N*m] and drawn current [A], updating winding temp.

        Equations:
          omega_m = G * omega_wheel
          E_emf   = K_e * omega_m
          I_ss    = (V_applied - E_emf) / R(T)   (with inductive lag alpha = dt / (dt + L/R))
          tau_out = eta_g * G * K_t * I - tau_fric * sign(omega_w) - b * omega_w
        """
        omega_motor = self.p.gear_ratio * wheel_omega_rad_s
        e_emf = self.p.k_e_v_s_rad * omega_motor
        r_eff = self.effective_resistance_ohm()

        # Backward-Euler RL filter keeps 1 kHz / 200 Hz steps unconditionally stable
        tau_elec = self.p.l_armature_h / max(1e-3, r_eff)
        alpha = dt_s / (dt_s + tau_elec)
        i_target = (v_applied_v - e_emf) / r_eff
        self.current_a = (1.0 - alpha) * self.current_a + alpha * i_target

        if current_cap_a is not None:
            self.current_a = max(-current_cap_a, min(current_cap_a, self.current_a))

        tau_motor = self.p.k_t_nm_a * self.current_a
        # Gearbox losses + seal/brush friction
        friction = (
            self.p.no_load_friction_nm * math.tanh(wheel_omega_rad_s * 10.0)
            + self.p.viscous_damping_nm_s_rad * wheel_omega_rad_s
        )
        self.output_torque_nm = self.p.gear_efficiency * self.p.gear_ratio * tau_motor - friction

        # Lumped winding thermal balance: C_th * dT/dt = I^2 * R(T) - (T - T_amb) / R_th
        p_copper = (self.current_a ** 2) * r_eff
        p_cool = (self.winding_temp_c - ambient_temp_c) / self.p.r_thermal_k_w
        self.winding_temp_c += dt_s * (p_copper - p_cool) / self.p.c_thermal_j_k

        return self.output_torque_nm, self.current_a
