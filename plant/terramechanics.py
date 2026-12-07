"""Simplified Bekker + Mohr-Coulomb + Janosi-Hanamoto wheel-soil terramechanics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from core.params import PA_PER_PSI
from environment.soil import LocalSoilProps


@dataclass(frozen=True)
class WheelInteractionResult:
    """Outputs of wheel-soil contact mechanics for one wheel at one timestep."""

    sinkage_m: float
    contact_length_m: float
    ground_pressure_psi: float
    slip_ratio: float
    tractive_force_n: float
    motion_resistance_n: float
    dF_domega: float = 0.0  # Local thrust-speed slope [N*s/rad] for semi-implicit stability


def compute_wheel_soil_interaction(
    normal_load_n: float,
    wheel_radius_m: float,
    wheel_width_m: float,
    min_contact_length_m: float,
    wheel_omega_rad_s: float,
    wheel_ground_speed_m_s: float,
    soil: LocalSoilProps,
    is_driven: bool,
    mud_mass_kg: float,
    cleat_traction_factor: float = 1.15,
) -> WheelInteractionResult:
    """Evaluate sinkage, ground pressure, compaction/bulldozing resistance, and thrust.

    1. Bekker pressure-sinkage (Wong 2008, Eq. 2.104):
         z0 = ( 3 * Fz / ((3 - n) * (kc + b * kphi) * sqrt(D)) ) ^ (2 / (2*n + 1))
    2. Contact length:
         l_c = max(l_min, sqrt(D * z0 - z0^2))
    3. Ground pressure:
         p = Fz / (b * l_c)
    4. Compaction resistance (work to compress soil to depth z0):
         Rc = (kc + b * kphi) * z0^(n + 1) / (n + 1)
       plus bulldozing resistance Rb in soft/cohesive soil and base rolling drag.
    5. Slip ratio:
         s = (omega * r - v_w) / max(|omega * r|, |v_w|, 0.04)
    6. Janosi-Hanamoto shear-slip thrust (driven wheels only):
         Fx = (A*c + Fz*tan(phi)) * [1 - (K / (|s|*lc)) * (1 - exp(-|s|*lc / K))] * sign(s)
       (with cleat lug factor degraded by mud accumulation on cleats).
    """
    fz = max(0.0, normal_load_n)
    if fz <= 1e-3:
        return WheelInteractionResult(0.0, min_contact_length_m, 0.0, 0.0, 0.0, 0.0)

    b = max(0.01, wheel_width_m)
    r = max(0.02, wheel_radius_m)
    d = 2.0 * r
    n = min(2.5, max(0.3, soil.n))

    k_eq = max(500.0, soil.k_c + b * soil.k_phi)
    denom = max(1e-3, (3.0 - n) * k_eq * math.sqrt(d))
    z_static = (3.0 * fz / denom) ** (2.0 / (2.0 * n + 1.0))

    # Longitudinal slip ratio with smooth velocity floor near zero speed
    v_wheel = wheel_omega_rad_s * r
    v_ref = max(abs(v_wheel), abs(wheel_ground_speed_m_s), 0.05)
    slip = float(max(-1.0, min(1.0, (v_wheel - wheel_ground_speed_m_s) / v_ref)))

    # Slip-sinkage amplifies sinkage when a wheel spins in loose or wet soil
    z0 = min(0.85 * r, z_static * (1.0 + 0.45 * abs(slip)))

    l_sink = math.sqrt(max(0.0, d * z0 - z0 * z0))
    l_c = max(min_contact_length_m, l_sink)
    contact_area = b * l_c
    pressure_psi = (fz / contact_area) / PA_PER_PSI

    # Compaction resistance R_c + deep-sinkage bulldozing R_b + internal tire/bearing hysteresis
    r_compaction = k_eq * (z0 ** (n + 1.0)) / (n + 1.0)
    # Bulldozing soil bow-wave activates once sinkage exceeds ~10 mm lug depth
    z_b = max(0.0, z0 - 0.010)
    phi = soil.friction_rad
    k_pc = (math.tan(math.pi / 4.0 + phi / 2.0)) ** 2
    r_bulldoze = b * (
        0.5 * soil.cohesion_pa * z_b * math.sqrt(k_pc)
        + 0.25 * soil.bulk_density_kg_m3 * 9.80665 * (z_b ** 2) * k_pc
    )
    # Avoid double-counting rolling_res_base and compaction resistance; keep 2% internal tire loss
    r_soil = max(fz * soil.rolling_res_base, r_compaction + r_bulldoze)
    r_internal = 0.02 * fz
    # Extra caster scrub/swivel resistance if non-driven small wheel sinks
    caster_penalty = 1.45 if (not is_driven and z0 > 0.012) else 1.0
    motion_res = (r_soil + r_internal) * caster_penalty

    if not is_driven:
        return WheelInteractionResult(
            sinkage_m=z0,
            contact_length_m=l_c,
            ground_pressure_psi=pressure_psi,
            slip_ratio=0.0,
            tractive_force_n=0.0,
            motion_resistance_n=motion_res,
        )

    # Mud clogging reduces cleat lug bite from cleat_traction_factor toward 0.85
    mud_frac = min(1.0, mud_mass_kg / 0.45)
    eff_cleat = cleat_traction_factor * (1.0 - 0.26 * mud_frac)

    # Mohr-Coulomb maximum gross thrust
    f_max = (contact_area * soil.cohesion_pa + fz * math.tan(phi)) * eff_cleat

    # Janosi-Hanamoto slip integration (smooth Taylor series when x = |s|*lc/K is tiny)
    s_abs = abs(slip)
    x = (s_abs * l_c) / max(1e-4, soil.shear_k_m)
    if x < 1e-4:
        jh_factor = 0.5 * x - (x * x) / 6.0
    else:
        jh_factor = 1.0 - (1.0 - math.exp(-x)) / x

    f_thrust = math.copysign(f_max * jh_factor, slip)
    # Local dF/domega for A-stable semi-implicit wheel integration at 200 Hz / 1 kHz
    dF_domega = f_max * (l_c * r) / (2.0 * max(1e-4, soil.shear_k_m) * v_ref) * math.exp(-0.5 * x)
    return WheelInteractionResult(
        sinkage_m=z0,
        contact_length_m=l_c,
        ground_pressure_psi=pressure_psi,
        slip_ratio=slip,
        tractive_force_n=f_thrust,
        motion_resistance_n=motion_res,
        dF_domega=dF_domega,
    )
