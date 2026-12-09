"""Shared data structures across plant, sensors, estimators, planners, and power."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np


class OperatingMode(str, Enum):
    """Mission operating mode."""

    PLANTING = "planting"
    MONITORING = "monitoring"


class MissionPhase(str, Enum):
    """Current guidance phase within a mission."""

    INIT = "init"
    ROW_FOLLOW = "row_follow"
    HEADLAND_TURN = "headland_turn"
    REACQUIRE_ROW = "reacquire_row"
    CHECKPOINT_PROBE = "checkpoint_probe"
    RETURN_HOME = "return_home"
    SAFE_STOP = "safe_stop"
    COMPLETE = "complete"


class DriveTopology(str, Enum):
    """Vehicle drivetrain architecture."""

    SKID_STEER_4WD = "skid_steer_4wd"
    DIFF_DRIVE_CASTER_2WD = "diff_drive_caster_2wd"


class StackType(str, Enum):
    """Hot-swappable autonomy stack identifiers."""

    STACK_A_LEAN = "stack_a"
    STACK_B_EKF = "stack_b"
    STACK_C_MPC = "stack_c"
    ORACLE_REF = "oracle"
    RTK_REF = "rtk_ref"
    OPEN_LOOP = "open_loop"


class SupervisorState(str, Enum):
    """Supervisor health/intervention status."""

    NOMINAL = "nominal"
    DEGRADED = "degraded"
    RECOVERY = "recovery"
    STOPPED = "stopped"
    ABORTED = "aborted"
    BROWNOUT_RESET = "brownout_reset"


class SeedOutcome(str, Enum):
    """Outcome of a single seed drop event."""

    GOOD = "good"
    DOUBLE = "double"
    MISS = "miss"


@dataclass
class WheelState:
    """Per-wheel physical state at a simulation tick."""

    name: str
    is_driven: bool = True
    omega_rad_s: float = 0.0
    ground_speed_m_s: float = 0.0
    slip_ratio: float = 0.0
    normal_load_n: float = 0.0
    sinkage_m: float = 0.0
    contact_length_m: float = 0.036
    ground_pressure_psi: float = 0.0
    tractive_force_n: float = 0.0
    motion_resistance_n: float = 0.0
    mud_mass_kg: float = 0.0
    motor_current_a: float = 0.0
    motor_temp_c: float = 25.0


@dataclass
class PlantState:
    """Full true physical state of the rover."""

    t_s: float = 0.0
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0
    vx_body_m_s: float = 0.0
    vy_body_m_s: float = 0.0
    yaw_rate_rad_s: float = 0.0
    z_m: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    ax_body_m_s2: float = 0.0
    ay_body_m_s2: float = 0.0
    az_body_m_s2: float = 9.81
    total_mass_kg: float = 18.0
    seed_mass_kg: float = 2.0
    cg_x_m: float = 0.0
    cg_y_m: float = 0.0
    cg_z_m: float = 0.22
    tine_draft_n: float = 0.0
    tine_deployed: bool = True
    static_max_pressure_psi: float = 0.0
    dynamic_max_pressure_psi: float = 0.0
    rollover_margin: float = 1.0
    is_bogged: bool = False
    is_tipped: bool = False
    wheels: list[WheelState] = field(default_factory=list)


@dataclass
class ActuatorCommand:
    """Low-level commands sent from controller to actuators."""

    pwm_left: float = 0.0     # [-1.0, 1.0]
    pwm_right: float = 0.0    # [-1.0, 1.0]
    stepper_rate_hz: float = 0.0  # steps/s for metering wheel
    tine_deployed: bool = False
    tine_depth_m: float = 0.03
    park_requested: bool = False


@dataclass
class PowerState:
    """Electrical, battery, solar, and enclosure thermal state."""

    soc: float = 1.0
    v_ocv_v: float = 13.35
    v_batt_v: float = 13.30
    v_5v_rail_v: float = 5.05
    i_total_a: float = 0.5
    i_motors_a: float = 0.0
    i_compute_a: float = 0.4
    i_seeder_a: float = 0.0
    p_load_w: float = 6.5
    p_solar_w: float = 0.0
    energy_used_wh: float = 0.0
    energy_solar_wh: float = 0.0
    batt_temp_c: float = 25.0
    enclosure_temp_c: float = 28.0
    pi_cpu_temp_c: float = 42.0
    driver_left_temp_c: float = 28.0
    driver_right_temp_c: float = 28.0
    bms_cutoff: bool = False
    pi_brownout: bool = False
    pi_throttled: bool = False
    driver_thermal_shutdown: bool = False


@dataclass
class SensorFrame:
    """Bundle of timestamped, noisy, delayed sensor measurements."""

    t_s: float = 0.0
    # Encoders (100 Hz)
    enc_valid: bool = False
    enc_ticks_left: int = 0
    enc_ticks_right: int = 0
    enc_vel_left_m_s: float = 0.0
    enc_vel_right_m_s: float = 0.0
    # IMU (100-200 Hz)
    imu_valid: bool = False
    gyro_rad_s: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accel_m_s2: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 9.81]))
    mag_yaw_rad: Optional[float] = None
    mag_disturbed: bool = False
    # GNSS (1-5 Hz)
    gnss_valid: bool = False
    gnss_x_m: float = 0.0
    gnss_y_m: float = 0.0
    gnss_hdop: float = 1.2
    # Ultrasonic / IR / Whisker (10-20 Hz)
    range_valid: bool = False
    row_offset_range_m: Optional[float] = None
    range_left_m: Optional[float] = None
    range_right_m: Optional[float] = None
    obstacle_ahead_m: Optional[float] = None
    # Camera (10 Hz, delayed)
    cam_valid: bool = False
    cam_row_offset_m: Optional[float] = None
    cam_heading_err_rad: Optional[float] = None
    cam_confidence: float = 0.0
    cam_wrong_row: bool = False
    cam_ndvi: Optional[float] = None
    cam_crop_severity: str = "HEALTHY"
    cam_crop_cause: str = "NONE"
    # Soil & Temperature probes (1-2 Hz)
    soil_probe_valid: bool = False
    measured_moisture: float = 0.0
    measured_soil_temp_c: float = 25.0
    # Current & Seed drop diagnostics (add-ons)
    motor_current_left_a: Optional[float] = None
    motor_current_right_a: Optional[float] = None
    drop_pulse_count: int = 0
    stallguard_jam: bool = False


@dataclass
class EstimatedState:
    """Output of a StateEstimator consumed by Planner and Controller."""

    t_s: float = 0.0
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0
    vx_m_s: float = 0.0
    vy_m_s: float = 0.0
    yaw_rate_rad_s: float = 0.0
    slip_est: float = 0.0
    gyro_bias_z: float = 0.0
    covariance_xy_yaw: np.ndarray = field(default_factory=lambda: np.eye(3) * 0.01)
    nis: float = 0.0
    nees: float = 0.0
    healthy: bool = True


@dataclass
class GuidanceSetpoint:
    """Output of MissionPlanner consumed by Controller and Seeder."""

    phase: MissionPhase = MissionPhase.ROW_FOLLOW
    target_row_idx: int = 0
    target_speed_m_s: float = 0.45
    target_yaw_rad: float = 0.0
    cross_track_err_m: float = 0.0
    curvature_1_m: float = 0.0
    seeding_enabled: bool = False
    tine_deployed: bool = False
    lookahead_x_m: float = 0.0
    lookahead_y_m: float = 0.0
    mission_complete: bool = False


@dataclass
class SeedDropEvent:
    """Record of one physical seed placement on the plot."""

    t_s: float
    x_m: float
    y_m: float
    row_idx: int
    along_track_m: float
    outcome: SeedOutcome
    depth_m: float
    covered: bool
    spacing_from_prev_m: Optional[float] = None


@dataclass
class CropHealthAlert:
    """Detected unhealthy or stressed crop zone during standing-crop monitoring."""

    t_s: float
    x_m: float
    y_m: float
    row_idx: int
    ndvi: Optional[float]
    soil_moisture: Optional[float]
    severity: str       # "MILD" or "SEVERE"
    cause: str


@dataclass
class SupervisorReport:
    """Health & intervention output from the Supervisor."""

    state: SupervisorState = SupervisorState.NOMINAL
    speed_scale: float = 1.0
    force_stop: bool = False
    recovery_action: Optional[str] = None
    active_flags: list[str] = field(default_factory=list)
    intervention_required: bool = False
