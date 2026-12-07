"""Section 8 fault-injection engine for deterministic sensor, actuator, and environmental failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class FaultSpec:
    """Scheduled or permanent fault injection specification."""

    fault_id: str
    start_s: float = 20.0
    duration_s: float | None = 15.0  # None means permanent once activated
    severity: float = 1.0            # Fault-specific magnitude (e.g., bias rad/s, mud kg, mm/hr)
    description: str = ""


@dataclass(frozen=True)
class FaultEvent:
    """Timestamped log record of fault activation/clearing during a run."""

    t_s: float
    fault_id: str
    active: bool
    detail: str


FAULT_CATALOGUE: dict[str, str] = {
    "gnss_outage": "Complete GNSS receiver signal blackout (canopy/jamming/cable fault)",
    "camera_glare_blur": "Severe camera glare/dust/motion blur reducing row detection probability",
    "range_dropout": "Ultrasonic/IR row-offset sensor mud/clod occlusion dropout",
    "encoder_dropout": "Wheel encoder pulse loss / open wire",
    "imu_dropout": "IMU SPI/I2C dropout stopping gyro/accel/mag frames",
    "imu_bias_jump": "Step jump in Z-axis gyro bias [severity=delta_rad_s, default 0.03]",
    "bno055_cal_loss": "BNO055 internal magnetometer calibration loss (+25 deg jump)",
    "soil_probe_dropout": "Soil moisture/temperature probe readout loss",
    "seeder_jam": "Seed metering wheel mechanical jam (triggers StallGuard if wired)",
    "mud_buildup": "Sudden sticky clay buildup on wheels [severity=extra_kg_per_wheel]",
    "dust_storm": "Heavy airborne dust spike degrading optics & solar output [severity=dust_0_1]",
    "rain_squall": "Sudden mid-run rain infiltration [severity=rain_mm_hr]",
    "driver_thermal_derate": "H-bridge thermal runaway near cutoff [severity=temp_rise_C]",
}


def _toggle_bool_attr(obj: Any, attr: str, active: bool) -> None:
    if obj is not None and hasattr(obj, attr):
        setattr(obj, attr, bool(active))


class FaultInjector:
    """Deterministic time-windowed fault injector matching runner.run(fault_injector=...)."""

    def __init__(self, specs: list[FaultSpec] | None = None) -> None:
        self.specs: list[FaultSpec] = list(specs or [])
        self._active: dict[int, bool] = {}
        self._fired_once: set[int] = set()
        self._saved_state: dict[int, dict[str, Any]] = {}
        self.events: list[FaultEvent] = []

        self._toggle_map: dict[str, tuple[str, str]] = {
            "gnss_outage": ("sensors.gnss", "fault_outage"),
            "camera_glare_blur": ("sensors.camera", "fault_glare_or_blur"),
            "range_dropout": ("sensors.range_arr", "fault_dropout"),
            "encoder_dropout": ("sensors.encoders", "fault_dropout"),
            "imu_dropout": ("sensors.imu", "fault_dropout"),
            "bno055_cal_loss": ("sensors.imu", "bno_cal_lost"),
            "soil_probe_dropout": ("sensors.soil_probe", "fault_dropout"),
        }

    def reset(self) -> None:
        self._active.clear()
        self._fired_once.clear()
        self._saved_state.clear()
        self.events.clear()

    @staticmethod
    def _resolve_target(root_map: dict[str, Any], path: str) -> Any:
        parts = path.split(".")
        obj = root_map[parts[0]]
        for p in parts[1:]:
            obj = getattr(obj, p, None)
            if obj is None:
                return None
        return obj

    def _set_fault(
        self,
        idx: int,
        spec: FaultSpec,
        active: bool,
        t_s: float,
        plant: Any,
        sensors: Any,
        seeder: Any,
        env: Any,
    ) -> None:
        fid = spec.fault_id
        roots = {"plant": plant, "sensors": sensors, "seeder": seeder, "env": env}

        if fid in self._toggle_map:
            obj_path, attr = self._toggle_map[fid]
            _toggle_bool_attr(self._resolve_target(roots, obj_path), attr, active)
        elif fid == "seeder_jam":
            if active:
                seeder.jammed = True
            else:
                seeder.clear_jam()
        elif fid == "imu_bias_jump":
            if active and idx not in self._fired_once:
                delta = 0.03 * spec.severity
                sensors.imu.inject_bias_jump(delta_rad_s=delta)
                self._fired_once.add(idx)
        elif fid == "mud_buildup":
            if active and idx not in self._fired_once:
                extra = max(0.2, 0.8 * spec.severity)
                plant.mud_mass_kg = [m + extra for m in plant.mud_mass_kg]
                self._fired_once.add(idx)
            elif not active and idx in self._fired_once:
                plant.mud_mass_kg = [0.0 for _ in plant.mud_mass_kg]
        elif fid == "dust_storm":
            if active:
                self._saved_state.setdefault(idx, {})["dust"] = float(env.weather.dust_index)
                env.weather.dust_index = min(1.0, max(float(env.weather.dust_index), 0.90 * spec.severity))
            elif idx in self._saved_state:
                env.weather.dust_index = float(self._saved_state[idx]["dust"])
        elif fid == "rain_squall":
            if active:
                if idx not in self._saved_state:
                    self._saved_state[idx] = {
                        "rain_start_s": float(env.weather.rain_start_s),
                        "rain_rate_mm_hr": float(env.weather.rain_rate_mm_hr),
                    }
                env.weather.rain_start_s = min(t_s, float(spec.start_s))
                env.weather.rain_rate_mm_hr = max(5.0, 22.0 * spec.severity)
            elif idx in self._saved_state:
                env.weather.rain_start_s = float(self._saved_state[idx]["rain_start_s"])
                env.weather.rain_rate_mm_hr = float(self._saved_state[idx]["rain_rate_mm_hr"])
        elif fid == "driver_thermal_derate":
            if active and idx not in self._fired_once:
                rise = 95.0 * spec.severity
                plant.driver_left.junction_temp_c += rise
                plant.driver_right.junction_temp_c += rise
                self._fired_once.add(idx)
        else:
            raise KeyError(f"Unknown fault_id '{fid}'. Valid catalogue keys: {sorted(FAULT_CATALOGUE)}")

        self.events.append(
            FaultEvent(
                t_s=float(t_s),
                fault_id=fid,
                active=active,
                detail=spec.description or FAULT_CATALOGUE.get(fid, fid),
            )
        )

    def apply(self, t_s: float, plant: Any, sensors: Any, seeder: Any, env: Any) -> None:
        """Apply scheduled fault transitions at simulation timestamp `t_s`."""
        for idx, spec in enumerate(self.specs):
            end_s = float("inf") if spec.duration_s is None else (spec.start_s + spec.duration_s)
            should_be_active = spec.start_s <= t_s < end_s
            was_active = self._active.get(idx, False)
            if should_be_active != was_active:
                self._active[idx] = should_be_active
                self._set_fault(idx, spec, should_be_active, t_s, plant, sensors, seeder, env)


def build_fault_injector(fault_id: str, start_s: float = 20.0, duration_s: float | None = 15.0, severity: float = 1.0) -> FaultInjector:
    """Convenience factory for single-fault benchmark & FMEA runs."""
    return FaultInjector([FaultSpec(fault_id=fault_id, start_s=start_s, duration_s=duration_s, severity=severity)])
