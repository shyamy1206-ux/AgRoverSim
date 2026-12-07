"""Unified sensor suite aggregating all active sensors for a build/scenario."""

from __future__ import annotations

import numpy as np
from configs.loader import SimConfig
from core.rng import SeedManager
from core.types import PlantState, PowerState, SensorFrame
from environment.world import Environment
from sensors.camera import CameraRowSensor
from sensors.encoders import WheelEncoderSensor
from sensors.gnss import GNSSSensor
from sensors.imu import IMUSensor
from sensors.range_sensors import RangeSensorArray
from sensors.soil_probe import SoilProbeSensor


class SensorSuite:
    """Produces timestamped, noisy, delayed SensorFrames at realistic multi-rate cadences."""

    def __init__(self, cfg: SimConfig, seed_mgr: SeedManager) -> None:
        b = cfg.build
        self.encoders = WheelEncoderSensor(
            rng=seed_mgr.stream("sensor_enc"),
            wheel_radius_m=float(b["wheel_radius_m"]),
        )
        self.imu = IMUSensor(
            rng=seed_mgr.stream("sensor_imu"),
            imu_type=str(b.get("imu_type", "icm20948")),
        )
        if cfg.stack_id.lower() == "rtk_ref" and b.get("has_gnss", True):
            gnss_type = "rtk_ref"
        else:
            gnss_type = str(b.get("gnss_type", "neo_m8n")) if b.get("has_gnss", True) else "none"
        self.gnss = GNSSSensor(
            rng=seed_mgr.stream("sensor_gnss"),
            gnss_type=gnss_type,
        )
        self.range_arr = RangeSensorArray(
            rng=seed_mgr.stream("sensor_range"),
            sensor_type=str(b.get("range_sensor_type", "ultrasonic")),
        )
        cam_type = str(b.get("camera_type", "none")) if b.get("has_onboard_vision", False) else "none"
        self.camera = CameraRowSensor(
            rng=seed_mgr.stream("sensor_cam"),
            camera_type=cam_type,
            compute_board=str(b.get("compute_board", "pi4")),
        )
        self.soil_probe = SoilProbeSensor(rng=seed_mgr.stream("sensor_soil"))
        self.has_current_sense = bool(b.get("has_current_sense", False))

    def step(
        self,
        plant: PlantState,
        power: PowerState,
        env: Environment,
        target_row_idx: int = 0,
        drop_pulse_count: int = 0,
        stallguard_jam: bool = False,
    ) -> SensorFrame:
        """Sample all sensors due at `plant.t_s` and bundle into one SensorFrame."""
        enc_ok, tl, tr, vl, vr = self.encoders.sample(plant)
        imu_ok, gyro, accel, mag_yaw, mag_dist = self.imu.sample(
            plant, power, env.weather.ambient_temp_c
        )
        gnss_ok, gx, gy, hdop = self.gnss.sample(plant, env)
        rng_ok, r_off, r_l, r_r = self.range_arr.sample(plant, env, target_row_idx)
        cam_ok, c_off, c_hdg, c_conf, c_wrong = self.camera.sample(plant, env, target_row_idx)
        soil_ok, m_moist, m_temp = self.soil_probe.sample(plant, env)

        i_left = None
        i_right = None
        if self.has_current_sense and plant.wheels:
            i_left = sum(w.motor_current_a for w in plant.wheels if w.name.endswith("L"))
            i_right = sum(w.motor_current_a for w in plant.wheels if w.name.endswith("R"))

        return SensorFrame(
            t_s=plant.t_s,
            enc_valid=enc_ok,
            enc_ticks_left=tl,
            enc_ticks_right=tr,
            enc_vel_left_m_s=vl,
            enc_vel_right_m_s=vr,
            imu_valid=imu_ok,
            gyro_rad_s=gyro,
            accel_m_s2=accel,
            mag_yaw_rad=mag_yaw,
            mag_disturbed=mag_dist,
            gnss_valid=gnss_ok,
            gnss_x_m=gx,
            gnss_y_m=gy,
            gnss_hdop=hdop,
            range_valid=rng_ok,
            row_offset_range_m=r_off,
            range_left_m=r_l,
            range_right_m=r_r,
            cam_valid=cam_ok,
            cam_row_offset_m=c_off,
            cam_heading_err_rad=c_hdg,
            cam_confidence=c_conf,
            cam_wrong_row=c_wrong,
            soil_probe_valid=soil_ok,
            measured_moisture=m_moist,
            measured_soil_temp_c=m_temp,
            motor_current_left_a=i_left,
            motor_current_right_a=i_right,
            drop_pulse_count=drop_pulse_count,
            stallguard_jam=stallguard_jam,
        )
