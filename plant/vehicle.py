"""1 kHz / 200 Hz planar + pitch/roll rover rigid-body dynamics with terramechanics."""

from __future__ import annotations

import math
import numpy as np
from actuators.motor_drivers import MotorDriverModel, create_motor_driver
from actuators.motors import DCGearMotor, MotorParams
from actuators.seeder_actuator import SeederActuator
from configs.loader import SimConfig
from core.params import GRAVITY_M_S2, PA_PER_PSI
from core.types import ActuatorCommand, DriveTopology, PlantState, PowerState, WheelState
from environment.world import Environment
from plant.terramechanics import compute_wheel_soil_interaction
from power.power_bus import PowerSystem


class RoverPlant:
    """High-rate physical plant integrating vehicle body, wheels, motors, drivers, and power."""

    def __init__(self, cfg: SimConfig, initial_x: float = 1.5, initial_y: float = 1.0, initial_yaw: float = 0.0) -> None:
        self.cfg = cfg
        b = cfg.build
        self.topology = DriveTopology(b["drive_topology"])
        self.base_mass_kg = float(b["base_mass_kg"])
        self.seed_mass_kg = float(cfg.scenario.get("initial_seed_kg", 2.0))
        self.track_width_m = float(b["track_width_m"])
        self.wheelbase_m = float(b["wheelbase_m"])
        self.wheel_radius_m = float(b["wheel_radius_m"])
        self.wheel_width_m = float(b["wheel_width_m"])
        self.min_contact_length_m = float(b["min_contact_length_m"])
        self.cg_height_m = float(b["cg_height_m"])
        self.caster_width_m = float(b.get("caster_width_m", 0.025))
        self.caster_radius_m = float(b.get("caster_radius_m", 0.040))
        self.caster_min_contact_m = float(b.get("caster_min_contact_m", 0.015))
        self.eff_track_mult = float(b.get("effective_track_multiplier", 1.35))
        self.wheel_inertia_kg_m2 = 0.022

        # Pose & body-frame velocities
        self.t_s = 0.0
        self.x_m = float(initial_x)
        self.y_m = float(initial_y)
        self.yaw_rad = float(initial_yaw)
        self.vx_b = 0.0
        self.vy_b = 0.0
        self.yaw_rate = 0.0
        self.ax_b = 0.0
        self.ay_b = 0.0

        # Wheel coordinates in body frame: (x_b, y_b)
        half_l = 0.5 * self.wheelbase_m
        half_w = 0.5 * self.track_width_m
        self._wheel_offsets = [
            ("FL", +half_l, +half_w),
            ("FR", +half_l, -half_w),
            ("RL", -half_l, +half_w),
            ("RR", -half_l, -half_w),
        ]
        if self.topology == DriveTopology.SKID_STEER_4WD:
            self._wheel_driven = [True, True, True, True]
        else:
            # 2WD with passive front casters/skids (Lean option b)
            self._wheel_driven = [False, False, True, True]

        self.wheel_omegas = [0.0, 0.0, 0.0, 0.0]
        self.mud_mass_kg = [0.0, 0.0, 0.0, 0.0]
        self.bogged_timer_s = 0.0
        self.tip_timer_s = 0.0
        self.is_tipped = False

        # Motors and side-paired drivers (left channel = FL+RL, right channel = FR+RR)
        amb_c = 25.0
        m_params = MotorParams()
        self.motors: list[DCGearMotor | None] = [
            DCGearMotor(m_params, amb_c) if driven else None for driven in self._wheel_driven
        ]
        driver_type = str(b.get("motor_driver", "bts7960"))
        self.driver_left: MotorDriverModel = create_motor_driver(driver_type, amb_c)
        self.driver_right: MotorDriverModel = create_motor_driver(driver_type, amb_c)

        self.seeder_act = SeederActuator(
            tine_depth_m=float(cfg.seed_spec.get("target_depth_m", 0.03))
        )
        self.power_sys = PowerSystem(
            capacity_ah=float(b["battery_capacity_ah"]),
            compute_board=str(b["compute_board"]),
            solar_watts=float(b.get("solar_watts", 0.0)),
            solar_controller=str(b.get("solar_controller", "mppt")),
            ip_rating=int(b.get("ip_rating", 65)),
            ambient_temp_c=amb_c,
            has_camera=(str(b.get("camera_type", "none")) != "none"),
            has_gnss=bool(b.get("has_gnss", True)),
        )

        self.last_power = PowerState()
        self.last_state = PlantState(
            x_m=self.x_m,
            y_m=self.y_m,
            yaw_rad=self.yaw_rad,
            total_mass_kg=self.base_mass_kg + self.seed_mass_kg,
            seed_mass_kg=self.seed_mass_kg,
        )

    def _wheel_world_pos(self, x_b: float, y_b: float) -> tuple[float, float]:
        c = math.cos(self.yaw_rad)
        s = math.sin(self.yaw_rad)
        return self.x_m + c * x_b - s * y_b, self.y_m + s * x_b + c * y_b

    def consume_seed_mass(self, delta_kg: float) -> None:
        """Reduce hopper seed payload mass as seeds are dropped."""
        self.seed_mass_kg = max(0.0, self.seed_mass_kg - max(0.0, delta_kg))

    def step(
        self,
        dt_s: float,
        cmd: ActuatorCommand,
        env: Environment,
    ) -> tuple[PlantState, PowerState]:
        """Advance physical plant, terramechanics, actuators, and power by dt_s."""
        self.t_s += dt_s
        env.step(self.t_s, dt_s)

        total_mass = self.base_mass_kg + self.seed_mass_kg + sum(self.mud_mass_kg)
        # Seed hopper sits slightly behind center (-0.06 m), shifts forward/neutral as emptied
        cg_x = -0.05 * (self.seed_mass_kg / 2.0)
        cg_z = self.cg_height_m + 0.02 * (self.seed_mass_kg / 2.0)

        # 1. Terrain heights at the 4 wheels give pitch and roll
        c_yaw = math.cos(self.yaw_rad)
        s_yaw = math.sin(self.yaw_rad)
        wheel_world = [self._wheel_world_pos(xb, yb) for _, xb, yb in self._wheel_offsets]
        z_wheels = [env.height_at(wx, wy) for wx, wy in wheel_world]
        z_front = 0.5 * (z_wheels[0] + z_wheels[1])
        z_rear = 0.5 * (z_wheels[2] + z_wheels[3])
        z_left = 0.5 * (z_wheels[0] + z_wheels[2])
        z_right = 0.5 * (z_wheels[1] + z_wheels[3])

        pitch_rad = math.atan2(z_front - z_rear, self.wheelbase_m)
        roll_rad = math.atan2(z_left - z_right, self.track_width_m)
        z_center = 0.25 * sum(z_wheels)

        # Gravity components in body frame (pitch > 0 = nose up, roll > 0 = left up)
        f_grav_x = -total_mass * GRAVITY_M_S2 * math.sin(pitch_rad)
        f_grav_y = -total_mass * GRAVITY_M_S2 * math.sin(roll_rad)
        f_grav_z = total_mass * GRAVITY_M_S2 * math.cos(pitch_rad) * math.cos(roll_rad)

        # 2. Tine draft force (rear-mounted at x_b = -0.24 m)
        tine_wx, tine_wy = self._wheel_world_pos(-0.24, 0.0)
        tine_soil = env.soil_at(tine_wx, tine_wy)
        rock_hit = cmd.tine_deployed and env.terrain.is_rock_hit(tine_wx, tine_wy)
        f_tine = self.seeder_act.compute_draft_force_n(
            soil=tine_soil,
            tine_deployed=cmd.tine_deployed,
            tine_depth_m=cmd.tine_depth_m,
            speed_m_s=self.vx_b,
            rock_hit=rock_hit,
        )

        # 3. Quasi-static + dynamic normal load per wheel (load transfer + bump shock)
        base_fz = 0.25 * f_grav_z
        # Longitudinal transfer from accel, slope, and tine pitch moment
        d_fz_long = (
            total_mass * (self.ax_b + GRAVITY_M_S2 * math.sin(pitch_rad)) * cg_z
            + abs(f_tine) * 0.12
        ) / (2.0 * self.wheelbase_m)
        # Lateral transfer from centrifugal force + side slope
        d_fz_lat = (
            total_mass * (self.vx_b * self.yaw_rate + GRAVITY_M_S2 * math.sin(roll_rad)) * cg_z
        ) / (2.0 * self.track_width_m)

        # Dynamic vertical bump factor from speed & micro-terrain height variance
        z_spread = max(z_wheels) - min(z_wheels)
        bump_factor = 1.0 + min(0.65, 1.5 * abs(self.vx_b) * (z_spread / 0.05))

        fz_list = [
            max(0.0, (base_fz - d_fz_long - d_fz_lat) * bump_factor),  # FL
            max(0.0, (base_fz - d_fz_long + d_fz_lat) * bump_factor),  # FR
            max(0.0, (base_fz + d_fz_long - d_fz_lat) * bump_factor),  # RL
            max(0.0, (base_fz + d_fz_long + d_fz_lat) * bump_factor),  # RR
        ]
        static_fz_per_wheel = 0.25 * total_mass * GRAVITY_M_S2

        # Stability / rollover check (instantaneous angle limit or sustained wheel lift-off >= 0.35 s)
        min_fz = min(fz_list)
        rollover_margin = min_fz / max(1.0, base_fz)
        if rollover_margin <= 0.02:
            self.tip_timer_s += dt_s
        else:
            self.tip_timer_s = max(0.0, self.tip_timer_s - dt_s)

        if abs(roll_rad) > math.radians(35.0) or abs(pitch_rad) > math.radians(38.0) or self.tip_timer_s >= 0.35:
            self.is_tipped = True

        # 4. Motor drivers & bus voltage
        v_bus = 0.0 if self.last_power.bms_cutoff else max(0.0, self.last_power.v_batt_v or 13.2)
        est_i_left = sum(
            self.motors[i].current_a for i in (0, 2) if self.motors[i] is not None
        )
        est_i_right = sum(
            self.motors[i].current_a for i in (1, 3) if self.motors[i] is not None
        )
        v_left, i_lim_left = self.driver_left.compute_output_voltage(cmd.pwm_left, v_bus, est_i_left)
        v_right, i_lim_right = self.driver_right.compute_output_voltage(cmd.pwm_right, v_bus, est_i_right)

        # 5. Per-wheel terramechanics + motor torque balance
        amb_c = env.weather.ambient_temp_c
        total_fx = 0.0
        total_resist = 0.0
        yaw_torque = 0.0
        wheel_states: list[WheelState] = []
        i_left_total = 0.0
        i_right_total = 0.0
        max_dyn_psi = 0.0
        max_stat_psi = 0.0

        for idx, (name, xb, yb) in enumerate(self._wheel_offsets):
            driven = self._wheel_driven[idx]
            wx, wy = wheel_world[idx]
            soil = env.soil_at(wx, wy)
            w_r = self.wheel_radius_m if driven else self.caster_radius_m
            w_b = self.wheel_width_m if driven else self.caster_width_m
            w_lmin = self.min_contact_length_m if driven else self.caster_min_contact_m

            # Wheel longitudinal ground speed includes yaw rate contribution (-yb * yaw_rate)
            v_w_ground = self.vx_b - yb * self.yaw_rate

            # Mud buildup in sticky soil (slowly sheds on dry/firm soil)
            if abs(v_w_ground) > 0.03:
                if soil.stickiness > 0.45:
                    self.mud_mass_kg[idx] = min(0.45, self.mud_mass_kg[idx] + 0.015 * soil.stickiness * dt_s)
                else:
                    self.mud_mass_kg[idx] = max(0.0, self.mud_mass_kg[idx] - 0.008 * dt_s)

            res = compute_wheel_soil_interaction(
                normal_load_n=fz_list[idx],
                wheel_radius_m=w_r,
                wheel_width_m=w_b,
                min_contact_length_m=w_lmin,
                wheel_omega_rad_s=self.wheel_omegas[idx],
                wheel_ground_speed_m_s=v_w_ground,
                soil=soil,
                is_driven=driven,
                mud_mass_kg=self.mud_mass_kg[idx],
            )
            stat_psi = (static_fz_per_wheel / (w_b * max(w_lmin, res.contact_length_m))) / PA_PER_PSI
            max_stat_psi = max(max_stat_psi, stat_psi)
            max_dyn_psi = max(max_dyn_psi, res.ground_pressure_psi)

            motor_i = 0.0
            motor_t = amb_c
            if driven and self.motors[idx] is not None:
                is_left = yb > 0.0
                v_app = v_left if is_left else v_right
                cap = (i_lim_left / 2.0) if (self.topology == DriveTopology.SKID_STEER_4WD and is_left) else (
                    (i_lim_right / 2.0) if self.topology == DriveTopology.SKID_STEER_4WD else (
                        i_lim_left if is_left else i_lim_right
                    )
                )
                tau_drive, motor_i = self.motors[idx].step(
                    dt_s=dt_s,
                    v_applied_v=v_app,
                    wheel_omega_rad_s=self.wheel_omegas[idx],
                    ambient_temp_c=amb_c,
                    current_cap_a=cap,
                )
                motor_t = self.motors[idx].winding_temp_c
                if is_left:
                    i_left_total += motor_i
                else:
                    i_right_total += motor_i

                # Semi-implicit Euler prevents stiff wheel-soil Nyquist chatter at 200 Hz
                denom_w = self.wheel_inertia_kg_m2 + dt_s * w_r * res.dF_domega
                self.wheel_omegas[idx] += dt_s * (tau_drive - w_r * res.tractive_force_n) / denom_w
            else:
                self.wheel_omegas[idx] = v_w_ground / w_r

            # Rolling resistance opposes forward wheel motion
            f_res_signed = res.motion_resistance_n * math.tanh(v_w_ground * 12.0)
            f_net_wheel = res.tractive_force_n - f_res_signed
            total_fx += f_net_wheel
            total_resist += abs(f_res_signed)
            # Turning moment about CG: y_b > 0 is left wheel, positive force creates negative (CW) yaw
            # Wait: in ENU (x forward, y left, z up), positive yaw is CCW (left turn).
            # Right wheel (y_b < 0) pushing forward creates positive yaw moment: M_z = -y_b * F_x
            yaw_torque += (-yb) * f_net_wheel

            wheel_states.append(
                WheelState(
                    name=name,
                    is_driven=driven,
                    omega_rad_s=self.wheel_omegas[idx],
                    ground_speed_m_s=v_w_ground,
                    slip_ratio=res.slip_ratio,
                    normal_load_n=fz_list[idx],
                    sinkage_m=res.sinkage_m,
                    contact_length_m=res.contact_length_m,
                    ground_pressure_psi=res.ground_pressure_psi,
                    tractive_force_n=res.tractive_force_n,
                    motion_resistance_n=res.motion_resistance_n,
                    mud_mass_kg=self.mud_mass_kg[idx],
                    motor_current_a=motor_i,
                    motor_temp_c=motor_t,
                )
            )

        # 6. Skid-steer turning scrub resistance and lateral side-slope drift
        # Scale scrub smoothly with kinematic turn ratio so mild course corrections aren't locked
        turn_ratio = abs(self.yaw_rate * self.wheelbase_m) / max(
            0.20, math.hypot(self.vx_b, self.yaw_rate * self.wheelbase_m)
        )
        if self.topology == DriveTopology.SKID_STEER_4WD:
            m_scrub = (
                0.35
                * (self.eff_track_mult - 1.0)
                * f_grav_z
                * self.wheelbase_m
                * turn_ratio
                * math.tanh(self.yaw_rate * 6.0)
            )
        else:
            m_scrub = 0.08 * f_grav_z * self.wheelbase_m * turn_ratio * math.tanh(self.yaw_rate * 6.0)

        # Lateral tire-soil cornering stiffness opposes side-slope sliding
        c_lat = 950.0 * max(0.3, 1.0 - tine_soil.stickiness * 0.5)
        f_lat_tire = -c_lat * math.atan2(self.vy_b, max(0.25, abs(self.vx_b)))
        f_net_x = total_fx + f_grav_x - f_tine
        f_net_y = f_grav_y + f_lat_tire

        # Rigid body accelerations
        self.ax_b = f_net_x / total_mass + self.vy_b * self.yaw_rate
        self.ay_b = f_net_y / total_mass - self.vx_b * self.yaw_rate
        yaw_inertia = 0.85 * (total_mass / 18.0)
        yaw_acc = (yaw_torque - m_scrub) / yaw_inertia

        if self.is_tipped:
            self.vx_b = 0.0
            self.vy_b = 0.0
            self.yaw_rate = 0.0
        else:
            self.vx_b += self.ax_b * dt_s
            self.vy_b += self.ay_b * dt_s
            self.yaw_rate += yaw_acc * dt_s
            # 64:1 gearbox + tire static stiction holds stationary rover when unpowered (< ~19 deg slope)
            parked_cmd = abs(cmd.pwm_left) < 0.025 and abs(cmd.pwm_right) < 0.025
            within_static_cone = math.hypot(f_grav_x, f_grav_y) < 0.35 * total_mass * GRAVITY_M_S2
            if parked_cmd and within_static_cone and abs(self.vx_b) < 0.04:
                self.vx_b = 0.0
                self.vy_b = 0.0
                self.yaw_rate = 0.0
                self.wheel_omegas = [0.0, 0.0, 0.0, 0.0]

            vx_world = c_yaw * self.vx_b - s_yaw * self.vy_b
            vy_world = s_yaw * self.vx_b + c_yaw * self.vy_b
            self.x_m += vx_world * dt_s
            self.y_m += vy_world * dt_s
            self.yaw_rad = math.atan2(math.sin(self.yaw_rad + self.yaw_rate * dt_s), math.cos(self.yaw_rad + self.yaw_rate * dt_s))

        # Bogging detection: driven slip > 40% for > 3 s while moving slow
        driven_slips = [abs(w.slip_ratio) for w in wheel_states if w.is_driven]
        mean_slip = sum(driven_slips) / max(1, len(driven_slips))
        if mean_slip > 0.40 and abs(self.vx_b) < 0.08 and (abs(cmd.pwm_left) > 0.25 or abs(cmd.pwm_right) > 0.25):
            self.bogged_timer_s += dt_s
        else:
            self.bogged_timer_s = max(0.0, self.bogged_timer_s - dt_s)

        # 7. Driver thermal & Power bus step
        t_drv_l = self.driver_left.step_thermal(dt_s, i_left_total, amb_c)
        t_drv_r = self.driver_right.step_thermal(dt_s, i_right_total, amb_c)
        drv_loss_w = (
            self.driver_left.spec.v_drop_fixed_v * abs(i_left_total)
            + (i_left_total ** 2) * self.driver_left.spec.r_on_ohm
            + self.driver_right.spec.v_drop_fixed_v * abs(i_right_total)
            + (i_right_total ** 2) * self.driver_right.spec.r_on_ohm
        )
        p_seeder_w = self.seeder_act.compute_stepper_power_w(cmd.stepper_rate_hz, cmd.tine_deployed)
        power_state = self.power_sys.step(
            dt_s=dt_s,
            i_motors_a=abs(i_left_total) + abs(i_right_total),
            p_seeder_w=p_seeder_w,
            driver_loss_w=drv_loss_w,
            driver_temps_c=(t_drv_l, t_drv_r),
            driver_tripped=(self.driver_left.thermal_tripped or self.driver_right.thermal_tripped),
            irradiance_w_m2=env.weather.solar_irradiance_w_m2(self.t_s),
            ambient_temp_c=amb_c,
            wind_m_s=env.weather.wind_m_s,
            dust_index=env.weather.dust_index,
            sky_visibility=env.weather.local_sky_visibility(self.x_m, self.y_m, env.plot.length_m, env.plot.width_m),
            is_moving=(abs(self.vx_b) > 0.03),
        )

        plant_state = PlantState(
            t_s=self.t_s,
            x_m=self.x_m,
            y_m=self.y_m,
            yaw_rad=self.yaw_rad,
            vx_body_m_s=self.vx_b,
            vy_body_m_s=self.vy_b,
            yaw_rate_rad_s=self.yaw_rate,
            z_m=z_center,
            pitch_rad=pitch_rad,
            roll_rad=roll_rad,
            ax_body_m_s2=self.ax_b,
            ay_body_m_s2=self.ay_b,
            az_body_m_s2=GRAVITY_M_S2 * math.cos(pitch_rad) * math.cos(roll_rad),
            total_mass_kg=total_mass,
            seed_mass_kg=self.seed_mass_kg,
            cg_x_m=cg_x,
            cg_y_m=0.0,
            cg_z_m=cg_z,
            tine_draft_n=f_tine,
            tine_deployed=cmd.tine_deployed,
            static_max_pressure_psi=max_stat_psi,
            dynamic_max_pressure_psi=max_dyn_psi,
            rollover_margin=rollover_margin,
            is_bogged=(self.bogged_timer_s >= 3.0),
            is_tipped=self.is_tipped,
            wheels=wheel_states,
        )
        self.last_state = plant_state
        self.last_power = power_state
        return plant_state, power_state
