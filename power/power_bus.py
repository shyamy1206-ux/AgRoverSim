"""Full power bus: DC-DC rail regulation, compute/sensor/actuator loads, brown-outs, and solar."""

from __future__ import annotations

from core.types import PowerState
from power.battery import LiFePO4Battery
from power.solar import SolarPanel
from power.thermal import EnclosureThermalModel


BOARD_POWER_W: dict[str, float] = {
    "pi4": 5.5,
    "pi5": 8.5,
    "esp32_s3": 0.75,
}


class PowerSystem:
    """Integrates battery, solar panel, DC-DC converter, and enclosure thermal state."""

    def __init__(
        self,
        capacity_ah: float,
        compute_board: str,
        solar_watts: float,
        solar_controller: str,
        ip_rating: int,
        ambient_temp_c: float,
        has_camera: bool,
        has_gnss: bool,
        dcdc_eff: float = 0.90,
        r_int_ohm: float = 0.045,
        initial_soc: float = 1.0,
    ) -> None:
        self.battery = LiFePO4Battery(
            capacity_ah=capacity_ah,
            r_int_25c_ohm=r_int_ohm,
            initial_soc=initial_soc,
            ambient_temp_c=ambient_temp_c,
        )
        self.solar = SolarPanel(rated_w=solar_watts, controller_type=solar_controller)
        self.thermal = EnclosureThermalModel(
            compute_board=compute_board, ip_rating=ip_rating, ambient_temp_c=ambient_temp_c
        )
        self.compute_board = compute_board.lower()
        self.dcdc_eff = float(dcdc_eff)
        self.base_compute_w = BOARD_POWER_W.get(self.compute_board, 5.5)
        self.sensor_rail_w = 0.6 + (1.4 if has_camera else 0.0) + (0.35 if has_gnss else 0.0)

        self.energy_used_wh = 0.0
        self.energy_solar_wh = 0.0
        self.brownout_cooldown_s = 0.0

    def step(
        self,
        dt_s: float,
        i_motors_a: float,
        p_seeder_w: float,
        driver_loss_w: float,
        driver_temps_c: tuple[float, float],
        driver_tripped: bool,
        irradiance_w_m2: float,
        ambient_temp_c: float,
        wind_m_s: float,
        dust_index: float,
        sky_visibility: float,
        is_moving: bool,
    ) -> PowerState:
        """Update electrical rails, energy balance, and thermal limits for one timestep."""
        p_logic_5v_w = self.base_compute_w + self.sensor_rail_w
        p_dcdc_in_w = p_logic_5v_w / self.dcdc_eff
        p_dcdc_loss_w = p_dcdc_in_w - p_logic_5v_w

        # Use current battery OCV estimate for bus current calculation
        v_est = max(10.0, self.battery.ocv_v() - abs(i_motors_a) * self.battery.internal_resistance_ohm())
        i_compute_a = p_dcdc_in_w / v_est
        i_seeder_a = p_seeder_w / v_est
        i_total_load_a = abs(i_motors_a) + i_compute_a + i_seeder_a

        # Solar power offsets battery discharge
        p_solar_w = self.solar.output_power_w(
            irradiance_w_m2=irradiance_w_m2,
            ambient_temp_c=ambient_temp_c,
            dust_index=dust_index,
            shade_factor=sky_visibility,
            is_moving=is_moving,
        )
        i_solar_a = p_solar_w / v_est
        i_net_batt_a = i_total_load_a - i_solar_a

        v_batt, bms_cutoff = self.battery.step(dt_s, i_net_batt_a, ambient_temp_c)

        # 5 V rail sag model: DC-DC dropout + wiring impedance causes 5 V rail dip when V_batt < 11.2 V
        if bms_cutoff:
            v_5v = 0.0
        else:
            wiring_drop = 0.02 * i_total_load_a
            # Buck converter maintains 5.10 V down to ~11.0 V input, then sags proportionally
            v_5v = 5.10 - 0.06 * i_compute_a - max(0.0, (11.0 - (v_batt - wiring_drop)) * 0.45)

        pi_brownout = (not bms_cutoff) and ("pi" in self.compute_board) and (v_5v < 4.55)
        if pi_brownout:
            self.brownout_cooldown_s = 3.0
        else:
            self.brownout_cooldown_s = max(0.0, self.brownout_cooldown_s - dt_s)

        # Thermal update (assuming drivers share the electronics enclosure heat load)
        p_internal_w = p_logic_5v_w + p_dcdc_loss_w + 0.5 * driver_loss_w
        t_enc, t_cpu, throttled = self.thermal.step(
            dt_s=dt_s,
            p_internal_w=p_internal_w,
            p_cpu_w=self.base_compute_w,
            irradiance_w_m2=irradiance_w_m2,
            ambient_temp_c=ambient_temp_c,
            wind_m_s=wind_m_s,
        )

        p_load_w = (v_batt * i_total_load_a) if not bms_cutoff else 0.0
        self.energy_used_wh += p_load_w * (dt_s / 3600.0)
        self.energy_solar_wh += p_solar_w * (dt_s / 3600.0)

        return PowerState(
            soc=self.battery.soc,
            v_ocv_v=self.battery.ocv_v(),
            v_batt_v=v_batt,
            v_5v_rail_v=v_5v,
            i_total_a=i_total_load_a,
            i_motors_a=abs(i_motors_a),
            i_compute_a=i_compute_a,
            i_seeder_a=i_seeder_a,
            p_load_w=p_load_w,
            p_solar_w=p_solar_w,
            energy_used_wh=self.energy_used_wh,
            energy_solar_wh=self.energy_solar_wh,
            batt_temp_c=self.battery.temp_c,
            enclosure_temp_c=t_enc,
            pi_cpu_temp_c=t_cpu,
            driver_left_temp_c=driver_temps_c[0],
            driver_right_temp_c=driver_temps_c[1],
            bms_cutoff=bms_cutoff,
            pi_brownout=pi_brownout or self.brownout_cooldown_s > 0.0,
            pi_throttled=throttled,
            driver_thermal_shutdown=driver_tripped,
        )
