# Physical Parameters and Modeling Assumptions

This file is auto-generated from `core/params.py` via `python -m scripts.generate_assumptions`. Every physical parameter carries its nominal value, unit, plausible uncertainty range, provenance (`DESIGN_DOC`, `DATASHEET`, `LITERATURE`, or `ASSUMPTION`), and engineering rationale.

> **Uncertainty Notice:** Simulation outcomes are bounded by the accuracy of these parameters. Parameters tagged `ASSUMPTION` or `LITERATURE` should be calibrated with field tests before treating numerical margins as real-world validation.

| Parameter | Category | Nominal | Unit | Range | Source | Reference / Notes |
|---|---|---:|---|---|---|---|
| `vehicle.standard.base_mass_kg` | Vehicle | 16.0 | kg | [11.1, 16.0] | **DESIGN_DOC** | Project ground truth (Standard MVP) — Base mass before 2.0 kg seed hopper and 1.8 kg optional solar assembly. |
| `vehicle.lean.base_mass_kg` | Vehicle | 10.5 | kg | [8.5, 12.0] | **DESIGN_DOC** | Project ground truth (Lean Test Mule) — Base mass with cost-reduced electronics/chassis. |
| `vehicle.seed_payload_kg` | Vehicle | 2.0 | kg | [0.0, 2.5] | **DESIGN_DOC** | Project ground truth (hopper capacity) — Depletes linearly with seeds metered; shifts CG. |
| `vehicle.track_width_m` | Vehicle | 0.46 | m | [0.38, 0.55] | **ASSUMPTION** | Sized to straddle 0.45-0.60 m row / inter-row clearance — Center-to-center left/right wheel spacing. |
| `vehicle.wheelbase_m` | Vehicle | 0.44 | m | [0.36, 0.55] | **ASSUMPTION** | Compact smallholder plot turning footprint — Front-to-rear axle longitudinal distance. |
| `vehicle.cg_height_m` | Vehicle | 0.21 | m | [0.16, 0.28] | **ASSUMPTION** | Low-slung LiFePO4 pack + hopper above frame — Used for longitudinal/lateral load transfer and rollover margin. |
| `vehicle.wheel_radius_m` | Vehicle | 0.12 | m | [0.09, 0.15] | **ASSUMPTION** | 24 cm OD agricultural cleated wheel — Provides ground clearance above clods and ridges. |
| `vehicle.wheel_width_m` | Vehicle | 0.08 | m | [0.08, 0.10] | **DESIGN_DOC** | Project ground truth (8-10 cm wide cleated wheels) — 8 cm default gives ~2.5 PSI at 20 kg with 3.6 cm contact length. |
| `vehicle.min_contact_length_m` | Vehicle | 0.036 | m | [0.025, 0.050] | **ASSUMPTION** | 20 kg on 4x0.08 m wheels @ 2.5 PSI => l_c ~ 3.56 cm — Static rubber/cleat deflection footprint on firm soil. |
| `vehicle.caster_width_m` | Vehicle | 0.025 | m | [0.020, 0.040] | **ASSUMPTION** | Standard hardware caster wheel for Lean 2WD option — Small footprint causes local >2.5 PSI ground pressure. |
| `vehicle.caster_radius_m` | Vehicle | 0.040 | m | [0.030, 0.060] | **ASSUMPTION** | Standard 80 mm swivel caster — High sinkage & bulldozing drag in loose/wet soil. |
| `vehicle.yaw_inertia_kg_m2` | Vehicle | 0.85 | kg*m^2 | [0.45, 1.40] | **ASSUMPTION** | Approximated box inertia m*(L^2+W^2)/12 + wheel inertia — Resists angular acceleration in skid-steer turns. |
| `vehicle.effective_track_multiplier` | Terramechanics | 1.35 | dimensionless | [1.10, 1.85] | **LITERATURE** | Wong (2008) / Mandow et al. skid-steer ICR kinematic model — Apparent track width widens due to lateral scrub in turns. |
| `terramech.shear_deformation_k_m` | Terramechanics | 0.025 | m | [0.010, 0.060] | **LITERATURE** | Janosi & Hanamoto (1961) soil shear modulus K — Controls rise of tractive thrust with slip ratio. |
| `terramech.cleat_traction_factor` | Terramechanics | 1.15 | dimensionless | [1.00, 1.30] | **ASSUMPTION** | Agricultural lugged tread shear enhancement — Degrades toward 1.0 as mud clogs cleats. |
| `motor.nominal_voltage_v` | Drivetrain | 12.0 | V | [10.5, 14.4] | **DATASHEET** | 12 V DC high-torque planetary/worm gear motor — Driven from 4S LiFePO4 bus. |
| `motor.armature_resistance_ohm` | Drivetrain | 1.45 | Ohm | [0.90, 2.50] | **ASSUMPTION** | Typical 12 V 30-50 W high-torque DC gear motor (~8.3 A stall) — Scales with copper temperature coefficient 0.00393 /K. |
| `motor.torque_constant_nm_a` | Drivetrain | 0.024 | N*m/A | [0.015, 0.040] | **ASSUMPTION** | Matched to ~4800 RPM no-load at 12 V (Ke = Kt) — Multiplied by gear ratio and efficiency at wheel. |
| `motor.gear_ratio` | Drivetrain | 64.0 | ratio | [30.0, 100.0] | **ASSUMPTION** | Gives ~75 RPM wheel speed (~0.94 m/s max) at 12 V — Balances 0.3-0.6 m/s cruise speed with slope/tine torque. |
| `motor.gearbox_efficiency` | Drivetrain | 0.78 | dimensionless | [0.60, 0.88] | **LITERATURE** | Spur/planetary 2-3 stage steel gearbox efficiency — Accounts for gear mesh and seal losses. |
| `driver.bts7960.on_resistance_ohm` | Drivetrain | 0.016 | Ohm | [0.012, 0.025] | **DATASHEET** | Infineon BTN7960B / BTS7960 half-bridge datasheet (typ 16 mOhm path) — Side-paired: 1 board drives 2 motors in parallel. |
| `driver.bts7960.current_limit_a` | Drivetrain | 43.0 | A | [30.0, 43.0] | **DATASHEET** | BTS7960 datasheet nominal current limit — Thermal shutdown at 150 C junction. |
| `driver.l298n.v_drop_v` | Drivetrain | 2.4 | V | [1.8, 3.2] | **DATASHEET** | ST L298N datasheet (V_CEsat total sink+source at 1-2 A) — Large voltage loss starves motors under load. |
| `driver.l298n.current_limit_a` | Drivetrain | 2.0 | A | [1.5, 2.5] | **DATASHEET** | ST L298N datasheet continuous DC current per bridge — Undersized for stalled/bogged high-torque gear motors. |
| `power.battery.capacity_ah` | Power | 12.0 | Ah | [12.0, 15.0] | **DESIGN_DOC** | Project ground truth (12 V 12-15 Ah LiFePO4) — 12.8 V nominal => 153.6 Wh nominal. |
| `power.battery.internal_r_ohm` | Power | 0.045 | Ohm | [0.025, 0.090] | **DATASHEET** | Typical 4S 12-15 Ah LiFePO4 pack + BMS MOSFET R_on — Increases in cold weather (<10 C) and low SoC (<15%). |
| `power.battery.uvlo_v` | Power | 10.2 | V | [10.0, 10.8] | **DATASHEET** | 4S LiFePO4 BMS under-voltage cutoff (~2.55 V/cell) — Triggers immediate mid-field BMS power cutoff. |
| `power.dcdc.efficiency` | Power | 0.90 | dimensionless | [0.84, 0.94] | **DATASHEET** | LM2596 / XL4015 / synchronous buck converter — Steps 12.8 V bus down to 5.1 V logic rail. |
| `power.pi4_power_w` | Power | 5.5 | W | [3.5, 7.5] | **DATASHEET** | Raspberry Pi 4B 4GB active SLAM/control load — Brown-out warning at 4.63 V; reset below 4.40 V. |
| `power.pi5_power_w` | Power | 8.5 | W | [5.0, 12.0] | **DATASHEET** | Raspberry Pi 5 active vision/MPC load — Higher thermal load inside sealed IP65 enclosure. |
| `power.esp32s3_power_w` | Power | 0.7 | W | [0.4, 1.2] | **DATASHEET** | ESP32-S3 active Wi-Fi/SD + camera interface — Major energy saver in Lean build. |
| `power.solar.rated_w` | Power | 25.0 | W | [0.0, 30.0] | **DESIGN_DOC** | Project ground truth (optional 20-30 W solar panel) — Derated by sun angle, cloud, dust, temp, and PWM vs MPPT. |
| `thermal.enclosure.r_th_k_w` | Thermal | 1.8 | K/W | [1.2, 2.6] | **ASSUMPTION** | Sealed IP65 ABS/aluminium electronics box without forced fan — Drives enclosure rise under summer sun + 45 C ambient. |
| `seeder.tine_width_m` | Seeding | 0.025 | m | [0.015, 0.040] | **ASSUMPTION** | Narrow chisel furrow opener for 1.5-5 cm depth — Draft scales sharply with depth and soil cohesion. |
| `seeder.tine_depth_m` | Seeding | 0.030 | m | [0.015, 0.050] | **DESIGN_DOC** | Block diagram (1.5-5 cm shallow trench) — Adjustable depth; hits stones/roots occasionally. |
| `seeder.metering_cells` | Seeding | 12.0 | cells/rev | [6.0, 24.0] | **ASSUMPTION** | 3D-printed/machined vertical or inclined seed plate — Combined with NEMA 17 (200 steps/rev, 16x microstep). |
| `seeder.drop_tube_delay_s` | Seeding | 0.14 | s | [0.08, 0.25] | **ASSUMPTION** | Free-fall + tube friction over ~15-20 cm drop height — Compensated in Stacks B and C; uncompensated in Stack A. |
| `sensor.encoder.cpr_output` | Sensors | 704.0 | counts/rev | [300.0, 2000.0] | **ASSUMPTION** | 11 PPR motor hall encoder x 64:1 gearbox — Quantization is sub-mm, so wheel slip dominates error. |
| `sensor.gnss.cep_m` | Sensors | 2.5 | m | [1.5, 5.0] | **DATASHEET** | u-blox NEO-M8N datasheet (2.5 m CEP open sky) — Coarser than 0.3-0.9 m crop rows (Risk #1). |
| `sensor.imu.gyro_noise_rad_s_rt_hz` | Sensors | 0.00026 | rad/s/sqrt(Hz) | [0.0001, 0.001] | **DATASHEET** | TDK ICM-20948 datasheet (0.015 dps/rtHz) — Low-cost MEMS yaw drift causes cross-track growth. |
| `sensor.imu.mag_motor_err_deg` | Sensors | 12.0 | deg | [5.0, 30.0] | **ASSUMPTION** | Unshielded magnetometer near high-current motor leads — Requires motor-current gating / compensation. |
| `sensor.camera.latency_pi4_s` | Sensors | 0.130 | s | [0.100, 0.200] | **ASSUMPTION** | Pi 4B OpenCV row-line fit at 640x480 @ 10 Hz — Included in sensor latency buffer. |
| `env.plot_length_m` | Environment | 40.0 | m | [20.0, 100.0] | **DESIGN_DOC** | Project ground truth (default 40 m x 25 m ~ 1/4 acre) — 1000 m^2 default plot; scalable to 1 acre (4047 m^2). |
| `env.plot_width_m` | Environment | 25.0 | m | [10.0, 60.0] | **DESIGN_DOC** | Project ground truth (default 40 m x 25 m ~ 1/4 acre) — Includes 2.5 m headlands on both ends. |
