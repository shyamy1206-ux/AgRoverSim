# Agricultural Rover Digital Twin (`AgRoverSim`) — Complete User & Mentor Explanation Guide

This document explains **every option, control, hardware toggle, fault mode, and live dashboard metric** in the **AgRoverSim** desktop application (`ag_rover_app.py` / `AgRoverSim.exe`) so you can clearly demonstrate and justify every engineering choice to your mentor.

---

## 1. What This Digital Twin Models (System Architecture)
The simulator is a **closed-loop physics-informed digital twin** of a lightweight (10.5–18 kg) autonomous smallholder agricultural rover for **precision seed planting** and **standing-crop monitoring**.

- **Physical Plant (`plant/`)**: Rigid-body 4-wheel planar + pitch/roll dynamics (`200 Hz` / `1000 Hz`), Bekker-Wong pressure-sinkage soil mechanics, Janosi-Hanamoto shear slip, mud adhesion buildup, dynamic ground compaction pressure (`PSI`), DC gear-motor & H-bridge thermal/electrical limits, and tine plowing draft force.
- **Sensors (`sensors/`)**: Multi-rate realistic noisy/delayed sensors:
  - Wheel encoders (`100 Hz`, CPR quantization & scale error)
  - IMU (`100 Hz` gyro + accel + magnetometer with hard-iron bias & motor-current EMI)
  - GNSS (`1 Hz` u-blox NEO-M8N with `2.5 m` CEP Gauss-Markov drift & multipath, Phone BT GPS `3.8 m` CEP, or `2 cm` RTK reference)
  - Ultrasonic / IR / whisker row sensors (`15 Hz`, temperature speed-of-sound bias, dropouts, weed false echoes)
  - Camera row detector (`10 Hz`, board processing latency `60–240 ms`, dust/glare/canopy confidence)
  - Soil probe (`2 Hz` moisture & soil temperature)
- **Seeding Subsystem (`seeding/`)**: Vertical rotary cell metering wheel, stepper missed-steps, StallGuard jam detection, drop-tube transit delay (`~0.14 s`), bounce, and ISO 7256-1 metrics (`QFI`, `Miss`, `Doubles`).
- **Power & Thermal (`power/`)**: `4S LiFePO4` battery (`12 Ah`, `12.8 V` nominal, BMS cutoff, `5 V` DC-DC rail sag/brownout), optional `25 W` solar panel (`MPPT` vs `PWM`, dust/shade attenuation), and sealed `IP65`/`IP54` enclosure thermal throttling model.
- **Autonomy & Supervisor (`estimators/`, `planners/`, `controllers/`, `supervisor/`)**: `50 Hz` state estimation, path planning, and control overseen by a `10 Hz` safety supervisor (`nominal`, `degraded`, `recovery`, `stopped`, `aborted`, `brownout_reset`).

---

## 2. Simulation Configuration Panel (Top Section)

### 2.1 Autonomy Stack (`Autonomy Stack`)
Selects which navigation, estimation, and control software runs on the rover:

| Option | Algorithm | Target Hardware | Purpose / What It Shows Your Mentor |
| :--- | :--- | :--- | :--- |
| **`stack_c`** *(Default)* | **Scaled 8-State UKF + Box-Constrained LTV-MPC** | Raspberry Pi 4 / Pi 5 | Highest-performing realistic onboard stack. Estimates pose, velocity, online slip (including soil moisture adaptation), and `2x2` motor-current EMI calibration, paired with a finite-horizon LTV-MPC controller with explicit side-slope crab equilibrium feedforward (`< 2.5 cm` flat CTE RMS, `~6.7 cm` on 10 deg sand slope). |
| **`stack_b`** | **7-State Error-State EKF + Pure Pursuit** | Raspberry Pi 4 + ESP32 | Mid-tier baseline using linearized ES-EKF + adaptive Pure Pursuit + smooth arc headland turns (`~3.9 cm` flat CTE RMS). Used to show incremental gain of UKF + LTV-MPC (`Stack C`) over EKF + Pure Pursuit (`Stack B`). |
| **`stack_a`** | **Complementary/Madgwick Dead-Reckoning + Reactive PID** | ESP32-S3 (no camera, no GNSS fusion) | Low-cost reactive baseline relying on encoders, gyro, gated magnetometer, and range-only row centering (`~22 cm` flat CTE RMS, `~40+ cm` drift on side slopes). Proves why multi-sensor fusion is required. |
| **`rtk_ref`** | **2 cm RTK-GNSS (`5 Hz`) + UKF + LTV-MPC** | External RTK base/rover link | Engineering baseline showing what centimeter-accurate RTK GPS achieves (`~3 cm` ATE). Useful to prove `Stack C` achieves near-RTK row-tracking accuracy without an expensive RTK subscription. |
| **`oracle`** | **Ground-Truth Pose Pass-Through + LTV-MPC** | Simulation-only benchmark | Receives exact plant `(x, y, yaw, v, slip)` with zero estimation error (`ATE = 0.00 m`). Isolates controller/mechanical limits (`~1.3 cm` CTE ceiling) from sensor/estimator noise. |

---

### 2.2 Scenario (`Scenario`)
Selects the field terrain, soil mechanics, weather season, crop seed preset, and mission mode:

| Scenario ID | Mode | Soil & Moisture | Terrain Slope (X / Y) | Crop Seed (`Row Spacing`, `Seed Spacing`) | Engineering Purpose / Test Objective |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`dry_loam_flat`** | `planting` | `dry_sandy_loam` (`10%`) | `0.5°` / `0.5°` (flat) | **Maize** (`0.60 m` row, `0.22 m` seed, `4 cm` depth) | Standard nominal baseline for multi-row accuracy, row-spacing error, and ISO 7256 seeding uniformity (`QFI`). |
| **`sandy_slope_10deg`** | `planting` | `dry_sandy_loam` (`10%`) | `4.0°` uphill / `9.2°` side-slope (`~10°` total) | **Chickpea** (`0.35 m` row, `0.10 m` seed, `4.5 cm` depth) | High-stress cross-slope crabbing & headland climb test. Exposes `Stack A` downhill drift vs `Stack B/C` crab compensation without bogging. |
| **`wet_clay_flat`** | `planting` | `wet_black_cotton_clay` (`36%`, stickiness `0.85`) | `1.0°` / `0.5°` | **Soybean** (`0.45 m` row, `0.07 m` seed, `3 cm` depth) | Sticky Vertisol clay stress test: high wheel sinkage, mud mass buildup, severe wheel slip (`40–60%`), low bearing friction. |
| **`monsoon_mud_rain`** | `planting` | `fresh_tilled_loam` (`20%` -> rises with `18 mm/hr` rain after `t=300s`) | `2.0°` / `2.0°` | **Maize** (`0.60 m` row, `0.22 m` seed) | Soft freshly tilled soil + dynamic mid-run rain infiltration + heavy cloud cover (`65%` sky visibility -> degraded solar & GNSS multipath). |
| **`hot_dusty_summer`** | `planting` | `firm_loam` (`18%`) | `1.5°` / `1.0°` | **Okra** (`0.45 m` row, `0.15 m` seed, `2.5 cm` depth) | Thermal & optical stress test (`~43–45°C` summer ambient, high dust `0.55`): tests CPU/motor-driver thermal throttling and ultrasonic temperature bias. |
| **`standing_crop_monitoring`** | `monitoring` | `firm_loam` (`18%`, `vegetative` canopy) | `2.0°` / `1.5°` | **Maize** (`0.60 m` row, high weeds `0.35`) | Non-planting survey mode (tines raised): pauses periodically at checkpoints along each row while coping with weed echoes & canopy occlusion. |
| **`phase1_straight_line`** | `planting` | `fresh_tilled_loam` (`20%`) | `2.0°` / `0.0°` | **Maize** (`0.60 m` row, `0.22 m` seed) | Simple straight-row physics & terramechanics verification scenario. |

---

### 2.3 Hardware Build (`Hardware Build`)
Selects the base mechanical, compute, power, and sensor platform (from `configs/builds.yaml`):

| Build ID | Base BOM Cost | Base Mass | Compute & Driver | Key Differences |
| :--- | :--- | :--- | :--- | :--- |
| **`standard_mvp`** | **₹34,000** | **16.0 kg** (+ seed) | Raspberry Pi 4 + Dual BTS7960 (`43 A`), `IP65` | Includes Pi Camera v3 onboard vision, u-blox NEO-M8N GNSS, `25 W` MPPT solar panel, motor current sensing (`has_current_sense=true`), and ICM-20948 IMU. |
| **`lean_test_mule`** | **₹22,500** | **10.5 kg** (+ seed) | Raspberry Pi 4 + Dual BTS7960, `IP54` | Cost-reduced chassis (`-₹11,500`, `-5.5 kg`): removes camera (`has_onboard_vision=false`), removes `25 W` solar panel (`0 W`), removes motor current sensing (`has_current_sense=false`), uses cheaper PWM solar controller & lighter `IP54` enclosure. |

---

### 2.4 Mission Run Controls
- **`Rows` (`1–20`, default `3`)**: Number of alternating East/West (`+X` / `-X`) crop rows (`35 m` planted strip inside a `40 m × 25 m` plot with `2.5 m` headlands on each end) to complete before finishing. `3+` rows test multiple U-turns and pass-to-pass spacing consistency.
- **`Seed` (default `7` / `42`)**: Master random seed driving deterministic RNG streams (`terrain`, `soil`, `weather`, `seeding`, `encoders`, `imu`, `gnss`, `camera`, `range`). Using the same seed lets you fairly compare `Stack A` vs `Stack B` vs `Stack C` on the exact same bumps, rocks, and sensor noise.
- **`Save Dashboard PNG & CSV` (checkbox)**: When checked, automatically saves the final multi-panel dashboard `.png` and full `20 Hz` telemetry `.csv` (`t_s`, `x_m`, `y_m`, `yaw_rad`, `est_x/y/yaw`, `true_cte_m`, `mean_slip`, ground pressures, power, `soc`) in `outputs/runs/`.

---

### 2.5 Fault Injection (`Inject Fault`, `Fault Start [s]`, `Duration [s]`)
Injects deterministic hardware, sensor, or environmental failures mid-mission (`Section 8 Fault Catalogue`):
- **`Fault Start [s]`**: Simulation timestamp when the fault turns on (e.g. `20.0 s`, once the rover is mid-row).
- **`Duration [s] (0=perm)`**: How long the fault remains active before clearing (`> 0` tests transient fault recovery; `0` makes the fault permanent for the rest of the run).

| Fault ID | Physical Failure Modeped | What It Validates |
| :--- | :--- | :--- |
| **`None`** | Nominal operation (no injected faults). | Baseline mission KPIs. |
| **`gnss_outage`** | Complete GNSS receiver blackout (tree canopy / antenna disconnect). | Verifies UKF/EKF holds row tracking via vision/ultrasonic/IMU without losing pose. |
| **`camera_glare_blur`** | Severe sunlight glare or dust/blur dropping camera row detection by `80%`. | Tests EKF/UKF reliance on ultrasonic range + gyro/mag when vision drops out. |
| **`range_dropout`** | Mud/clod blockage on ultrasonic/IR row sensors (`None` outputs). | Tests graceful fallback to camera + EKF prediction. |
| **`encoder_dropout`** | Wheel encoder wire break / pulse loss (`enc_valid=False`). | Tests estimator stability using IMU/GNSS when wheel odometry fails. |
| **`imu_dropout`** | SPI/I2C IMU bus hang (`imu_valid=False`). | Triggers `IMU_DROPOUT` degraded safety mode (`speed_scale=0.65`) after `1.0 s` and tests encoder yaw fallback. |
| **`imu_bias_jump`** | Sudden thermal/impact step jump (`+0.03 rad/s ≈ +1.7 deg/s`) in yaw gyro bias. | Tests how well magnetometer/vision heading updates reject unmodeled gyro bias drift (`Top FMEA RPN=175`). |
| **`bno055_cal_loss`** | BNO055 internal magnetometer calibration loss (`+25 deg` sudden heading jump). | Demonstrates why raw ICM-20948 + explicit `MAG_EMI` compensation is safer than black-box on-chip fusion. |
| **`soil_probe_dropout`** | Soil moisture & temperature probe disconnect. | Tests estimator robustness when online soil moisture input freezes. |
| **`seeder_jam`** | Mechanical seed metering wheel blockage. | Seeds stop dropping; if `stallguard_wire` add-on is enabled, triggers `SEEDER_JAM` supervisor alert immediately. |
| **`mud_buildup`** | Adds sticky clay mud mass (`+0.8 kg` per wheel) mid-run. | Increases sinkage, rolling resistance, motor current, and compaction pressure. |
| **`dust_storm`** | Spikes airborne dust index (`0.90`), obscuring camera optics and solar panel yield. | Tests optical degradation and reduced solar harvesting simultaneously. |
| **`rain_squall`** | Triggers sudden heavy rainfall (`22 mm/hr`). | Dynamically raises soil moisture, decreases cohesion/friction, increases wheel slip. |
| **`driver_thermal_derate`** | Spikes H-bridge driver junction temperatures (`+95°C`) near thermal shutdown. | Triggers motor-driver thermal derating or `DRIVER_THERMAL` safe stop. |

---

## 3. Optional Hardware Add-Ons & Lean Cuts (Middle Section)

### 3.1 Optional Hardware Add-Ons (`Add-Ons`, evaluated in Experiment E6)
Checkboxes to test whether low-cost incremental sensors/hardware improve reliability enough to justify their BOM cost:

| Add-On Checkbox | BOM Cost | Mass | Physical Effect in Simulation |
| :--- | :--- | :--- | :--- |
| **`ir_drop_beam`** | **+₹180** | +25 g | Installs an IR break-beam sensor in the drop tube (`has_drop_sensor=true`) to confirm real seed drops vs missed-step estimates. |
| **`ina226_current_sense`** | **+₹320** | +20 g | Adds left/right motor current telemetry (`has_current_sense=true`). **Essential on `lean_test_mule`** so `MAG_EMI` RLS calibration can cancel motor magnetic interference. |
| **`stallguard_wire`** | **+₹60** | +5 g | Connects TMC2209 stepper StallGuard/DIAG pin (`has_stallguard=true`) so `seeder_jam` faults trigger immediate `SEEDER_JAM` supervisor warnings instead of silent unplanted rows. |
| **`headland_markers`** | **+₹350** | +0 g | Adds printed AprilTag / coloured-stake headland markers (`has_headland_markers=true`) aiding visual headland transitions. |
| **`waterproof_ultrasonic`** | **+₹550** | +60 g | Upgrades cheap HC-SR04 to waterproof JSN-SR04T transducers (`range_sensor_type="waterproof_ultrasonic"`), reducing range noise by `15%`. |

### 3.2 Lean Cost-Cutting Cuts (`Lean Cuts`, evaluated in Experiment E3)
Checkboxes to test aggressive BOM cost reductions on top of any build—and observe which cuts break field performance:

| Lean Cut Checkbox | Cost Savings | Mass Change | Physical Trade-Off / Simulated Risk |
| :--- | :--- | :--- | :--- |
| **`opt_a_esp32_s3`** | **-₹4,500** | -0.15 kg | Replaces Pi 4 (`5.5 W`) with ESP32-S3 (`0.75 W`) + OV2640 camera (`has_onboard_vision=false`, `compute_latency_scale=1.8`). Saves battery energy, **but causes realistic `50 Hz` compute deadline misses on heavy `Stack C` UKF+MPC!** |
| **`opt_b_2wd_casters`** | **-₹3,000** | -1.50 kg | Removes front drive motors, leaving rear 2WD + passive front casters/skids (`radius=4 cm`, `width=2.5 cm`). **Fails under tined planting (`~62%` wheel slip / bogging)**—proving 4WD is mandatory for planting draft. |
| **`opt_c_pvc_hdpe_body`** | **-₹2,000** | -1.25 kg | Replaces metal chassis panels with aluminium spine + PVC/HDPE body (`cg_height_m=0.20 m`). Lightweight cost saving with minimal performance penalty. |
| **`opt_d_phone_bt_gnss`** | **-₹1,500** | -0.04 kg | Replaces u-blox NEO-M8N (`2.5 m` CEP, `120 ms` delay) with Bluetooth phone GPS (`3.8 m` CEP, `250 ms` delay, `8%` packet drops). Increases longitudinal drift & `Stack B/C` pose uncertainty. |
| **`opt_l298n_driver`** | **-₹700** | -0.06 kg | Replaces MOSFET dual BTS7960 (`43 A`, `0 V` drop) with bipolar L298N (`2.2 A` current cap, `2.2 V` fixed drop, `6%` deadband, `130°C` thermal trip). Causes severe torque starvation, voltage waste, and thermal shutdowns on slopes/clay. |

---

## 4. Action Buttons (Bottom Controls)
1. **`Launch Live 2D Simulation`**: Opens the real-time animated Matplotlib Digital Twin window (`4 Hz` refresh) watching the rover navigate, turn, plant seeds, and log power/slip live.
2. **`Run Headless (Fast)`**: Runs the exact same simulation as fast as possible without live animation (finishes in a few seconds) and prints final KPI summary (`CTE_RMS`, `CTE_P95`, `RowErr`, `ATE`, `Slip`, `QFI`, `EndSoC`, `Wh/ac`) in the console box.
3. **`Generate Full HTML Report`**: Runs the automated multi-experiment verification pipeline (`E1` multi-stack baseline, `E3` lean cost/accuracy Pareto, `E6` add-on ROI, `Section 8` FMEA risk ranking, and `SALib` Morris global sensitivity screening) and compiles a standalone `digital_twin_report.html` with embedded charts.
4. **`Open HTML Report`**: Opens the latest generated `digital_twin_report.html` in your default web browser.
5. **`Open Outputs Folder`**: Opens the outputs directory (`~/Documents/AgRoverSim/outputs` in the installed app, or `outputs/` in source mode) containing saved PNG dashboards, telemetry CSVs, and reports.

---

## 5. How to Read the Live 2D Dashboard Panels
When **`Launch Live 2D Simulation`** runs (or in saved PNGs):
1. **Left Panel (`Top-Down Digital Twin View`)**:
   - Blue/yellow background shading shows spatially varying soil moisture across the `40 m × 25 m` field.
   - **Brown vertical dashed lines (`x=2.5 m`, `x=37.5 m`)**: Headland turn boundaries (`35 m` planted row length).
   - **Blue dashed line (`Planned`)**: Ideal alternating boustrophedon row grid.
   - **Solid black line (`True`)** vs **Red dash-dot line (`Estimated`)**: Ground-truth vs onboard estimator trajectory, with a **red 2-sigma covariance ellipse** showing estimator uncertainty.
   - **Seed Markers (Planting mode)**: **Green dot** = Good drop within spacing tolerance; **Orange square** = Double drop; **Red `X`** = Missed seed cell.
   - **Crop Health Markers (Monitoring mode, `standing_crop_monitoring`)**: **Amber triangle (`▲`)** = Mild crop stress (`0.45 ≤ NDVI < 0.60` or moisture stress); **Red star (`★`)** = Severe unhealthy crop (`NDVI < 0.45`: leaf disease, nitrogen chlorosis, pest defoliation, drought, or waterlogging).
2. **Top-Right Bar Chart (`Per-Wheel Slip & Sinkage`)**:
   - Orange bars = longitudinal slip `[%]` per wheel (`FL, FR, RL, RR`); red dashed line = **`15%` nominal slip limit**.
   - Blue bars = soil sinkage `[mm]`.
3. **Middle-Right Bar Chart (`Dynamic Ground Pressure [PSI]`)**:
   - Green/red bars = wheel ground compaction pressure `[PSI]` vs **`2.5 PSI` static compaction threshold** (soil health limit) and **`4.0 PSI` dynamic peak limit**.
4. **Bottom-Right Line Chart (`Load Power & Bus Voltage`)**:
   - Purple trace = total electrical load power `[W]`; teal dashed trace = `4S LiFePO4` battery voltage `[V]` (`9.5–14.2 V`).
5. **Far-Right Status Block**: Real-time `Time`, `Pose`, `Yaw`, `Speed`, `Pitch`, `Roll`, `Mass` (including remaining hopper seed mass), `Tine draft [N]`, `Max P_stat/P_dyn`, `Bogged / Tipped` flags, `Battery SoC [%]`, `V_batt / 5V rail`, `Enc / CPU / Driver Temperatures`, `Supervisor state`, active safety flags, and—in **`standing_crop_monitoring`** mode—the live **`Crop Health`** readout (`HEALTHY` / `MILD` / `SEVERE`, stress cause, camera `NDVI`, root-zone `Soil Moist` / `T`, and total unhealthy spots detected).

---

## 6. Recommended 3-Minute Live Demos for Your Mentor
1. **Demo 1 — Why `Stack C` (UKF + LTV-MPC) Beats `Stack A` on Slopes**:
   - Run `sandy_slope_10deg`, `Rows=3`, `Seed=7` with **`stack_a`** (observe massive downhill drift off the rows) and then **`stack_c`** (rover proactively crabs uphill into the 10 deg slope, holds ~`6.6 cm` overall CTE and `< 1 cm` steady error, zero bogging).
2. **Demo 2 — Why Low-Cost Mechanical/Driver Shortcuts (`opt_b_2wd_casters` / `opt_l298n_driver`) Fail**:
   - Run `dry_loam_flat`, `standard_mvp` + check **`opt_b_2wd_casters`** -> shows passive front casters bogging/spinning at `> 60%` slip (`STUCK_RECOVERY` / `OFF_PATH_DEVIATION`), justifying 4WD + BTS7960 (`₹34,000` MVP).
3. **Demo 3 — Why a ₹60 Hardware Wire (`stallguard_wire`) Prevents Silent Crop Loss**:
   - Run `dry_loam_flat`, `Rows=1`, `Inject Fault = seeder_jam`, `Fault Start = 15 s`, `Duration = 15 s` with **`stallguard_wire` unchecked** (seeds stop silently with no alert) vs **checked** (supervisor immediately flags `SEEDER_JAM`).
4. **Demo 4 — Open Complete Verification Report**:
   - Click **Generate Full HTML Report** -> **Open HTML Report** to walk through the automated Pareto, FMEA Risk Priority (`RPN`), and `SALib` sensitivity charts.
