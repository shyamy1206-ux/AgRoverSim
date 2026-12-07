# Agricultural Rover Digital Twin

Physics-informed Python simulation (digital twin) of a low-cost, lightweight (15–20 kg) autonomous rover for smallholder precision planting and crop monitoring.

## Current Status: Phase 6 Complete (Full Stack A/B/C/RTK/Oracle + Faults + E1–E6 + SALib + HTML Report)

### Documentation
- **[User Guide (PDF)](User_Guide.pdf)** — Complete mentor & user walkthrough covering all autonomy stacks, scenarios, hardware builds, fault-injection controls, optional add-ons, lean cuts, dashboard panels, and live demos.
- **[Simulation Guide (Markdown)](SIMULATION_GUIDE.md)** — Editable Markdown reference of the User Guide.
- **[Model Assumptions](ASSUMPTIONS.md)** — Physics & sensor parameter assumptions.

### Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Windows Desktop App & GitHub Distribution
- **Option A — Run Desktop GUI locally**:
  ```powershell
  python ag_rover_app.py
  ```
- **Option B — Build standalone Windows `.exe` / Installer (`dist/AgRoverSim-Setup.exe`)**:
  ```powershell
  pip install pyinstaller
  .\packaging\build_windows.ps1
  ```
  - Produces `dist\AgRoverSim\AgRoverSim.exe`, `dist\AgRoverSim-Portable-win64.zip`, and (with Inno Setup 6 installed) `dist\AgRoverSim-Setup.exe`.
  - Pushing a tag like `git tag v0.1.0; git push origin v0.1.0` triggers [.github/workflows/build-windows.yml](.github/workflows/build-windows.yml) to build and attach `AgRoverSim-Setup.exe` and `AgRoverSim-Portable-win64.zip` to GitHub Releases automatically.
- **Option C — Install via `pip` from GitHub**:
  ```powershell
  pip install git+https://github.com/shyamy1206-ux/AgRoverSim.git
  ag-rover-sim
  ```

### Run Commands
1. **Run all validation & stack tests**:
   ```powershell
   python -m pytest
   ```
2. **Phase 1 straight-line drive**:
   ```powershell
   python -m scripts.run_phase1_straight --build standard_mvp --scenario phase1_straight_line
   ```
3. **Phase 2 Stack A (Lean Reactive) mission**:
   ```powershell
   python -m scripts.run_phase2_stack_a --build lean_test_mule --scenario dry_loam_flat --rows 4 --show
   ```
4. **Phase 3 Stack A vs Stack B head-to-head benchmark**:
   ```powershell
   python -m scripts.run_phase3_benchmark --build standard_mvp --scenario dry_loam_flat --rows 4 --show
   python -m scripts.run_phase3_benchmark --build standard_mvp --scenario sandy_slope_10deg --rows 4
   ```
5. **Phase 4 Stack A vs B vs C vs RTK vs Oracle benchmark**:
   ```powershell
   python -m scripts.run_phase4_benchmark --build standard_mvp --scenario dry_loam_flat --rows 3 --save-plots
   python -m scripts.run_phase4_benchmark --build standard_mvp --scenario sandy_slope_10deg --rows 3
   ```
6. **Phase 5 Monte Carlo / Ablation / FMEA experiments (E1–E6 + Section 8 faults)**:
   ```powershell
   python -m scripts.run_phase5_experiments --which E1 E3 E6 FMEA --rows 2 --jobs -1
   ```
7. **Phase 6 SALib sensitivity & HTML verification report**:
   ```powershell
   python -m scripts.run_phase6_report --rows 2 --morris-n 4 --reuse-phase5
   ```
8. **Regenerate `ASSUMPTIONS.md`**:
   ```powershell
   python -m scripts.generate_assumptions
   ```
