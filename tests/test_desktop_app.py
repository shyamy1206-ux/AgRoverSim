"""Desktop app, frozen-path resolution, and headless worker entry-point tests."""

from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
from unittest.mock import patch

import ag_rover_app
from core import paths


def test_resource_and_output_paths_dev_and_frozen(tmp_path: Path) -> None:
    """Resource paths and outputs resolve cleanly in both dev and PyInstaller frozen modes."""
    cfg_path = paths.get_resource_path("configs/builds.yaml")
    assert cfg_path.exists()

    out_dev = paths.get_outputs_dir()
    assert out_dev.exists()

    fake_bundle = tmp_path / "meipass"
    (fake_bundle / "configs").mkdir(parents=True)
    (fake_bundle / "configs" / "builds.yaml").write_text("builds: {}\n", encoding="utf-8")

    with patch.object(sys, "frozen", True, create=True), patch.object(
        sys, "_MEIPASS", str(fake_bundle), create=True
    ), patch.object(Path, "home", return_value=tmp_path):
        assert paths.is_frozen() is True
        assert paths.get_resource_path("configs/builds.yaml") == fake_bundle / "configs" / "builds.yaml"
        frozen_out = paths.get_outputs_dir("runs")
        assert frozen_out == tmp_path / "Documents" / "AgRoverSim" / "outputs" / "runs"
        assert frozen_out.exists()


def test_worker_sim_headless_smoke(tmp_path: Path) -> None:
    """Internal `--worker-sim` mode executes a 1-row simulation cleanly and saves telemetry."""
    with patch("ag_rover_app.get_outputs_dir", return_value=tmp_path):
        args = ag_rover_app.parse_args(
            [
                "--worker-sim",
                "--build",
                "standard_mvp",
                "--scenario",
                "dry_loam_flat",
                "--stack",
                "stack_c",
                "--rows",
                "1",
                "--seed",
                "42",
                "--save-plot",
            ]
        )
        rc = ag_rover_app.run_worker_sim(args)
        assert rc == 0
        assert (tmp_path / "stack_c_standard_mvp_dry_loam_flat_seed42.csv").exists()
        assert (tmp_path / "stack_c_standard_mvp_dry_loam_flat_seed42.png").exists()


def test_desktop_gui_launcher_constructs_cleanly() -> None:
    """Tkinter desktop launcher populates scenario, build, stack, and fault controls."""
    root = tk.Tk()
    root.withdraw()
    try:
        app = ag_rover_app.AgRoverLauncherApp(root)
        root.update_idletasks()
        assert "stack_c" in app.stack_ids
        assert "sandy_slope_10deg" in app.scenario_ids
        assert "gnss_outage" in app.fault_ids
        assert app.var_stack.get() == "stack_c"
    finally:
        root.destroy()


def test_safe_stream_handles_errno22(monkeypatch) -> None:
    """_SafeStream and _ensure_std_streams survive Windows Errno 22 invalid handles."""
    import errno

    class _BrokenStream:
        def write(self, _data: str) -> int:
            raise OSError(errno.EINVAL, "Invalid argument")

        def flush(self) -> None:
            raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(sys, "stdout", _BrokenStream())
    monkeypatch.setattr(sys, "stderr", _BrokenStream())
    ag_rover_app._ensure_std_streams()
    assert sys.stdout.write("hello\n") == 6
    sys.stdout.flush()
    assert sys.stderr.write("err\n") == 4
    sys.stderr.flush()


def test_monitoring_mode_detects_unhealthy_crops_and_logs(tmp_path: Path, capsys) -> None:
    """Standing-crop monitoring detects stressed crop patches, logs NDVI, and prints alerts."""
    with patch("ag_rover_app.get_outputs_dir", return_value=tmp_path):
        args = ag_rover_app.parse_args(
            [
                "--worker-sim",
                "--build",
                "standard_mvp",
                "--scenario",
                "standing_crop_monitoring",
                "--stack",
                "stack_c",
                "--rows",
                "3",
                "--seed",
                "7",
                "--save-plot",
            ]
        )
        rc = ag_rover_app.run_worker_sim(args)
        assert rc == 0
        out = capsys.readouterr().out
        assert "CropHealth |" in out
        assert "unhealthy_spots=" in out
        png_path = tmp_path / "stack_c_standard_mvp_standing_crop_monitoring_seed7.png"
        csv_path = tmp_path / "stack_c_standard_mvp_standing_crop_monitoring_seed7.csv"
        assert png_path.exists()
        assert csv_path.exists()
        import pandas as pd

        df = pd.read_csv(csv_path)
        assert "crop_ndvi" in df.columns
        assert df["crop_ndvi"].notna().any()
        assert bool(df["crop_stressed"].any())
