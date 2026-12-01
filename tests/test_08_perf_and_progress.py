"""
Regression tests for the v1.5.3 performance / UX fixes:
  - vectorized IMU CSV writer must be byte-identical to the original per-cell formatter
  - guided acquisition only falls back to the blind search when the anchor looks wrong
  - SDR progress bar is redrawn at 100% before the Pass-2 phase starts
"""
import io
import os

import numpy as np
import pandas as pd
import pytest

from src.core.export_manager import ExportManager
from src.sdr import solver as solver_mod


# ---------------------------------------------------------------------------
# IMU CSV writer
# ---------------------------------------------------------------------------
_FMT = {
    "Acc X [mg]": 3, "Acc Y [mg]": 3, "Acc Z [mg]": 3,
    "Gyro X [mdps]": 2, "Gyro Y [mdps]": 2, "Gyro Z [mdps]": 2,
    "Mag X [mGauss]": 1, "Mag Y [mGauss]": 1, "Mag Z [mGauss]": 1,
    "Temperature [C]": 2, "Bar Pressure [hPa]": 0,
}


def _reference_writer(df, path):
    """The pre-1.5.3 implementation (per-cell f-strings + strftime + to_csv)."""
    ch = df.copy()
    ch["Time"] = ch["Time"].dt.strftime("%d/%m/%Y %H:%M:%S") + "." + (
        ch["Time"].dt.microsecond // 1000).astype(str).str.zfill(3)
    for c, d in _FMT.items():
        ch[c] = ch[c].map(lambda x, d=d: "" if pd.isna(x) else f"{x:.{d}f}")
    ch["Millisecond"] = ch["Millisecond"].astype(int).map(lambda x: f"{x:03d}")
    ch.to_csv(path, index=False, sep=",")


def test_64_imu_csv_vectorized_writer_is_byte_identical(tmp_path):
    rng = np.random.default_rng(0)
    n = 5000
    t = pd.Timestamp("2025-12-31 23:59:59.5") + pd.to_timedelta(
        np.cumsum(rng.integers(1, 40000, n)), unit="us")
    df = pd.DataFrame({
        "Time": t,
        "Minute": t.minute.astype("int8"),
        "Second": t.second.astype("int8"),
        "Millisecond": (t.microsecond // 1000).astype("int16"),
    })
    for i, (c, d) in enumerate(list(_FMT.items())[:9]):
        v = (rng.standard_normal(n) * [1e-3, 1, 50, 2000, 16000, 2e5][i % 6]).astype(np.float32)
        v[::37] = -0.0004   # rounds to -0.0 -> must print "-0.000"
        v[::41] = 0.0
        v[::43] = np.float32(-8.75)
        df[c] = np.round(v, d)
    df.loc[::7, ["Gyro X [mdps]", "Gyro Y [mdps]", "Gyro Z [mdps]"]] = np.nan
    df["Temperature [C]"] = np.round(rng.integers(0, 6000, n) * 0.01, 2)
    df["Bar Pressure [hPa]"] = np.round(rng.integers(300, 1100, n).astype(float), 0)

    ref = tmp_path / "ref.csv"
    _reference_writer(df, ref)

    ExportManager(str(tmp_path / "out")).save_imu_csv(df, uid="T")
    imu_dir = tmp_path / "out" / "imu"
    new = imu_dir / next(f for f in os.listdir(imu_dir) if f.endswith(".csv"))

    assert new.read_bytes() == ref.read_bytes()


# ---------------------------------------------------------------------------
# Guided -> blind fallback
# ---------------------------------------------------------------------------
def _run_worker(monkeypatch, guided_dets):
    centers = {"G01": 1000.0, "G02": -2000.0, "G03": 300.0, "G04": 2500.0, "G05": -900.0}
    calls = {"blind": 0}
    monkeypatch.setattr(solver_mod, "_predict_visible_dopplers", lambda *a, **k: centers)
    monkeypatch.setattr(solver_mod, "acquire_constellation", lambda *a, **k: (guided_dets(centers), 5.0))

    def fake_blind(fp, prns):
        calls["blind"] += 1
        return []
    monkeypatch.setattr(solver_mod, "_blind_detections", fake_blind)
    monkeypatch.setattr(solver_mod, "_worker_prns", lambda *a: {})
    solver_mod._worker_snapshot({
        "filepath": "x.dat", "eph_db": {}, "solve": False,
        "guide": {"rx_ecef": np.zeros(3), "t": 0.0, "freq_bias_hz": 0.0},
    })
    return calls["blind"]


def _dets(prns, centers, offset=0.0):
    return [{"prn": p, "doppler_hz": centers[p] + offset + 10.0} for p in prns]


def test_65_weak_guided_result_with_valid_anchor_skips_blind(monkeypatch):
    assert _run_worker(monkeypatch, lambda c: _dets(["G01", "G02", "G03"], c)) == 0


def test_66_guided_finding_almost_nothing_falls_back_to_blind(monkeypatch):
    assert _run_worker(monkeypatch, lambda c: _dets(["G01"], c)) == 1


def test_67_oscillator_drift_falls_back_to_blind(monkeypatch):
    assert _run_worker(monkeypatch, lambda c: _dets(["G01", "G02", "G03"], c, offset=450.0)) == 1


def test_68_original_behaviour_toggle(monkeypatch):
    monkeypatch.setattr(solver_mod, "SKIP_REDUNDANT_BLIND_FALLBACK", False)
    assert _run_worker(monkeypatch, lambda c: _dets(["G01", "G02", "G03"], c)) == 1


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------
def test_69_sdr_progress_bar_redrawn_at_100_before_pass2(tmp_path, monkeypatch):
    """The last burst of updates used to be swallowed by tqdm's mininterval throttle."""
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    for s in range(6):
        (snap_dir / f"snap.2025_09_29_10_00_{s:02d}_GC0.dat").write_bytes(b"\0" * 16)

    buf = io.StringIO()
    real_tqdm = solver_mod.tqdm
    monkeypatch.setattr(solver_mod, "tqdm", lambda *a, **k: real_tqdm(*a, **{**k, "file": buf, "mininterval": 60}))

    class InlineExecutor:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, fn, *a, **k):
            class F:
                def result(_self): return {"detections": [], "sol": None}
            return F()
    monkeypatch.setattr(solver_mod, "ProcessPoolExecutor", InlineExecutor)
    monkeypatch.setattr(solver_mod, "generate_native_prns", lambda: {})

    solver_mod.solve_session_directory(str(snap_dir), str(tmp_path / "out"), region="europe",
                                       ephemeris_dir=str(tmp_path / "eph"))
    assert "100%" in buf.getvalue()


@pytest.mark.parametrize("solver_ok", [True, False])
def test_70_total_bar_not_full_until_gps_stage_finished(tmp_path, monkeypatch, solver_ok):
    """Total bar must stay < 100% while the SDR solve (Pass-2, CSV) runs, and hit exactly 100% after."""
    import logging
    from src.main import count_progress_units
    from src.stages import stage_gps

    gps_files = [str(tmp_path / f"{i}G.BIN") for i in range(5)]
    sessions = {"tag1": {"imu": ["a", "b"], "aud": ["c"], "gps": gps_files}}
    config = {"gps_solver": "sdr"}

    class Bar:
        def __init__(self, total): self.n, self.total = 0, total
        def update(self, k=1): self.n += k

    master = Bar(count_progress_units(sessions, config))
    master.n = 3  # IMU + audio already done
    seen = {}

    monkeypatch.setattr(stage_gps, "extract_gps_snapshots", lambda fp, out: ("SUCCESS", "ok"))
    def fake_solver(master_pbar=None, **kw):
        for _ in gps_files:          # one SDR tick per snapshot, as the real solver does
            master_pbar.update(1)
        seen["n_at_solver_end"] = master_pbar.n   # Pass-2 / CSV export would run here
        return solver_ok, "msg"
    monkeypatch.setattr(stage_gps, "solve_session_directory", fake_solver)

    class Exporter:
        def finalize_gps_csv(self, *a): return False, 0
    class Reporter:
        def log_file_result(self, *a): pass
        def log_external_error(self, *a): pass

    stage_gps.process_gps_session(
        "tag1", list(gps_files), Exporter(), Reporter(),
        {"files_total": 0, "gps_attempts": 0, "gps_ok": 0}, "DEV1", lambda p: 0, master,
        logging.getLogger("t"), config, str(tmp_path / "processed"), None,
    )
    assert seen["n_at_solver_end"] < master.total
    assert master.n == master.total
