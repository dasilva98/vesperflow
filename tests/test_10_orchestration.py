"""Phase 3 orchestration tests: sliding window, lazy bootstrap, pool reuse, cancel, counters."""
import os

import numpy as np
import pytest

import src.sdr.solver as solver_mod
from src.sdr.solver import llh_to_ecef


class LazyFuture:
    def __init__(self, fn, a, k):
        self.fn = fn
        self.a = a
        self.k = k
        self._done = False
        self._result = None
        self.cancelled = False

    def result(self, timeout=None):
        if not self._done:
            self._result = self.fn(*self.a, **self.k)
            self._done = True
        return self._result

    def done(self):
        return self._done

    def cancel(self):
        self.cancelled = True
        return True


class LazyExecutor:
    instances = []

    def __init__(self, *a, **k):
        self.tasks = []
        self.shutdown_called = False
        LazyExecutor.instances.append(self)

    def submit(self, fn, *a, **k):
        fut = LazyFuture(fn, a, k)
        self.tasks.append(fut)
        return fut

    def shutdown(self, wait=True, cancel_futures=False):
        self.shutdown_called = True


class DummyTqdm:
    instances = []

    def __init__(self, *a, **k):
        self.postfixes = []
        DummyTqdm.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def set_postfix(self, **k):
        self.postfixes.append(dict(k))

    def update(self, *a, **k):
        pass

    def refresh(self, *a, **k):
        pass

    def set_description_str(self, *a, **k):
        pass


def _make_snaps(tmp_path, n):
    d = tmp_path / "snaps"
    d.mkdir()
    for i in range(n):
        (d / f"snap.2025_09_29_10_00_{i:02d}_GC0.dat").write_bytes(b"\0" * 16)
    return d


def _dets(n=5):
    return [{"prn": f"G{i:02d}", "metric": 10.0, "cn0_dbhz": 30.0,
             "doppler_hz": 0.0, "tau_ms": 0.1 * i} for i in range(1, n + 1)]


def _sol(dets, lat, lon, alt=300.0, dtc=0.0):
    return {
        "lat": lat, "lon": lon, "alt": alt,
        "rx_ecef": llh_to_ecef(lat, lon, alt),
        "dt_coarse_s": dtc, "sign": 1.0,
        "num_svs": len(dets), "rms_m": 1.0,
        "pdop": 1.0, "hdop": 1.0, "vdop": 1.0,
        "svs_in_view": len(dets), "snr_avg": 30.0,
        "detections": dets,
        "sv_details": [(d, 45.0, 0.0, 0.0, 0.0) for d in dets],
    }


@pytest.fixture(autouse=True)
def _clean_pool(monkeypatch):
    solver_mod._POOL_CACHE.clear()
    solver_mod._POOL_KEY = None
    monkeypatch.setattr(solver_mod, "ProcessPoolExecutor", LazyExecutor)
    monkeypatch.setattr(solver_mod, "tqdm", DummyTqdm)
    monkeypatch.setattr(solver_mod, "generate_native_prns", lambda: {})
    monkeypatch.setattr(solver_mod, "fetch_rinex_ephemeris", lambda *a, **k: "dummy.rnx")
    monkeypatch.setattr(solver_mod, "parse_rinex3_gps", lambda *a, **k: {})
    monkeypatch.setattr(solver_mod, "_estimate_freq_bias", lambda *a, **k: 0.0)
    monkeypatch.setattr(solver_mod, "USE_TWO_PASS_CLOCK_MODEL", False)
    LazyExecutor.instances.clear()
    DummyTqdm.instances.clear()
    yield
    solver_mod._POOL_CACHE.clear()
    solver_mod._POOL_KEY = None


def test_window_determinism(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_mod, "_available_cpus", lambda: 2)
    monkeypatch.setattr(solver_mod, "GUIDED_CHUNK_PER_WORKER", 2)
    snaps = _make_snaps(tmp_path, 10)
    guides = []
    sols = {}

    def fake_snapshot(task):
        fname = os.path.basename(task["filepath"])
        idx = int(fname.split("_")[-2])
        dets = _dets()
        if task.get("guide") is not None:
            guides.append((fname, task["guide"]["rx_ecef"].copy()))
        sol = _sol(dets, 51.0 + idx * 0.001, 10.0)
        sols[fname] = sol
        return {"detections": dets, "sol": sol}

    def fake_solve(task):
        fname = os.path.basename(task["filepath"])
        idx = int(fname.split("_")[-2])
        return _sol(task["detections"], 51.0 + idx * 0.001, 10.0)

    monkeypatch.setattr(solver_mod, "_worker_snapshot", fake_snapshot)
    monkeypatch.setattr(solver_mod, "_worker_solve", fake_solve)

    ok, _ = solver_mod.solve_session_directory(str(snaps), str(tmp_path / "out"), region="affenwald")
    assert ok
    # Absorb order is strictly by snapshot index.
    assert [g[0] for g in guides] == sorted(g[0] for g in guides)
    # The first W guided tasks are prefilled with the bootstrap anchor.  After that,
    # the task submitted after absorbing snapshot k must see snapshot k's solution.
    W = 2 * 2
    for fname, rx in guides:
        idx = int(fname.split("_")[-2])
        if idx >= 2 + W:
            prev = f"snap.2025_09_29_10_00_{idx - W:02d}_GC0.dat"
            assert np.allclose(rx, sols[prev]["rx_ecef"])


def test_bootstrap_lazy_eph(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_mod, "_available_cpus", lambda: 2)
    snaps = _make_snaps(tmp_path, 4)
    solve_calls = []
    eph_calls = []

    def fake_snapshot(task):
        fname = os.path.basename(task["filepath"])
        idx = int(fname.split("_")[-2])
        dets = _dets() if idx in (1, 3) else []
        return {"detections": dets, "sol": None}

    def fake_solve(task):
        solve_calls.append(os.path.basename(task["filepath"]))
        return _sol(task["detections"], 51.0, 10.0)

    def fake_fetch(*a, **k):
        eph_calls.append(1)
        return "dummy.rnx"

    monkeypatch.setattr(solver_mod, "_worker_snapshot", fake_snapshot)
    monkeypatch.setattr(solver_mod, "_worker_solve", fake_solve)
    monkeypatch.setattr(solver_mod, "fetch_rinex_ephemeris", fake_fetch)

    ok, _ = solver_mod.solve_session_directory(str(snaps), str(tmp_path / "out"), region="affenwald")
    assert ok
    # Bootstrap stops after the first anchor, so only the >=3-SV snapshots in the
    # first batch are solved; no <3-SV snapshot may reach _worker_solve.
    assert len(solve_calls) >= 1
    assert all(int(f.split("_")[-2]) in (1, 3) for f in solve_calls)
    assert len(eph_calls) == 1


def test_pool_reuse_and_recovery(monkeypatch):
    class Pool:
        def __init__(self, *a, **k):
            self._broken = False
            self.shutdown_called = False

        def shutdown(self, wait=True, cancel_futures=False):
            self.shutdown_called = True

    monkeypatch.setattr(solver_mod, "ProcessPoolExecutor", Pool)
    solver_mod._POOL_CACHE.clear()
    ex1 = solver_mod._get_executor(2, {})
    ex2 = solver_mod._get_executor(2, {})
    assert ex1 is ex2
    ex1._broken = True
    ex3 = solver_mod._get_executor(2, {})
    assert ex3 is not ex1

    class OtherPool(Pool):
        pass

    monkeypatch.setattr(solver_mod, "ProcessPoolExecutor", OtherPool)
    ex4 = solver_mod._get_executor(2, {})
    assert ex4 is not ex3


def test_cancel_on_exception(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_mod, "_available_cpus", lambda: 2)
    monkeypatch.setattr(solver_mod, "GUIDED_CHUNK_PER_WORKER", 2)
    snaps = _make_snaps(tmp_path, 8)
    state = {"fail": False}

    def fake_snapshot(task):
        fname = os.path.basename(task["filepath"])
        idx = int(fname.split("_")[-2])
        if state["fail"] and idx == 5:
            raise RuntimeError("boom")
        dets = _dets()
        return {"detections": dets, "sol": _sol(dets, 51.0 + idx * 0.001, 10.0)}

    def fake_solve(task):
        return _sol(task["detections"], 51.0, 10.0)

    monkeypatch.setattr(solver_mod, "_worker_snapshot", fake_snapshot)
    monkeypatch.setattr(solver_mod, "_worker_solve", fake_solve)

    state["fail"] = True
    with pytest.raises(RuntimeError):
        solver_mod.solve_session_directory(str(snaps), str(tmp_path / "out1"), region="affenwald")
    ex = LazyExecutor.instances[-1]
    assert any(f.cancelled for f in ex.tasks)

    state["fail"] = False
    ok, _ = solver_mod.solve_session_directory(str(snaps), str(tmp_path / "out2"), region="affenwald")
    assert ok


def test_counters_and_slimming(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_mod, "_available_cpus", lambda: 2)
    snaps = _make_snaps(tmp_path, 4)
    dets = _dets()

    def fake_snapshot(task):
        return {"detections": dets, "sol": _sol(dets, 51.0, 10.0)}

    def fake_solve(task):
        return _sol(task["detections"], 51.0, 10.0)

    monkeypatch.setattr(solver_mod, "_worker_snapshot", fake_snapshot)
    monkeypatch.setattr(solver_mod, "_worker_solve", fake_solve)

    out = tmp_path / "out"
    ok, _ = solver_mod.solve_session_directory(str(snaps), str(out), region="affenwald")
    assert ok
    import pandas as pd
    csv = pd.read_csv(out / "Track-sdr.csv")
    diag = pd.read_csv(out / "Track-sdr-diagnostics.csv")
    assert len(csv) == 4
    assert (csv["SVs in Use"] == 5).all()
    assert (diag["PRNs"] == "G01 G02 G03 G04 G05").all()
    # The running counter must be monotone and end at the fix count.
    fixes = [p["fixes"] for pbar in DummyTqdm.instances for p in pbar.postfixes if "fixes" in p]
    assert fixes == sorted(fixes)
    assert fixes[-1] == 4


def test_completed_futures_discarded(monkeypatch, tmp_path):
    monkeypatch.setattr(solver_mod, "_available_cpus", lambda: 2)
    snaps = _make_snaps(tmp_path, 4)
    dets = _dets()

    def fake_snapshot(task):
        return {"detections": dets, "sol": _sol(dets, 51.0, 10.0)}

    def fake_solve(task):
        return _sol(task["detections"], 51.0, 10.0)

    monkeypatch.setattr(solver_mod, "_worker_snapshot", fake_snapshot)
    monkeypatch.setattr(solver_mod, "_worker_solve", fake_solve)

    seen = []
    orig_cancel = solver_mod._cancel_pending

    def capture(futs):
        seen.append(set(futs))
        return orig_cancel(futs)

    monkeypatch.setattr(solver_mod, "_cancel_pending", capture)

    ok, _ = solver_mod.solve_session_directory(str(snaps), str(tmp_path / "out"), region="affenwald")
    assert ok
    # Every consumed future must be discarded, so the finally-block sees an empty set.
    assert seen and all(len(s) == 0 for s in seen)
