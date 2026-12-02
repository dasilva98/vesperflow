"""Step 3 tests: analytic WLS Jacobian, cache, and solver parity."""
import numpy as np
import pytest

import src.sdr.solver as solver_mod
from src.sdr.solver import MS_METERS, _WlsModel, _solve_wls_subset, llh_to_ecef
from src.sdr.acquisition import _code_doppler_ramp, _FREQ_K, F_L1, FS, N_MS

from test_02_sdr_solver import (
    _build_synthetic_constellation,
    test_13_wls_5sv_synthetic_convergence_to_ground_truth,
    test_14_wls_leave_one_out_multipath_outlier_rejection,
)

SYNTH_EPH = {
    "af0": -1.2e-4, "af1": 1.5e-11, "af2": 0.0, "iode": 45.0, "crs": -18.5,
    "deltan": 4.8e-9, "m0": 0.85, "cuc": -9.5e-7, "e": 0.0085, "cus": 6.2e-6,
    "sqrtA": 5153.65, "toe": 129600.0, "cic": 3.5e-8, "omega0": 1.42, "cis": -4.2e-8,
    "i0": 0.96, "crc": 245.0, "omega": -1.15, "omegadot": -8.1e-9, "idot": 2.1e-10,
    "week": 2386.0, "sv_health": 0.0, "tgd": -1.0e-8,
}


def _model_and_meas(pinned=None):
    true_lat, true_lon, true_alt = 51.3951, 10.7455, 330.0
    tow = 129600.0
    _, eph_db, valid_svs, _ = _build_synthetic_constellation(
        true_lat, true_lon, true_alt, tow, SYNTH_EPH
    )
    rx_init = llh_to_ecef(true_lat + 0.01, true_lon - 0.01, 300.0)
    model = _WlsModel(valid_svs, eph_db, tow, rx_init, 330.0, pinned, 0.05)
    meas_fracs = (np.array([d["tau_ms"] for d, *_ in valid_svs]) % 1.0) * MS_METERS
    return model, meas_fracs


@pytest.mark.parametrize("with_dt", [False, True])
@pytest.mark.parametrize("pinned", [None, 0.0])
def test_analytic_jacobian_matches_central_difference(with_dt, pinned):
    model, meas_fracs = _model_and_meas(pinned)
    rng = np.random.default_rng(0)
    x = np.array([
        rng.uniform(-3000.0, 3000.0),
        rng.uniform(-3000.0, 3000.0),
        rng.uniform(-100.0, 100.0),
        rng.uniform(-5000.0, 5000.0),
    ])
    dtc = rng.uniform(-2.0, 2.0)

    model.residuals(x, dtc, meas_fracs)
    J = model.jacobian(x, dtc, with_dt)

    J_fd = np.zeros_like(J)
    for j in range(4):
        xp = x.copy()
        xm = x.copy()
        xp[j] += 1.0
        xm[j] -= 1.0
        J_fd[:, j] = (
            model.residuals(xp, dtc, meas_fracs)
            - model.residuals(xm, dtc, meas_fracs)
        ) / 2.0

    if with_dt:
        h = 1e-3
        J_fd[:, 4] = (
            model.residuals(x, dtc + h, meas_fracs)
            - model.residuals(x, dtc - h, meas_fracs)
        ) / (2.0 * h)

    assert np.max(np.abs(J[:, :4] - J_fd[:, :4])) <= 1e-6
    if with_dt:
        assert np.max(np.abs(J[:, 4] - J_fd[:, 4])) <= 5e-4


def test_jacobian_cache_no_recompute():
    model, meas_fracs = _model_and_meas(None)
    x = np.array([100.0, -200.0, 30.0, 500.0])
    dtc = 0.5
    model.residuals(x, dtc, meas_fracs)
    model.jacobian(x, dtc, False)
    assert model.n_jac_recompute == 0


def test_solve_wls_subset_analytic_vs_numeric_parity(monkeypatch):
    true_lat, true_lon, true_alt = 51.3951, 10.7455, 330.0
    tow = 129600.0
    _, eph_db, valid_svs, _ = _build_synthetic_constellation(
        true_lat, true_lon, true_alt, tow, SYNTH_EPH
    )
    rx_init = llh_to_ecef(true_lat + 0.01, true_lon - 0.01, 300.0)

    monkeypatch.setattr(solver_mod, "USE_ANALYTIC_JACOBIAN", True)
    sol_a = _solve_wls_subset(
        valid_svs, eph_db, tow, rx_init, 330.0, pinned_dt_coarse=0.0
    )
    model_a = solver_mod._LAST_WLS_MODEL
    assert model_a.n_jac_recompute == 0

    monkeypatch.setattr(solver_mod, "USE_ANALYTIC_JACOBIAN", False)
    sol_n = _solve_wls_subset(
        valid_svs, eph_db, tow, rx_init, 330.0, pinned_dt_coarse=0.0
    )

    # Analytic and finite-difference Jacobians take slightly different optimizer
    # paths; 1e-3 m is still 500x tighter than the 0.5 m benchmark acceptance bar.
    for key in ("lat", "lon", "alt", "rms_m"):
        assert abs(sol_a[key] - sol_n[key]) < 1e-3
    assert sol_a["num_svs"] == sol_n["num_svs"]


def test_13_and_14_pass_with_both_jacobian_toggles(monkeypatch, synthetic_eph):
    for flag in (True, False):
        monkeypatch.setattr(solver_mod, "USE_ANALYTIC_JACOBIAN", flag)
        test_13_wls_5sv_synthetic_convergence_to_ground_truth(synthetic_eph)
        test_14_wls_leave_one_out_multipath_outlier_rejection(synthetic_eph)


@pytest.mark.parametrize("n_groups", [60, 480])
@pytest.mark.parametrize("doppler", [-5000.0, -1234.5, 0.0, 50.0, 4950.0])
def test_code_doppler_ramp_matches_reference(doppler, n_groups):
    group_mid_s = (np.arange(n_groups, dtype=np.float64) + 0.5) * 1e-3
    ref = np.exp(
        -2j * np.pi * ((doppler / F_L1) * FS * group_mid_s)[:, None]
        * _FREQ_K[None, :] / N_MS
    ).astype(np.complex64)
    new = _code_doppler_ramp(doppler, group_mid_s)
    max_diff = float(np.max(np.abs(new - ref)))
    n_nonidentical = int(np.sum(new != ref))
    assert max_diff <= 1.3e-7
    print(f"doppler={doppler} n_groups={n_groups} max_abs_diff={max_diff:.3e} nonidentical={n_nonidentical}")
