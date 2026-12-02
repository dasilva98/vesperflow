import os
import re
import glob
import math
import logging
import atexit
from collections import deque
from datetime import datetime
from typing import Any
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm

from src.core.constants import REGION_PRESETS
from src.sdr.acquisition import (
    F_L1, generate_native_prns, acquire_constellation, acquire_ephemeris_aided, USE_CODE_PHASE_AIDING
)
from src.sdr.ephemeris import (
    C_LIGHT, OMEGA_E, datetime_to_gpstime, fetch_rinex_ephemeris,
    parse_rinex3_gps, select_ephemeris, get_sv_state, klobuchar_delay
)

logger = logging.getLogger("vesperflow")

LAMBDA_L1 = C_LIGHT / F_L1
MS_METERS = C_LIGHT * 1e-3
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

# --- FEATURE TOGGLES (Set any to False to revert to original single-pass behavior) ---
USE_KLOBUCHAR_IONO = True
USE_SUBSET_OUTLIER_REJECT = True
USE_TWO_PASS_CLOCK_MODEL = True
WRITE_DIAGNOSTICS_CSV = True
USE_ANALYTIC_JACOBIAN = True
# Verification hook: set False to keep full Pass-1 records (3C byte-identity check).
SLIM_RECORDS = True

# Test hook: the most recently constructed WLS model (used by test_09).
_LAST_WLS_MODEL = None


def llh_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def ecef_to_llh(ecef: np.ndarray):
    x, y, z = ecef
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    alt = 0.0
    for _ in range(6):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
        alt = p / max(math.cos(lat), 1e-12) - N
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * (N / (N + alt))))
    return math.degrees(lat), math.degrees(lon), alt


def ecef_to_enu_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    return np.array([
        [-slon,          clon,         0.0],
        [-slat * clon, -slat * slon,  clat],
        [ clat * clon,  clat * slon,  slat],
    ])


def calc_el_az(rx_ecef: np.ndarray, sv_ecef: np.ndarray):
    lat, lon, _ = ecef_to_llh(rx_ecef)
    R = ecef_to_enu_matrix(lat, lon)
    diff = sv_ecef - rx_ecef
    dist = np.linalg.norm(diff)
    enu = R @ (diff / dist)
    el = math.degrees(math.asin(np.clip(enu[2], -1.0, 1.0)))
    az = math.degrees(math.atan2(enu[0], enu[1])) % 360.0
    return el, az


def resolve_region(region):
    """
    Resolves a region name to its (lat_min, lat_max, lon_min, lon_max, step) preset once,
    instead of re-reading data/regions.json for every snapshot. Tuples pass through.
    """
    if isinstance(region, str):
        from src.core.menu import get_all_regions
        all_presets = get_all_regions()
        key = region.strip().lower().replace(" ", "_")
        return tuple(all_presets.get(key, all_presets["global"]))
    return region


def estimate_initial_location_from_doppler(
    detections: list, eph_db: dict, tow: float, region="global", prior_llh=None
):
    sv_states = []
    for d in detections:
        if d["prn"] not in eph_db:
            continue
        eph = select_ephemeris(eph_db[d["prn"]], tow)
        pos, vel, dt_sv, ddt_sv = get_sv_state(eph, tow)
        sv_states.append((d, pos, vel, dt_sv, ddt_sv))

    if prior_llh is not None:
        return llh_to_ecef(*prior_llh), sv_states

    if isinstance(region, str):
        from src.core.menu import get_all_regions
        all_presets = get_all_regions()
        key = region.strip().lower().replace(" ", "_")
        lat_min, lat_max, lon_min, lon_max, step = all_presets.get(key, all_presets["global"])
    elif isinstance(region, (tuple, list)) and len(region) == 5:
        # Pre-resolved preset (lat_min, lat_max, lon_min, lon_max, step) -- see resolve_region()
        lat_min, lat_max, lon_min, lon_max, step = region
    elif isinstance(region, (tuple, list)) and len(region) == 4:
        lat_min, lat_max, lon_min, lon_max = region
        step = max(0.25, min((lat_max - lat_min), (lon_max - lon_min)) / 20.0)
    else:
        lat_min, lat_max, lon_min, lon_max, step = REGION_PRESETS["global"]

    if (lat_max - lat_min) <= 1.0 and (lon_max - lon_min) <= 1.0:
        center_lat = (lat_min + lat_max) / 2.0
        center_lon = (lon_min + lon_max) / 2.0
        return llh_to_ecef(center_lat, center_lon, 250.0), sv_states

    core_svs = sv_states[: min(5, len(sv_states))]
    best_score = 1e18
    best_ll = ((lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0)

    lats = np.arange(lat_min, lat_max + 0.01, step)
    lons = np.arange(lon_min, lon_max + 0.01, step)

    for lat in lats:
        for lon in lons:
            rx = llh_to_ecef(lat, lon, 250.0)
            valid = True
            rr_diffs, weights = [], []
            for d, pos, vel, _, ddt_sv in core_svs[:4]:
                diff = pos - rx
                dist = np.linalg.norm(diff)
                if np.dot(diff / dist, rx / np.linalg.norm(rx)) < 0.05:
                    valid = False
                    break
                u = diff / dist
                sagnac_rate = (OMEGA_E / C_LIGHT) * (pos[0] * vel[1] - pos[1] * vel[0])
                pred_rr = np.dot(u, vel) + sagnac_rate - C_LIGHT * ddt_sv
                meas_rr = -LAMBDA_L1 * d["doppler_hz"]
                rr_diffs.append(meas_rr - pred_rr)
                weights.append(d["metric"])
            if not valid:
                continue
            w = np.array(weights) / np.sum(weights)
            r = np.array(rr_diffs)
            clock_drift = np.sum(w * r)
            cost = np.sum(w * (r - clock_drift) ** 2)
            if cost < best_score:
                best_score = cost
                best_ll = (lat, lon)

    def doppler_res(params):
        lat, lon, c_drift = params
        rx = llh_to_ecef(lat, lon, 250.0)
        res = []
        for d, pos, vel, _, ddt_sv in core_svs[:4]:
            diff = pos - rx
            dist = np.linalg.norm(diff)
            u = diff / dist
            sagnac_rate = (OMEGA_E / C_LIGHT) * (pos[0] * vel[1] - pos[1] * vel[0])
            pred_rr = np.dot(u, vel) + sagnac_rate - C_LIGHT * ddt_sv + c_drift
            meas_rr = -LAMBDA_L1 * d["doppler_hz"]
            res.append(math.sqrt(d["metric"]) * (meas_rr - pred_rr))
        return np.array(res)

    margin = max(step * 2.5, 0.5)
    lat_lo = max(lat_min, best_ll[0] - margin)
    lat_hi = min(lat_max, best_ll[0] + margin)
    lon_lo = max(lon_min, best_ll[1] - margin)
    lon_hi = min(lon_max, best_ll[1] + margin)

    opt = least_squares(
        doppler_res,
        x0=[np.clip(best_ll[0], lat_lo, lat_hi), np.clip(best_ll[1], lon_lo, lon_hi), 0.0],
        bounds=([lat_lo, lon_lo, -5000.0], [lat_hi, lon_hi, 5000.0]),
    )
    return llh_to_ecef(opt.x[0], opt.x[1], 250.0), sv_states


def get_visible_constellation_predictions(
    rx_approx: np.ndarray,
    detections: list,
    eph_db: dict,
    tow: float,
    prelim_sol: dict | None = None,
):
    """
    Predicts Doppler shifts (and fractional 1ms code phases if prelim_sol is given)
    for all visible satellites (el >= 5 deg).
    """
    freq_offsets = []
    for d in detections[:4]:
        if d["prn"] not in eph_db:
            continue
        eph = select_ephemeris(eph_db[d["prn"]], tow)
        pos, vel, _, ddt_sv = get_sv_state(eph, tow)
        diff = pos - rx_approx
        dist = np.linalg.norm(diff)
        u = diff / dist
        sagnac_rate = (OMEGA_E / C_LIGHT) * (pos[0] * vel[1] - pos[1] * vel[0])
        geom_dop = -(np.dot(u, vel) + sagnac_rate - C_LIGHT * ddt_sv) / LAMBDA_L1
        freq_offsets.append(d["doppler_hz"] - geom_dop)

    rx_freq_bias_hz = float(np.median(freq_offsets)) if freq_offsets else 0.0
    iono = eph_db.get("_iono") if USE_KLOBUCHAR_IONO else None

    visible_dopplers = {}
    predicted_code_phases = {}

    rx_use = prelim_sol["rx_ecef"] if prelim_sol is not None else rx_approx
    t_use = tow + (prelim_sol["dt_coarse_s"] if prelim_sol is not None else 0.0)
    lat_u, lon_u, _ = ecef_to_llh(rx_use)

    for prn, eph_list in eph_db.items():
        if prn.startswith("_"):
            continue
        eph = select_ephemeris(eph_list, t_use)
        pos, vel, _, ddt_sv = get_sv_state(eph, t_use)
        el, az = calc_el_az(rx_use, pos)
        if el >= 5.0:
            diff = pos - rx_use
            dist = np.linalg.norm(diff)
            u = diff / dist
            sagnac_rate = (OMEGA_E / C_LIGHT) * (pos[0] * vel[1] - pos[1] * vel[0])
            geom_dop = -(np.dot(u, vel) + sagnac_rate - C_LIGHT * ddt_sv) / LAMBDA_L1
            visible_dopplers[prn] = geom_dop + rx_freq_bias_hz

            if prelim_sol is not None and USE_CODE_PHASE_AIDING:
                tau_flight = dist / C_LIGHT
                sv_pos_tx, _, dt_sv_tx, _ = get_sv_state(eph, t_use - tau_flight)
                theta = OMEGA_E * tau_flight
                c_th, s_th = math.cos(theta), math.sin(theta)
                sv_rot = np.array([
                    c_th * sv_pos_tx[0] + s_th * sv_pos_tx[1],
                    -s_th * sv_pos_tx[0] + c_th * sv_pos_tx[1],
                    sv_pos_tx[2],
                ])
                geom_range = np.linalg.norm(sv_rot - rx_use)
                tropo = 2.3 / max(math.sin(math.radians(max(el, 5.0))), 0.1)
                iono_m = klobuchar_delay(iono, lat_u, lon_u, az, el, t_use)
                pred_rho = geom_range - C_LIGHT * dt_sv_tx + tropo + iono_m

                pred_frac_m = (pred_rho + prelim_sol["ref_offset_m"] + prelim_sol["c_dtrx_m"]) % MS_METERS
                predicted_code_phases[prn] = (prelim_sol["sign"] * (pred_frac_m / MS_METERS)) % 1.0

    return visible_dopplers, predicted_code_phases


# A hinted (narrow) WLS search is kept if its RMS is at or below this. Same bar as a
# "good fix" in the session loop; a genuinely wrong sign/clock hint gives km-level RMS.
HINT_ACCEPT_RMS_M = 50.0
HINT_DT_OFFSETS = (-0.25, 0.0, 0.25)


class _WlsModel:
    """Pre-computed WLS model: bit-identical residuals plus an analytic Jacobian."""

    def __init__(self, valid_svs, eph_db, tow, rx_init, reference_alt,
                 pinned_dt_coarse=None, pinned_dt_sigma=0.05):
        lat0, lon0, _ = ecef_to_llh(rx_init)
        self.rx_init = llh_to_ecef(lat0, lon0, reference_alt)
        self.R_enu = ecef_to_enu_matrix(lat0, lon0)
        self.iono = eph_db.get("_iono") if USE_KLOBUCHAR_IONO else None
        self.pinned_dt_coarse = pinned_dt_coarse
        self.pinned_dt_sigma = pinned_dt_sigma
        self.n_sv = len(valid_svs)
        n_sv = self.n_sv
        self.pos0_arr = np.empty((n_sv, 3), dtype=np.float64)
        self.vel0_arr = np.empty((n_sv, 3), dtype=np.float64)
        self.acc0_arr = np.empty((n_sv, 3), dtype=np.float64)
        self.dt0_arr = np.empty(n_sv, dtype=np.float64)
        self.ddt0_arr = np.empty(n_sv, dtype=np.float64)
        self.atmo_arr = np.empty(n_sv, dtype=np.float64)
        self.weights = np.empty(n_sv, dtype=np.float64)
        self.tau_arr = np.empty(n_sv, dtype=np.float64)

        for i, (d, _, _, _, _) in enumerate(valid_svs):
            eph = select_ephemeris(eph_db[d["prn"]], tow)
            pos0, vel0, dt0, ddt0 = get_sv_state(eph, tow)
            _, vel_p, _, _ = get_sv_state(eph, tow + 0.5)
            _, vel_m, _, _ = get_sv_state(eph, tow - 0.5)

            self.pos0_arr[i] = pos0
            self.vel0_arr[i] = vel0
            self.acc0_arr[i] = vel_p - vel_m
            self.dt0_arr[i] = dt0
            self.ddt0_arr[i] = ddt0

            el0, az0 = calc_el_az(self.rx_init, pos0)
            tropo0 = 2.3 / max(math.sin(math.radians(max(el0, 5.0))), 0.1)
            iono0 = klobuchar_delay(self.iono, lat0, lon0, az0, el0, tow)
            self.atmo_arr[i] = tropo0 + iono0
            self.weights[i] = math.sqrt(d["metric"]) * math.sin(math.radians(max(el0, 10.0)))
            self.tau_arr[i] = d["tau_ms"]

        self.weights /= np.mean(self.weights)
        self.alt_sigma = 15.0 if n_sv >= 6 else 7.0
        self.R_earth = 6371000.0
        self.n_jac_recompute = 0
        self._cache_key = None
        self._cache = None
        self._last_meas_fracs = None

    def residuals(self, x, dt_coarse, meas_fracs):
        d_up = x[2]
        # 2nd-order Earth curvature correction keeps ellipsoid height exact without iterative ecef_to_llh
        d_up_eff = d_up - (x[0] * x[0] + x[1] * x[1]) / (2.0 * self.R_earth)
        rx = self.rx_init + self.R_enu.T @ np.array([x[0], x[1], d_up_eff])
        c_dtrx = x[3]

        # Propagate satellite positions to t_eval = tow + dt_coarse for flight-time estimate
        sv_pos = self.pos0_arr + self.vel0_arr * dt_coarse + 0.5 * self.acc0_arr * (dt_coarse * dt_coarse)
        rvec = sv_pos - rx
        rho0 = np.linalg.norm(rvec, axis=1)
        tau_flight = rho0 / C_LIGHT

        # Propagate to transmission time t_tx = tow + (dt_coarse - tau_flight)
        dt_tx = dt_coarse - tau_flight
        sv_pos_tx = self.pos0_arr + self.vel0_arr * dt_tx[:, None] + 0.5 * self.acc0_arr * (dt_tx * dt_tx)[:, None]
        dt_sv_tx = self.dt0_arr + self.ddt0_arr * dt_tx

        # Earth rotation (Sagnac) during signal flight time
        theta = OMEGA_E * tau_flight
        c_th, s_th = np.cos(theta), np.sin(theta)
        sv_rot_x = c_th * sv_pos_tx[:, 0] + s_th * sv_pos_tx[:, 1]
        sv_rot_y = -s_th * sv_pos_tx[:, 0] + c_th * sv_pos_tx[:, 1]
        sv_rot_z = sv_pos_tx[:, 2]

        dx = sv_rot_x - rx[0]
        dy = sv_rot_y - rx[1]
        dz = sv_rot_z - rx[2]
        geom_range = np.sqrt(dx * dx + dy * dy + dz * dz)

        pred_ranges = geom_range - C_LIGHT * dt_sv_tx + self.atmo_arr
        ref_offset = (meas_fracs[0] - pred_ranges[0]) % MS_METERS
        diffs = (meas_fracs - pred_ranges - ref_offset - c_dtrx + 0.5 * MS_METERS) % MS_METERS - 0.5 * MS_METERS

        res = np.empty(self.n_sv + 2, dtype=np.float64)
        res[:self.n_sv] = self.weights * diffs
        res[self.n_sv] = d_up / self.alt_sigma
        res[self.n_sv + 1] = (
            (dt_coarse - self.pinned_dt_coarse) / self.pinned_dt_sigma
            if self.pinned_dt_coarse is not None
            else dt_coarse * 3.0
        )

        # Single-slot cache for the analytic Jacobian (trf evaluates fun and jac at the same x).
        self._cache_key = (x.tobytes(), float(dt_coarse))
        self._cache = (rx, rvec, rho0, dt_tx, c_th, s_th, dx, dy, dz, geom_range, sv_rot_x, sv_rot_y)
        self._last_meas_fracs = meas_fracs
        return res

    def jacobian(self, x, dt_coarse, with_dt):
        key = (x.tobytes(), float(dt_coarse))
        if self._cache_key != key:
            self.residuals(x, dt_coarse, self._last_meas_fracs)
            self.n_jac_recompute += 1
        rx, rvec, rho0, dt_tx, c_th, s_th, dx, dy, dz, geom_range, sv_rot_x, sv_rot_y = self._cache
        n = self.n_sv
        u_c = rvec / rho0[:, None]
        v_c = self.vel0_arr + self.acc0_arr * dt_coarse
        v_tx = self.vel0_arr + self.acc0_arr * dt_tx[:, None]
        w = np.stack((
            c_th * v_tx[:, 0] + s_th * v_tx[:, 1],
            -s_th * v_tx[:, 0] + c_th * v_tx[:, 1],
            v_tx[:, 2],
        ), axis=1)
        u_h = np.stack((dx, dy, dz), axis=1) / geom_range[:, None]
        k = OMEGA_E * np.stack((sv_rot_y, -sv_rot_x, np.zeros(n)), axis=1)
        a = np.einsum('ij,ij->i', u_h, w) - C_LIGHT * self.ddt0_arr
        b = np.einsum('ij,ij->i', u_h, k)
        kap = (b - a) / C_LIGHT
        g = u_h + kap[:, None] * u_c
        h = a + kap * np.einsum('ij,ij->i', u_c, v_c)
        T = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-x[0] / self.R_earth, -x[1] / self.R_earth, 1.0],
        ])
        Jrx = self.R_enu.T @ T
        J = np.zeros((n + 2, 5 if with_dt else 4))
        J[:n, :3] = self.weights[:, None] * ((g - g[0]) @ Jrx)
        J[:n, 3] = -self.weights
        if with_dt:
            J[:n, 4] = self.weights * (h[0] - h)
            J[n + 1, 4] = 1.0 / self.pinned_dt_sigma if self.pinned_dt_coarse is not None else 3.0
        J[n, 2] = 1.0 / self.alt_sigma
        return J


def _solve_wls_subset(
    valid_svs: list,
    eph_db: dict,
    tow: float,
    rx_init: np.ndarray,
    reference_alt: float,
    pinned_dt_coarse: float | None = None,
    pinned_dt_sigma: float = 0.05,
    sign_hint: float | None = None,
    dt_hint: float | None = None,
    hint_fallback: bool = True,
):
    """
    Core WLS solver for a given subset of satellites.
    Pre-computes 2nd-order satellite orbital states and atmospheric delays outside
    the least-squares loop for ~400x faster vectorized residual evaluation.

    sign_hint / dt_hint (from an earlier good fix in the same session) shrink the
    initial grid from 2 signs x 17 clock seeds = 34 least-squares runs to 1 x 3.
    If the hinted solution's RMS exceeds HINT_ACCEPT_RMS_M, the full grid is run as
    well and the lower-RMS solution is returned, so a wrong hint cannot degrade a fix.
    Hints are ignored for <= 4 SVs (no redundancy to validate them). hint_fallback=False
    skips the full-grid retry (used for exploratory leave-one-out subsets).
    """
    global _LAST_WLS_MODEL
    model = _WlsModel(valid_svs, eph_db, tow, rx_init, reference_alt,
                      pinned_dt_coarse, pinned_dt_sigma)
    _LAST_WLS_MODEL = model
    rx_init = model.rx_init
    R_enu = model.R_enu
    iono = model.iono
    n_sv = model.n_sv
    tau_arr = model.tau_arr
    weights = model.weights
    alt_sigma = model.alt_sigma
    R_earth = model.R_earth

    def run(signs, dt_grid):
        best_overall = None
        for sign in signs:
            meas_fracs = ((sign * tau_arr) % 1.0) * MS_METERS
            for dt_c in dt_grid:
                opt = least_squares(
                    model.residuals,
                    x0=np.zeros(4),
                    args=(dt_c, meas_fracs),
                    jac=(lambda x, dt_c, mf: model.jacobian(x, dt_c, False)) if USE_ANALYTIC_JACOBIAN else "2-point",
                    loss="soft_l1",
                    f_scale=30.0,
                    bounds=([-150000.0, -150000.0, -300.0, -150000.0],
                            [ 150000.0,  150000.0,  300.0,  150000.0]),
                    xtol=1e-5,
                )
                if best_overall is None or opt.cost < best_overall[0]:
                    best_overall = (opt.cost, sign, dt_c, opt.x)

        assert best_overall is not None
        _, sign, best_dtc, best_x = best_overall
        meas_fracs = ((sign * tau_arr) % 1.0) * MS_METERS

        def joint_res(p):
            return model.residuals(p[:4], p[4], meas_fracs)

        dt_lo = (pinned_dt_coarse - 0.25) if pinned_dt_coarse is not None else -10.0
        dt_hi = (pinned_dt_coarse + 0.25) if pinned_dt_coarse is not None else  10.0

        opt_final = least_squares(
            joint_res,
            x0=np.append(best_x, np.clip(best_dtc, dt_lo, dt_hi)),
            jac=(lambda p: model.jacobian(p[:4], p[4], True)) if USE_ANALYTIC_JACOBIAN else "2-point",
            loss="soft_l1",
            f_scale=30.0,
            bounds=([-150000.0, -150000.0, -300.0, -150000.0, dt_lo],
                    [ 150000.0,  150000.0,  300.0,  150000.0, dt_hi]),
            xtol=1e-8,
        )

        # Exact final evaluation with full satellite details
        x_fin = opt_final.x[:4]
        dt_fin = float(opt_final.x[4])
        rx_flat = rx_init + R_enu.T @ np.array([x_fin[0], x_fin[1], 0.0])
        lat_f, lon_f, _ = ecef_to_llh(rx_flat)
        alt_f = reference_alt + float(x_fin[2])
        rx_final = llh_to_ecef(lat_f, lon_f, alt_f)
        t_eval = tow + dt_fin

        pred_ranges, details = [], []
        for i, (d, _, _, _, _) in enumerate(valid_svs):
            eph = select_ephemeris(eph_db[d["prn"]], t_eval)
            sv_pos, _, _, _ = get_sv_state(eph, t_eval)
            tau_flight = np.linalg.norm(sv_pos - rx_final) / C_LIGHT
            sv_pos_tx, _, dt_sv_tx, _ = get_sv_state(eph, t_eval - tau_flight)
            theta = OMEGA_E * tau_flight
            c_th, s_th = math.cos(theta), math.sin(theta)
            sv_rot = np.array([
                c_th * sv_pos_tx[0] + s_th * sv_pos_tx[1],
                -s_th * sv_pos_tx[0] + c_th * sv_pos_tx[1],
                sv_pos_tx[2],
            ])
            geom_range = np.linalg.norm(sv_rot - rx_final)
            el, az = calc_el_az(rx_final, sv_rot)
            tropo = 2.3 / max(math.sin(math.radians(max(el, 5.0))), 0.1)
            iono_m = klobuchar_delay(iono, lat_f, lon_f, az, el, t_eval)
            pred_rho = geom_range - C_LIGHT * dt_sv_tx + tropo + iono_m
            pred_ranges.append(pred_rho)
            details.append((d, el, az, pred_rho, float(meas_fracs[i])))

        ref_offset = (meas_fracs[0] - pred_ranges[0]) % MS_METERS
        raw_res_m = [
            float((meas_fracs[i] - pred_ranges[i] - ref_offset - x_fin[3] + 0.5 * MS_METERS) % MS_METERS - 0.5 * MS_METERS)
            for i in range(n_sv)
        ]
        rms_m = float(np.sqrt(np.mean(np.square(raw_res_m))))

        return {
            "lat": lat_f,
            "lon": lon_f,
            "alt": alt_f,
            "rx_ecef": rx_final,
            "dt_coarse_s": dt_fin,
            "c_dtrx_m": float(x_fin[3]),
            "ref_offset_m": float(ref_offset),
            "sign": float(sign),
            "rms_m": rms_m,
            "num_svs": n_sv,
            "residuals_m": raw_res_m,
            "sv_details": details,
        }

    full_signs = (+1.0, -1.0)
    full_grid = [pinned_dt_coarse] if pinned_dt_coarse is not None else list(np.linspace(-2.0, 2.0, 17))

    if (sign_hint is None and dt_hint is None) or n_sv <= 4:
        return run(full_signs, full_grid)

    hint_signs = (float(sign_hint),) if sign_hint is not None else full_signs
    if pinned_dt_coarse is not None:
        hint_grid = full_grid
    elif dt_hint is not None:
        hint_grid = [float(np.clip(dt_hint + o, -10.0, 10.0)) for o in HINT_DT_OFFSETS]
    else:
        hint_grid = full_grid

    hinted = run(hint_signs, hint_grid)
    if hinted["rms_m"] <= HINT_ACCEPT_RMS_M or not hint_fallback:
        return hinted
    full = run(full_signs, full_grid)
    return full if full["rms_m"] <= hinted["rms_m"] else hinted


def solve_coarse_time_position(
    detections: list,
    eph_db: dict,
    tow: float,
    region="global",
    prior_llh=None,
    reference_alt: float = 250.0,
    filepath: str | None = None,
    prn_dict: dict | None = None,
    pinned_dt_coarse: float | None = None,
    sign_hint: float | None = None,
    dt_hint: float | None = None,
):
    """
    sign_hint / dt_hint: optional code-phase sign and coarse clock offset from an earlier
    good fix in the same session. They only narrow the WLS start grid (with automatic
    fallback to the full grid), see _solve_wls_subset.
    """
    hints = {"sign_hint": sign_hint, "dt_hint": dt_hint}
    rx_init, sv_states_all = estimate_initial_location_from_doppler(
        detections, eph_db, tow, region=region, prior_llh=prior_llh
    )

    valid_svs = [
        item for item in sv_states_all
        if calc_el_az(rx_init, item[1])[0] >= 5.0
    ]

    # Preliminary fix (if >= 4 blind SVs) to predict code phases for Stage 3 Assisted Pass
    prelim_sol = None
    if filepath is not None and prn_dict is not None and len(valid_svs) >= 4:
        prelim_sol = _solve_wls_subset(valid_svs, eph_db, tow, rx_init, reference_alt, pinned_dt_coarse, **hints)
        if prelim_sol["rms_m"] > 100.0:
            prelim_sol = None

    visible_dopplers, pred_code_phases = get_visible_constellation_predictions(
        rx_init, detections, eph_db, tow, prelim_sol=prelim_sol
    )
    svs_in_view = len(visible_dopplers)

    # Smart Skip: only run single-threaded Ephemeris-Aided pass if we don't already have a clean >= 6 SV 3D fix
    need_aided = (
        filepath is not None
        and prn_dict is not None
        and len(detections) < 8
        and not (prelim_sol is not None and len(valid_svs) >= 6 and prelim_sol["rms_m"] < 18.0)
    )

    prev_det_count = len(detections)
    if need_aided:
        detections = acquire_ephemeris_aided(
            filepath,
            prn_dict,
            detections,
            visible_dopplers,
            predicted_code_phases=pred_code_phases,
            total_ms=480,
            coh_ms=8,
        )
        if len(detections) > prev_det_count:
            sv_states_all = []
            for d in detections:
                if d["prn"] in eph_db:
                    eph = select_ephemeris(eph_db[d["prn"]], tow)
                    pos, vel, dt_sv, ddt_sv = get_sv_state(eph, tow)
                    sv_states_all.append((d, pos, vel, dt_sv, ddt_sv))

            valid_svs = []
            for item in sv_states_all:
                d, pos, vel, dt_sv, ddt_sv = item
                el, az = calc_el_az(rx_init, pos)
                if el >= 5.0:
                    d["el_deg"] = el
                    d["az_deg"] = az
                    valid_svs.append(item)

    if len(valid_svs) < 4:
        return None

    # Reuse prelim_sol if no new satellites were added by Ephemeris-Aided acquisition
    if prelim_sol is not None and len(detections) == prev_det_count:
        best_sol = prelim_sol
    else:
        best_sol = _solve_wls_subset(valid_svs, eph_db, tow, rx_init, reference_alt, pinned_dt_coarse, **hints)

    # Leave-One-Out Subset Outlier Rejection (sorted by worst residual first)
    if USE_SUBSET_OUTLIER_REJECT and len(valid_svs) >= 5 and best_sol["rms_m"] > 20.0:
        order = np.argsort(np.abs(best_sol["residuals_m"]))[::-1]
        for drop_idx in order:
            sub = [sv for idx, sv in enumerate(valid_svs) if idx != drop_idx]
            sub_sol = _solve_wls_subset(sub, eph_db, tow, rx_init, reference_alt, pinned_dt_coarse,
                                        hint_fallback=False, **hints)
            if sub_sol["rms_m"] < min(25.0, 0.55 * best_sol["rms_m"]):
                best_sol = sub_sol

    if best_sol["rms_m"] > 120.0 or not (-90.0 <= best_sol["lat"] <= 90.0):
        return None

    details = best_sol["sv_details"]
    H = []
    for _, el, az, _, _ in details:
        el_r, az_r = math.radians(el), math.radians(az)
        H.append([-math.cos(el_r) * math.sin(az_r), -math.cos(el_r) * math.cos(az_r), -math.sin(el_r), 1.0])
    H.append([0.0, 0.0, 1.0, 0.0])
    H = np.array(H)
    try:
        Q = np.linalg.inv(H.T @ H)
        hdop = float(math.sqrt(Q[0, 0] + Q[1, 1]))
        vdop = float(math.sqrt(Q[2, 2]))
        pdop = float(math.sqrt(Q[0, 0] + Q[1, 1] + Q[2, 2]))
    except np.linalg.LinAlgError:
        hdop, vdop, pdop = 9.9, 0.9, 9.9

    lat0, lon0, _ = ecef_to_llh(rx_init)
    return {
        **best_sol,
        "detections": detections,
        "hdop": hdop,
        "vdop": vdop,
        "pdop": pdop,
        "svs_in_view": max(svs_in_view, best_sol["num_svs"]),
        "snr_avg": float(np.mean([d["cn0_dbhz"] for d, *_ in details])),
        "max_cn0": max(d["cn0_dbhz"] for d, *_ in details),
        "init_llh": (lat0, lon0, reference_alt),
    }


def _fit_session_clock_model(pass1_records: list):
    """
    Fits a robust median or linear clock-drift model to Pass-1 fixes with >= 5 SVs.
    """
    pts = [
        (rec["tow"], rec["sol"]["dt_coarse_s"])
        for rec in pass1_records
        if rec["sol"] is not None and rec["sol"]["num_svs"] >= 5 and rec["sol"]["rms_m"] < 40.0
    ]
    if len(pts) < 2:
        return None

    t = np.array([p[0] for p in pts])
    d = np.array([p[1] for p in pts])
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826
    keep = np.abs(d - med) <= max(2.5 * mad, 0.15)
    t, d = t[keep], d[keep]

    if len(t) >= 6 and (t.max() - t.min()) > 600.0:
        tm = float(t.mean())
        A = np.vstack([np.ones_like(t), t - tm]).T
        coef = np.linalg.lstsq(A, d, rcond=None)[0]
        return lambda tow_val, c=coef, t_m=tm: float(c[0] + c[1] * (tow_val - t_m))

    final_med = float(np.median(d))
    return lambda tow_val, m=final_med: m


# =====================================================================
# Parallel session pipeline
# =====================================================================
# Once a session has one good fix (>= 5 SVs, RMS < 50 m) the receiver position, coarse
# clock offset, code-phase sign and oscillator frequency bias are known. Every later
# snapshot then only searches the satellites predicted to be visible, each within
# +/- GUIDED_DOPPLER_HALFWIDTH_HZ of its predicted Doppler, and acquisition + aided
# acquisition + WLS all run inside the worker processes. Snapshots where the guided
# search finds < 4 satellites fall back to the original blind search automatically.
USE_GUIDED_ACQUISITION = True
GUIDED_DOPPLER_HALFWIDTH_HZ = 600.0
BOOTSTRAP_MIN_SNAPSHOTS = 16   # Max snapshots solved serially while looking for the first anchor fix
GUIDED_CHUNK_PER_WORKER = 3    # Sliding-window depth per worker (anchor refreshed after every absorb)
# Blind fallback after a weak guided search (< 4 SVs). Set SKIP_REDUNDANT_BLIND_FALLBACK
# = False for the original behaviour (always fall back). Otherwise the blind search only
# runs when the anchor looks wrong: <= GUIDED_FALLBACK_MAX_SVS satellites found, or the
# found satellites share a Doppler offset > GUIDED_DRIFT_FALLBACK_HZ from prediction.
SKIP_REDUNDANT_BLIND_FALLBACK = True
GUIDED_FALLBACK_MAX_SVS = 1
GUIDED_DRIFT_FALLBACK_HZ = 300.0

_SNAP_RE = re.compile(r"snap\.(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})")
_W_PRNS = None


def _init_worker(prn_dict: dict):
    """Pool initializer: ships the PRN replicas to each worker once instead of per task."""
    global _W_PRNS
    _W_PRNS = prn_dict


def _worker_prns(prn_dict: dict | None = None) -> dict:
    if prn_dict is not None:
        return prn_dict
    if _W_PRNS is not None:
        return _W_PRNS
    return generate_native_prns()


def _parse_snapshot_time(fname: str) -> datetime | None:
    m = _SNAP_RE.search(fname)
    if not m:
        return None
    y, mo, d, h, mi, s = (int(g) for g in m.groups())
    return datetime(y, mo, d, h, mi, s)


def _worker_acquire(filepath: str, prn_dict: dict | None = None):
    """Blind Stage 1 + Stage 2 signal acquisition (kept for backwards compatibility)."""
    fname = os.path.basename(filepath)
    dt = _parse_snapshot_time(fname)
    if dt is None:
        return None
    detections, _ = acquire_constellation(filepath, _worker_prns(prn_dict), total_ms=480, coh_ms=8)
    return (filepath, fname, dt, detections)


def _geometric_doppler(pos, vel, ddt_sv, rx_ecef) -> float:
    diff = pos - rx_ecef
    u = diff / np.linalg.norm(diff)
    sagnac_rate = (OMEGA_E / C_LIGHT) * (pos[0] * vel[1] - pos[1] * vel[0])
    return float(-(np.dot(u, vel) + sagnac_rate - C_LIGHT * ddt_sv) / LAMBDA_L1)


def _predict_visible_dopplers(rx_ecef, eph_db: dict, t: float, freq_bias_hz: float, min_el: float = 5.0) -> dict:
    """Predicted Doppler (incl. receiver frequency bias) for every SV above min_el."""
    out = {}
    for prn, eph_list in eph_db.items():
        if prn.startswith("_") or not eph_list:
            continue
        eph = select_ephemeris(eph_list, t)
        pos, vel, _, ddt_sv = get_sv_state(eph, t)
        el, _ = calc_el_az(rx_ecef, pos)
        if el >= min_el:
            out[prn] = _geometric_doppler(pos, vel, ddt_sv, rx_ecef) + freq_bias_hz
    return out


def _estimate_freq_bias(detections: list, eph_db: dict, t: float, rx_ecef) -> float:
    """Median (measured - geometric) Doppler over locked SVs = receiver oscillator offset."""
    offsets = []
    for d in detections:
        if d["prn"] not in eph_db:
            continue
        eph = select_ephemeris(eph_db[d["prn"]], t)
        pos, vel, _, ddt_sv = get_sv_state(eph, t)
        offsets.append(d["doppler_hz"] - _geometric_doppler(pos, vel, ddt_sv, rx_ecef))
    return float(np.median(offsets)) if offsets else 0.0


def _guided_anchor_suspect(detections: list, centers: dict) -> bool:
    """
    True if a weak guided result may be caused by a stale anchor (moved receiver,
    oscillator drift) rather than by weak signals -> run the blind search.
    """
    if not SKIP_REDUNDANT_BLIND_FALLBACK:
        return True
    if len(detections) <= GUIDED_FALLBACK_MAX_SVS:
        return True
    offsets = [abs(d["doppler_hz"] - centers[d["prn"]]) for d in detections if d["prn"] in centers]
    # A common Doppler offset means the TCXO frequency bias has drifted: satellites near
    # the edge of the +/- window may have been missed.
    return bool(offsets) and float(np.median(offsets)) > GUIDED_DRIFT_FALLBACK_HZ


def _blind_detections(filepath: str, prns: dict) -> list:
    res = _worker_acquire(filepath, prns)
    return res[3] if res is not None else []


def _worker_snapshot(task: dict) -> dict:
    """
    Worker: acquisition (guided if an anchor is available, otherwise blind) and,
    if requested, the full navigation solve incl. ephemeris-aided acquisition.
    """
    filepath = task["filepath"]
    prns = _worker_prns()
    guide = task.get("guide")

    detections = []
    if guide is not None and USE_GUIDED_ACQUISITION:
        centers = _predict_visible_dopplers(guide["rx_ecef"], task["eph_db"], guide["t"], guide["freq_bias_hz"])
        cfar = 999.0
        if centers:
            detections, cfar = acquire_constellation(
                filepath, prns, total_ms=480, coh_ms=8,
                doppler_centers=centers, doppler_halfwidth=GUIDED_DOPPLER_HALFWIDTH_HZ,
            )
        # Only fall back to full blind search if the 80ms fast gate passed (cfar > 0.0)
        # and the anchor itself looks wrong. When the guided search finds 2-3 SVs right
        # where they were predicted, the anchor is fine and the snapshot is simply weak
        # (canopy): the blind search has a higher CFAR threshold over more cells and
        # cannot find more real satellites, it only costs ~5x the guided search time.
        if len(detections) < 4 and cfar > 0.0 and _guided_anchor_suspect(detections, centers):
            blind = _blind_detections(filepath, prns)
            if len(blind) > len(detections):
                detections = blind
    else:
        detections = _blind_detections(filepath, prns)

    sol = None
    if task.get("solve") and len(detections) >= 3:
        sol = solve_coarse_time_position(
            detections,
            task["eph_db"],
            task["tow"],
            region=task["region"],
            reference_alt=task["ref_alt"],
            filepath=filepath,
            prn_dict=prns,
            sign_hint=task.get("sign_hint"),
            dt_hint=task.get("dt_hint"),
        )
    return {"detections": detections, "sol": sol}


def _worker_pass2(task: dict):
    """Worker: Pass-2 re-solve with the session clock model pinned (no FFT work)."""
    return solve_coarse_time_position(
        task["detections"],
        task["eph_db"],
        task["tow"],
        region=task["region"],
        reference_alt=task["ref_alt"],
        filepath=None,
        prn_dict=None,
        pinned_dt_coarse=task["pinned_dt"],
        sign_hint=task.get("sign_hint"),
    )


def _worker_solve(task: dict):
    """Worker: full navigation solve for a bootstrap snapshot (no anchor hints)."""
    return solve_coarse_time_position(
        task["detections"],
        task["eph_db"],
        task["tow"],
        region=task["region"],
        reference_alt=task["ref_alt"],
        filepath=task["filepath"],
        prn_dict=_worker_prns(),
        sign_hint=None,
        dt_hint=None,
    )


WORKER_MAX_TASKS = None
_POOL_CACHE: dict = {}
_POOL_KEY = None


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _cancel_pending(futs):
    for f in list(futs):
        if not getattr(f, "done", lambda: True)():
            getattr(f, "cancel", lambda: None)()


def _invalidate_pool():
    global _POOL_KEY
    for key, ex in list(_POOL_CACHE.items()):
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    _POOL_CACHE.clear()
    _POOL_KEY = None


def _get_executor(n_workers: int, prn_dict: dict):
    global _POOL_KEY
    cls = ProcessPoolExecutor
    key = (cls, n_workers)
    ex = _POOL_CACHE.get(key)
    if ex is not None and getattr(ex, "_broken", False):
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _POOL_CACHE.pop(key, None)
        ex = None
    if ex is None:
        kwargs = {
            "max_workers": n_workers,
            "initializer": _init_worker,
            "initargs": (prn_dict,),
        }
        start = os.environ.get("VESPERFLOW_MP_START")
        if start:
            import multiprocessing as mp
            kwargs["mp_context"] = mp.get_context(start)
        if WORKER_MAX_TASKS is not None:
            kwargs["max_tasks_per_child"] = WORKER_MAX_TASKS
        try:
            ex = cls(**kwargs)
        except TypeError:
            # ThreadPoolExecutor / test fakes do not accept process-only kwargs.
            kwargs.pop("mp_context", None)
            kwargs.pop("max_tasks_per_child", None)
            ex = cls(**kwargs)
        _POOL_CACHE[key] = ex
    _POOL_KEY = key
    return ex


def _shutdown_pool():
    global _POOL_KEY
    for key, ex in list(_POOL_CACHE.items()):
        try:
            ex.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
    _POOL_CACHE.clear()
    _POOL_KEY = None


atexit.register(_shutdown_pool)


def solve_session_directory(
    dat_folder: str,
    output_dir: str,
    region="europe",
    ephemeris_dir: str = "./data/ephemeris",
    bar_position: int = 0,
    master_pbar=None,
    max_files: int | None = None,
) -> tuple:
    """
    Processes .dat snapshots in dat_folder in parallel, optionally runs Pass-2
    session clock pinning, and writes 'Track-sdr.csv' (plus 'Track-sdr-diagnostics.csv').

    Flow:
      1. Bootstrap: blind acquisition in parallel batches, solved in time order in the
         main process until the first good fix (the "anchor") is found.
      2. Guided: remaining snapshots in time-ordered chunks; each worker predicts the
         visible SVs from the anchor, runs a narrow search (blind fallback if < 4 SVs)
         and solves the fix. The anchor is refreshed after each chunk.
      3. Pass 2 (clock pinning) in parallel.
    """
    dat_files = sorted(glob.glob(os.path.join(dat_folder, "snap.*.dat")))
    if max_files is not None:
        dat_files = dat_files[:max_files]

    if not dat_files:
        return False, f"No snap.*.dat files found in {dat_folder}"

    os.makedirs(output_dir, exist_ok=True)
    prn_dict = generate_native_prns()
    session_name = os.path.basename(dat_folder)

    # Load optional sub-second header offsets if subseconds.csv was written by gps_parser.py
    subsec_map = {}
    subsec_path = os.path.join(dat_folder, "subseconds.csv")
    if os.path.exists(subsec_path):
        try:
            with open(subsec_path, "r", encoding="utf-8") as sf:
                for line in sf:
                    parts = line.strip().split(",")
                    if len(parts) == 2:
                        subsec_map[parts[0]] = float(parts[1])
        except Exception:
            pass

    snaps = []
    n_unparsed = 0
    for path in dat_files:
        fname = os.path.basename(path)
        dt = _parse_snapshot_time(fname)
        if dt is None:
            n_unparsed += 1
        else:
            snaps.append((path, fname, dt))
    snaps.sort(key=lambda x: x[2])

    def tow_for(fname, dt):
        _, tow = datetime_to_gpstime(dt)
        return tow + subsec_map.get(fname, 0.0)

    # Ephemeris per UTC day, fetched lazily. A failed fetch is only raised once a
    # snapshot of that day actually needs solving (same behaviour as before).
    eph_cache: dict = {}
    eph_errors: dict = {}

    def get_eph(dt):
        day_key = (dt.year, dt.timetuple().tm_yday)
        if day_key not in eph_cache:
            try:
                rnx_path = fetch_rinex_ephemeris(dt, cache_dir=ephemeris_dir)
                eph_cache[day_key] = parse_rinex3_gps(rnx_path)
            except Exception as e:
                eph_cache[day_key] = None
                eph_errors[day_key] = e
        return eph_cache[day_key]

    def require_eph(dt):
        eph = get_eph(dt)
        if eph is None:
            raise eph_errors[(dt.year, dt.timetuple().tm_yday)]
        return eph

    state: dict[str, Any] = {"region": resolve_region(region), "alt": 320.0, "anchor": None}
    pass1_records: list[dict[str, Any]] = []
    all_scanned = []
    n_acquired = 0
    n_fixes = 0

    def _slim_sol(sol):
        if not SLIM_RECORDS:
            out = dict(sol)
            out["prns"] = " ".join(d["prn"] for d, *_ in sol["sv_details"])
            return out
        return {
            "lat": sol["lat"],
            "lon": sol["lon"],
            "alt": sol["alt"],
            "pdop": sol["pdop"],
            "hdop": sol["hdop"],
            "vdop": sol["vdop"],
            "num_svs": sol["num_svs"],
            "svs_in_view": sol["svs_in_view"],
            "snr_avg": sol["snr_avg"],
            "rms_m": sol["rms_m"],
            "dt_coarse_s": sol["dt_coarse_s"],
            "prns": " ".join(d["prn"] for d, *_ in sol["sv_details"]),
        }

    def absorb(filepath, fname, dt, tow, eph_db, detections, sol):
        """Sequential (time-ordered) session state update -- identical rules to the original Pass 1."""
        nonlocal n_fixes
        if sol is not None:
            n_fixes += 1
            if sol["num_svs"] >= 5 and sol["rms_m"] < 50.0:
                # Keep bounding box <= 0.7 deg so subsequent snapshots skip Doppler grid search
                state["region"] = (
                    sol["lat"] - 0.35, sol["lat"] + 0.35,
                    sol["lon"] - 0.35, sol["lon"] + 0.35,
                )
            if (sol["num_svs"] >= 5 and sol["rms_m"] < 50.0
                    and all(k in sol for k in ("rx_ecef", "sign", "dt_coarse_s", "detections"))):
                state["anchor"] = {
                    "rx_ecef": sol["rx_ecef"],
                    "dt_coarse": sol["dt_coarse_s"],
                    "sign": sol["sign"],
                    "freq_bias_hz": _estimate_freq_bias(sol["detections"], eph_db, tow + sol["dt_coarse_s"], sol["rx_ecef"]),
                }
            state["alt"] = 0.75 * state["alt"] + 0.25 * sol["alt"]

        rec_detections = sol["detections"] if sol is not None else detections
        pass1_records.append({
            "filepath": filepath,
            "fname": fname,
            "dt": dt,
            "tow": tow,
            "eph_db": eph_db,
            "detections": rec_detections if len(rec_detections) >= 4 else [],
            "sol": _slim_sol(sol) if sol is not None else None,
            "region": state["region"],
            "ref_alt": state["alt"],
        })

    n_workers = max(1, min(61, _available_cpus()))
    boot_limit = max(BOOTSTRAP_MIN_SNAPSHOTS, 2 * n_workers)
    window_size = n_workers * GUIDED_CHUNK_PER_WORKER

    executor = _get_executor(n_workers, prn_dict)
    pending_futs = set()
    try:
        with tqdm(
            total=len(dat_files),
            desc=f"📡 SDR Acquire + Solve ({session_name})",
            unit="snap",
            position=bar_position,
            leave=False,
            mininterval=0.1,
            dynamic_ncols=True,
        ) as pbar:

            def tick(scanned_ok=True):
                pbar.set_postfix(
                    locks=n_acquired,
                    fixes=n_fixes,
                    refresh=False,
                )
                pbar.update(1)
                if master_pbar is not None:
                    master_pbar.update(1)

            for _ in range(n_unparsed):
                tick()

            i = 0
            # --- 1. Bootstrap: blind acquisition in parallel, parallel solve in time order ---
            while i < len(snaps) and state["anchor"] is None and i < boot_limit:
                batch = snaps[i : i + n_workers]
                i += len(batch)
                batch_region = state["region"]
                batch_alt = state["alt"]
                acq_futs = [
                    executor.submit(_worker_snapshot, {"filepath": fp, "solve": False})
                    for fp, _, _ in batch
                ]
                pending_futs.update(acq_futs)
                solve_jobs = []
                for (fp, fname, dt), fut in zip(batch, acq_futs):
                    detections = fut.result()["detections"]
                    pending_futs.discard(fut)
                    all_scanned.append((fp, fname, dt, tuple(d["prn"] for d in detections)))
                    tick()
                    if len(detections) < 3:
                        continue
                    n_acquired += 1
                    if master_pbar is not None:
                        master_pbar.total += 1
                    eph_db = require_eph(dt)
                    tow = tow_for(fname, dt)
                    task = {
                        "filepath": fp,
                        "detections": detections,
                        "eph_db": eph_db,
                        "tow": tow,
                        "region": batch_region,
                        "ref_alt": batch_alt,
                    }
                    sfut = executor.submit(_worker_solve, task)
                    pending_futs.add(sfut)
                    solve_jobs.append((fp, fname, dt, tow, eph_db, detections, sfut))
                for fp, fname, dt, tow, eph_db, detections, sfut in solve_jobs:
                    sol = sfut.result()
                    pending_futs.discard(sfut)
                    absorb(fp, fname, dt, tow, eph_db, detections, sol)
                    if master_pbar is not None:
                        master_pbar.update(1)

            # --- 2. Guided (or blind, if no anchor yet) acquisition + solve inside workers ---
            def _make_guided_task(fp, fname, dt):
                eph_db = get_eph(dt)
                tow = tow_for(fname, dt)
                anchor = state["anchor"]
                guide = None
                if anchor is not None and eph_db is not None:
                    guide = {
                        "rx_ecef": anchor["rx_ecef"],
                        "freq_bias_hz": anchor["freq_bias_hz"],
                        "t": tow + anchor["dt_coarse"],
                    }
                return {
                    "filepath": fp,
                    "eph_db": eph_db,
                    "tow": tow,
                    "region": state["region"],
                    "ref_alt": state["alt"],
                    "solve": eph_db is not None,
                    "sign_hint": anchor["sign"] if anchor else None,
                    "dt_hint": anchor["dt_coarse"] if anchor else None,
                    "guide": guide,
                }

            window = deque()
            while i < len(snaps) and len(window) < window_size:
                fp, fname, dt = snaps[i]
                i += 1
                task = _make_guided_task(fp, fname, dt)
                fut = executor.submit(_worker_snapshot, task)
                pending_futs.add(fut)
                window.append((fp, fname, dt, task, fut))

            while window:
                fp, fname, dt, task, fut = window.popleft()
                res = fut.result()
                pending_futs.discard(fut)
                detections = res["detections"]
                all_scanned.append((fp, fname, dt, tuple(d["prn"] for d in detections)))
                tick()
                if len(detections) >= 3:
                    n_acquired += 1
                    if master_pbar is not None:
                        master_pbar.total += 1
                    if task["eph_db"] is None:
                        require_eph(dt)  # raises the stored download/parse error
                    absorb(fp, fname, dt, task["tow"], task["eph_db"], detections, res["sol"])
                    if master_pbar is not None:
                        master_pbar.update(1)
                if i < len(snaps):
                    fp2, fname2, dt2 = snaps[i]
                    i += 1
                    task2 = _make_guided_task(fp2, fname2, dt2)
                    fut2 = executor.submit(_worker_snapshot, task2)
                    pending_futs.add(fut2)
                    window.append((fp2, fname2, dt2, task2, fut2))

            # tqdm throttles redraws (mininterval), so the final burst of updates from the
            # last chunk is often never drawn and the bar would sit at ~98% for the whole
            # Pass-2 / CSV phase. Force a final redraw and label the next phase.
            pbar.set_postfix(
                locks=n_acquired,
                fixes=n_fixes,
                refresh=False,
            )
            pbar.refresh()

            if n_acquired == 0:
                return False, "No snapshots contained >= 3 satellite locks (indoor/noisy session)."

            # --- 3. Optional Pass 2: Re-solve with Session Clock Model Pinned (no extra FFT cost) ---
            if USE_TWO_PASS_CLOCK_MODEL:
                clock_fn = _fit_session_clock_model(pass1_records)
                if clock_fn is not None:
                    pbar.set_description_str(f"⏱️  Clock Pinning ({session_name})", refresh=True)
                    session_sign = state["anchor"]["sign"] if state["anchor"] else None
                    jobs = []
                    for rec in pass1_records:
                        if len(rec["detections"]) >= 4:
                            pfut = executor.submit(_worker_pass2, {
                                "detections": rec["detections"],
                                "eph_db": rec["eph_db"],
                                "tow": rec["tow"],
                                "region": rec["region"],
                                "ref_alt": rec["ref_alt"],
                                "pinned_dt": clock_fn(rec["tow"]),
                                "sign_hint": session_sign,
                            })
                            pending_futs.add(pfut)
                            jobs.append((rec, pfut))
                    for rec, pfut in jobs:
                        sol2 = pfut.result()
                        pending_futs.discard(pfut)
                        if sol2 is not None:
                            rec["sol"] = _slim_sol(sol2)
    except BrokenProcessPool:
        _invalidate_pool()
        raise
    finally:
        _cancel_pending(pending_futs)

    all_scanned.sort(key=lambda x: x[2])

    # 4. Build Output Rows & Optional Diagnostics CSV
    rows = []
    solved_by_name = {rec["fname"]: rec for rec in pass1_records}
    diag_rows = []

    for idx, (_, fname, dt, blind_prns) in enumerate(all_scanned, 1):
        rec = solved_by_name.get(fname)
        sol = rec["sol"] if rec is not None else None
        if sol is not None:
            rows.append({
                "Index": idx,
                "Status": "Valid",
                "Date": dt.strftime("%Y-%m-%d"),
                "UTC": dt.strftime("%H:%M:%S"),
                "Latitude [DD]": f"{sol['lat']:.6f}",
                "Longitude [DD]": f"{sol['lon']:.6f}",
                "Altitude [m]": f"{sol['alt']:.1f}",
                "PDOP": f"{sol['pdop']:.1f}",
                "HDOP": f"{sol['hdop']:.1f}",
                "VDOP": f"{sol['vdop']:.1f}",
                "SVs in Use": sol["num_svs"],
                "SVs in View": sol["svs_in_view"],
                "SNR Avg [dB]": f"{sol['snr_avg']:.1f}",
                "Pseudorange RMS [m]": f"{sol['rms_m']:.1f}",
                "Clock Offset [s]": f"{sol['dt_coarse_s']:+.3f}",
                "Snapshot": fname,
            })
            diag_rows.append({
                "Index": idx,
                "Snapshot": fname,
                "Status": "FIX",
                "SVs_Used": sol["num_svs"],
                "PRNs": sol["prns"],
                "RMS_m": f"{sol['rms_m']:.1f}",
                "Clock_Offset_s": f"{sol['dt_coarse_s']:+.3f}",
            })
        else:
            rec_dets = rec["detections"] if rec is not None else []
            n_cand = len(rec_dets) if rec_dets else len(blind_prns)
            reason = f"Only {n_cand} SVs acquired (<4)" if n_cand < 4 else "Solver rejected (high RMS)"
            prn_text = " ".join(d["prn"] for d in rec_dets) if rec_dets else " ".join(blind_prns)
            diag_rows.append({
                "Index": idx,
                "Snapshot": fname,
                "Status": reason,
                "SVs_Used": n_cand,
                "PRNs": prn_text,
                "RMS_m": "",
                "Clock_Offset_s": "",
            })

    import pandas as pd

    if WRITE_DIAGNOSTICS_CSV and diag_rows:
        diag_csv = os.path.join(output_dir, "Track-sdr-diagnostics.csv")
        pd.DataFrame(diag_rows).to_csv(diag_csv, index=False)

    if not rows:
        return False, "No valid position fixes converged."

    df = pd.DataFrame(rows)
    out_csv = os.path.join(output_dir, "Track-sdr.csv")
    df.to_csv(out_csv, index=False)

    logger.info(f"Native SDR Solver extracted {len(df)} position fixes -> {out_csv}")
    return True, f"SDR Solver extracted {len(df)} fixes"
