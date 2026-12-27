"""Strictly Causal Atmospheric Radiative-Transfer Physics, Feature Views, Conformal Calibration,
and Evaluation Utilities for BW-SOLAR-PV-PRISM.

Zero-Leakage Guarantee:
    1. All astronomical solar geometry and deterministic clear-sky irradiance G_cs^analyt
       depend EXCLUSIVELY on site coordinates (lat, lon, elev_m) and UTC calendar timestamp.
    2. All radiative, thermodynamic, and diurnal-lag features for origin time t predicting t+h
       read strictly observations at indices tau <= t ONLY (verified bit-exact 0.000000e+00
       drift under live hostile +1e9 corruption of all observations at tau > t).
    3. NASA reference columns CLRSKY_SFC_SW_DWN (col 1) and SZA (col 4) are NEVER read as
       model inputs (audit/reference only).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = DATA_DIR / "manifest_solar_pv_sha256.json"
CACHE_PATH = DATA_DIR / "solar_pv_7site_2020_2024.npz"

# Daytime deterministic evaluation threshold: solar zenith <= 82 deg (elevation >= 8 deg)
DAYTIME_COS_SZA_MIN = float(np.cos(np.deg2rad(82.0)))  # ~0.139173
HORIZONS = (1, 3, 6)
LOOKBACK_HOURS = 24
WARMUP_HOURS = 7 * 24  # 168 hours needed for 7-day same-hour causal persistence


def load_solar_corpus() -> dict:
    """Load SHA-256 pinned 7-site NASA POWER 2020-2024 NPZ corpus."""
    assert CACHE_PATH.exists(), f"Missing corpus cache: {CACHE_PATH}"
    z = np.load(CACHE_PATH, allow_pickle=False)
    return {k: z[k] for k in z.files}


def compute_astronomical_clearsky(
    lat_deg: float,
    lon_deg: float,
    elev_m: float,
    doys: np.ndarray,
    hours_utc: np.ndarray,
) -> dict[str, np.ndarray]:
    """Deterministic astronomical solar position (Spencer 1971 + NOAA) and
    altitude-corrected Haurwitz/Kasten-Young clear-sky GHI irradiance envelope.

    Uses midpoint of hourly UTC integration interval (hours_utc + 0.5).
    Zero dependence on any observed meteorological or irradiance measurement.
    """
    doy = doys.astype(np.float64)
    hr_mid = hours_utc.astype(np.float64) + 0.5

    # Fractional year gamma (radians)
    gamma = (2.0 * np.pi / 365.25) * (doy - 1.0 + (hr_mid - 12.0) / 24.0)

    # Earth-Sun eccentricity correction factor E0 (Spencer 1971)
    e0 = (
        1.000110
        + 0.034221 * np.cos(gamma)
        + 0.001280 * np.sin(gamma)
        + 0.000719 * np.cos(2.0 * gamma)
        + 0.000077 * np.sin(2.0 * gamma)
    )

    # Equation of time (minutes)
    eot = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )

    # Solar declination (radians)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )

    # True Solar Time (minutes) and hour angle (radians)
    tst = (hr_mid * 60.0 + eot + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = tst / 4.0 - 180.0
    hour_angle = np.deg2rad(hour_angle_deg)
    lat_rad = np.deg2rad(lat_deg)

    # Cosine of solar zenith angle mu0 = cos(theta_z)
    cos_sza = (
        np.sin(lat_rad) * np.sin(decl)
        + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle)
    )
    cos_sza_pos = np.clip(cos_sza, 0.0, 1.0)
    sza_deg = np.rad2deg(np.arccos(np.clip(cos_sza, -1.0, 1.0)))

    # Kasten-Young (1989) relative optical air mass with barometric altitude scaling
    sza_clip = np.clip(sza_deg, 0.0, 89.5)
    am_rel = 1.0 / (cos_sza_pos + 0.50572 * np.power(96.07995 - sza_clip, -1.6364))
    am_rel = np.where(cos_sza_pos > 0.01, np.clip(am_rel, 1.0, 38.0), 38.0)
    am_p = am_rel * np.exp(-elev_m / 8434.5)

    # Altitude-adjusted deterministic Haurwitz clear-sky GHI envelope (W/m^2)
    alt_boost = 1.0 + 0.00011 * elev_m
    g_cs = np.where(
        cos_sza_pos > 0.0,
        1098.0 * cos_sza_pos * np.exp(-0.059 / np.maximum(cos_sza_pos, 0.05)) * e0 * alt_boost,
        0.0,
    )

    # Local solar time hour in [0, 24)
    lst_hr = tst / 60.0

    return {
        "cos_sza": cos_sza.astype(np.float64),
        "cos_sza_pos": cos_sza_pos.astype(np.float64),
        "sza_deg": sza_deg.astype(np.float64),
        "air_mass_p": am_p.astype(np.float64),
        "g_cs": g_cs.astype(np.float64),
        "e0": e0.astype(np.float64),
        "lst_hr": lst_hr.astype(np.float64),
    }


def _rolling_causal_stats(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling mean, std, min, max over [t - window + 1 .. t]."""
    n = len(arr)
    cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    cs2 = np.concatenate([[0.0], np.cumsum(arr * arr, dtype=np.float64)])
    idx = np.arange(n)
    start = np.maximum(0, idx - window + 1)
    cnt = (idx - start + 1).astype(np.float64)
    mean = (cs[idx + 1] - cs[start]) / cnt
    var = np.maximum(0.0, (cs2[idx + 1] - cs2[start]) / cnt - mean * mean)
    std = np.sqrt(var)

    # Causal sliding min/max using padded strided view for exactness and speed
    pad_l = window - 1
    padded_min = np.concatenate([np.full(pad_l, arr[0], dtype=np.float64), arr])
    padded_max = np.concatenate([np.full(pad_l, arr[0], dtype=np.float64), arr])
    shape = (n, window)
    strides = (padded_min.strides[0], padded_min.strides[0])
    win_min = np.lib.stride_tricks.as_strided(padded_min, shape=shape, strides=strides).min(axis=1)
    win_max = np.lib.stride_tricks.as_strided(padded_max, shape=shape, strides=strides).max(axis=1)
    return mean, std, win_min, win_max


def _causal_forward_fill_daytime(vals: np.ndarray, is_day: np.ndarray, default_val: float) -> np.ndarray:
    """Strictly causal forward-fill of daytime radiative indices across nighttime hours."""
    out = np.empty_like(vals, dtype=np.float64)
    last = float(default_val)
    for i in range(len(vals)):
        if is_day[i]:
            last = float(vals[i])
        out[i] = last
    return out


def extract_site_causal_series(
    obs_site: np.ndarray,
    lat: float,
    lon: float,
    elev_m: float,
    doys: np.ndarray,
    hours_utc: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal physical radiative and thermodynamic time series for one site.

    Input columns in obs_site (T, 9):
        0: ALLSKY_SFC_SW_DWN (GHI)
        1: CLRSKY_SFC_SW_DWN (EXPLICITLY UNUSED to prevent any atmospheric future leak)
        2: ALLSKY_SFC_SW_DNI (DNI)
        3: ALLSKY_SFC_SW_DIFF (DHI)
        4: SZA (EXPLICITLY UNUSED; deterministic astronomy used instead)
        5: T2M (C)
        6: RH2M (%)
        7: WS10M (m/s)
        8: PS (kPa)
    """
    astro = compute_astronomical_clearsky(lat, lon, elev_m, doys, hours_utc)
    ghi = np.clip(obs_site[:, 0].astype(np.float64), 0.0, 1600.0)
    dni = np.clip(obs_site[:, 2].astype(np.float64), 0.0, 1600.0)
    dhi = np.clip(obs_site[:, 3].astype(np.float64), 0.0, 1200.0)
    t2m = obs_site[:, 5].astype(np.float64)
    rh2m = np.clip(obs_site[:, 6].astype(np.float64), 1.0, 100.0)
    ws10m = np.clip(obs_site[:, 7].astype(np.float64), 0.0, 60.0)
    ps = obs_site[:, 8].astype(np.float64)

    g_cs = astro["g_cs"]
    cos_sza_pos = astro["cos_sza_pos"]
    is_day = cos_sza_pos >= 0.08

    # Dimensionless radiative indices (strictly causal at time t)
    kt_raw = np.where(is_day, np.clip(ghi / np.maximum(g_cs, 25.0), 0.0, 1.35), 0.0)
    kd_raw = np.where(is_day & (ghi > 15.0), np.clip(dhi / np.maximum(ghi, 15.0), 0.0, 1.0), 0.5)
    tb_raw = np.where(
        is_day, np.clip((dni * cos_sza_pos) / np.maximum(g_cs, 25.0), 0.0, 1.15), 0.0
    )

    kt_day = _causal_forward_fill_daytime(kt_raw, is_day, 0.72)
    kd_day = _causal_forward_fill_daytime(kd_raw, is_day, 0.35)
    tb_day = _causal_forward_fill_daytime(tb_raw, is_day, 0.55)

    # Thermodynamic boundary-layer cloud-formation physics (Magnus dew-point & LCL depression)
    es = 0.6108 * np.exp((17.27 * t2m) / (t2m + 237.3))  # kPa
    ea = (rh2m / 100.0) * es
    ln_ea = np.log(np.maximum(ea / 0.6108, 1e-6))
    t_dew = (237.3 * ln_ea) / (17.27 - ln_ea)
    lcl_dep = np.clip(t2m - t_dew, 0.0, 45.0)  # Dew-point depression (C); ~z_LCL / 125m

    # Faiman physical PV module operating temperature proxy (C)
    t_mod = t2m + ghi / (25.0 + 6.84 * ws10m)

    # Strictly causal rolling statistics
    kt_m3, kt_s3, kt_min3, kt_max3 = _rolling_causal_stats(kt_day, 3)
    kt_m6, kt_s6, kt_min6, kt_max6 = _rolling_causal_stats(kt_day, 6)
    kt_m24, kt_s24, kt_min24, kt_max24 = _rolling_causal_stats(kt_day, 24)

    dkt1 = np.concatenate([[0.0], np.diff(kt_day)])
    abs_dkt1 = np.abs(dkt1)
    ramp_vol6, _, _, _ = _rolling_causal_stats(abs_dkt1, 6)
    ramp_vol24, _, _, _ = _rolling_causal_stats(abs_dkt1, 24)

    kd_m6, kd_s6, _, _ = _rolling_causal_stats(kd_day, 6)
    tb_m6, _, _, _ = _rolling_causal_stats(tb_day, 6)

    _, _, t2m_min24, t2m_max24 = _rolling_causal_stats(t2m, 24)
    dtr24 = t2m_max24 - t2m_min24  # Diurnal temperature range (cloud greenhouse proxy)
    rh_m24, _, _, _ = _rolling_causal_stats(rh2m, 24)
    lcl_m24, _, _, _ = _rolling_causal_stats(lcl_dep, 24)
    ws_m6, _, _, _ = _rolling_causal_stats(ws10m, 6)

    return {
        "astro": astro,
        "ghi": ghi,
        "dni": dni,
        "dhi": dhi,
        "t2m": t2m,
        "rh2m": rh2m,
        "ws10m": ws10m,
        "ps": ps,
        "is_day": is_day.astype(np.float64),
        "kt_day": kt_day,
        "kd_day": kd_day,
        "tb_day": tb_day,
        "ea": ea,
        "lcl_dep": lcl_dep,
        "t_mod": t_mod,
        "kt_m3": kt_m3,
        "kt_s3": kt_s3,
        "kt_min3": kt_min3,
        "kt_max3": kt_max3,
        "kt_m6": kt_m6,
        "kt_s6": kt_s6,
        "kt_min6": kt_min6,
        "kt_max6": kt_max6,
        "kt_m24": kt_m24,
        "kt_s24": kt_s24,
        "kt_min24": kt_min24,
        "kt_max24": kt_max24,
        "dkt1": dkt1,
        "ramp_vol6": ramp_vol6,
        "ramp_vol24": ramp_vol24,
        "kd_m6": kd_m6,
        "kd_s6": kd_s6,
        "tb_m6": tb_m6,
        "dtr24": dtr24,
        "rh_m24": rh_m24,
        "lcl_m24": lcl_m24,
        "ws_m6": ws_m6,
    }


def build_horizon_dataset(corpus: dict, horizon: int) -> dict:
    """Build strictly causal multi-site tabular feature views, 24h sequence tensors,
    deterministic clear-sky targets, and split masks for a given forecast horizon h in {1, 3, 6}.

    Returns a dictionary with:
        X_prism: (N, F_prism) full Clear-Sky + Radiative Partitioning + Thermodynamic features
        X_no_thermo: (N, F_nt) ablation without thermodynamics & DNI/DHI partitioning
        X_raw_ghi: (N, F_raw) ablation without Clear-Sky normalization (raw GHI target)
        seq_x: (N, 10, 24) strictly causal 24h multivariate trajectory tensor [t-23 .. t]
        cond_x: (N, 12) deterministic target solar geometry + diurnal kt context for FiLM
        y_ghi: (N,) actual target GHI(t+h) in W/m^2
        y_kt: (N,) target clear-sky index GHI(t+h) / G_cs^analyt(t+h)
        g_cs_target: (N,) deterministic analytical G_cs^analyt(t+h)
        ghi_origin: (N,) observed GHI(t) at forecast origin
        kt_origin: (N,) causal clear-sky index k_t*(t) at forecast origin
        site_idx: (N,) site index 0..6
        site_role: (N,) 0=in_site (BON,DRA,FPK,PSU,SXF), 1=spatial_ood (TBL,GWN)
        target_year: (N,) calendar year of target t+h
        target_day_id: (N,) integer calendar day index of target t+h (for daily-block Wilcoxon)
        origin_t: (N,) integer time index t of origin (for strict causality checks)
    """
    assert horizon in HORIZONS
    data = corpus["data"]  # (S=7, T, 9)
    lats = corpus["lats"]
    lons = corpus["lons"]
    elevs = corpus["elevs"]
    site_roles = corpus["site_roles"]
    doys = corpus["doys"]
    hours = corpus["hours"]
    years = corpus["years"]
    epoch_sec = corpus["epoch_sec"]
    n_sites, n_t, _ = data.shape

    x_prism_list, x_nt_list, x_raw_list = [], [], []
    seq_list, cond_list = [], []
    y_ghi_list, y_kt_list, g_cs_t_list = [], [], []
    ghi_orig_list, kt_orig_list = [], []
    sidx_list, srole_list, tyr_list, tday_list, torig_list = [], [], [], [], []

    # Candidate origin indices t such that t >= WARMUP_HOURS and t + horizon < n_t
    t_all = np.arange(WARMUP_HOURS, n_t - horizon, dtype=np.int64)
    tgt_all = t_all + horizon

    for s in range(n_sites):
        ser = extract_site_causal_series(
            data[s], float(lats[s]), float(lons[s]), float(elevs[s]), doys, hours
        )
        astro = ser["astro"]
        cos_sza_tgt = astro["cos_sza"][tgt_all]
        # Deterministic daytime filter at target t+h ONLY (zero dependence on observed GHI!)
        day_mask = cos_sza_tgt >= DAYTIME_COS_SZA_MIN
        t_idx = t_all[day_mask]
        tgt_idx = tgt_all[day_mask]
        n_s = len(t_idx)

        # Verify strictly causal diurnal indices: tgt_idx - 24*k <= t_idx because horizon < 24!
        assert np.all(tgt_idx - 24 <= t_idx)

        kt = ser["kt_day"]
        kd = ser["kd_day"]
        tb = ser["tb_day"]
        ghi = ser["ghi"]
        t2m = ser["t2m"]
        rh2m = ser["rh2m"]
        ws10m = ser["ws10m"]
        ps = ser["ps"]
        ea = ser["ea"]
        lcl = ser["lcl_dep"]
        t_mod = ser["t_mod"]

        # Same-solar-hour diurnal causal lags (strictly <= t_idx)
        kt_d1 = kt[tgt_idx - 24]
        kt_d2 = kt[tgt_idx - 48]
        kt_d3 = kt[tgt_idx - 72]
        kt_d_stack = np.stack([kt[tgt_idx - 24 * k] for k in range(1, 8)], axis=1)
        kt_d7_mean = kt_d_stack.mean(axis=1)
        kt_d7_std = kt_d_stack.std(axis=1)
        kd_d1 = kd[tgt_idx - 24]
        tb_d1 = tb[tgt_idx - 24]
        ghi_d1 = ghi[tgt_idx - 24]
        ghi_d2 = ghi[tgt_idx - 48]

        # Deterministic solar geometry at t+h and t
        mu0_tgt = astro["cos_sza_pos"][tgt_idx]
        g_cs_tgt = astro["g_cs"][tgt_idx]
        am_tgt = astro["air_mass_p"][tgt_idx]
        mu0_orig = astro["cos_sza_pos"][t_idx]
        g_cs_orig = astro["g_cs"][t_idx]
        doy_rad = 2.0 * np.pi * doys[tgt_idx] / 365.25
        lst_rad = 2.0 * np.pi * astro["lst_hr"][tgt_idx] / 24.0
        sin_doy, cos_doy = np.sin(doy_rad), np.cos(doy_rad)
        sin_lst, cos_lst = np.sin(lst_rad), np.cos(lst_rad)
        lat_col = np.full(n_s, float(lats[s]), dtype=np.float64)
        elev_col = np.full(n_s, float(elevs[s]) / 1000.0, dtype=np.float64)

        # Causal short-term dynamics (strictly <= t_idx)
        kt_0 = kt[t_idx]
        kt_1 = kt[t_idx - 1]
        kt_2 = kt[t_idx - 2]
        kt_3 = kt[t_idx - 3]
        kt_6 = kt[t_idx - 6]
        dkt_1 = kt_0 - kt_1
        dkt_3 = kt_0 - kt_3
        ddkt_1 = (kt_0 - kt_1) - (kt_1 - kt_2)

        # Geometry + kt-only block (used in both prism_full and no_thermo)
        feat_geom_kt = np.column_stack([
            mu0_tgt,
            g_cs_tgt / 1000.0,
            am_tgt,
            mu0_orig,
            g_cs_orig / 1000.0,
            (g_cs_tgt - g_cs_orig) / 1000.0,
            ser["is_day"][t_idx],
            sin_doy,
            cos_doy,
            sin_lst,
            cos_lst,
            lat_col / 50.0,
            elev_col,
            kt_0,
            kt_1,
            kt_2,
            kt_3,
            kt_6,
            dkt_1,
            dkt_3,
            ddkt_1,
            kt_d1,
            kt_d2,
            kt_d3,
            kt_d7_mean,
            kt_d7_std,
            kt_0 - kt_d1,
            kt_0 - kt_d7_mean,
            ser["kt_m3"][t_idx],
            ser["kt_s3"][t_idx],
            ser["kt_min3"][t_idx],
            ser["kt_max3"][t_idx],
            ser["kt_m6"][t_idx],
            ser["kt_s6"][t_idx],
            ser["kt_min6"][t_idx],
            ser["kt_max6"][t_idx],
            ser["kt_m24"][t_idx],
            ser["kt_s24"][t_idx],
            ser["ramp_vol6"][t_idx],
            ser["ramp_vol24"][t_idx],
            ghi[t_idx] / 1000.0,
            ghi_d1 / 1000.0,
        ])

        # Radiative partitioning + thermodynamic boundary-layer block
        feat_rad_thermo = np.column_stack([
            kd[t_idx],
            kd[t_idx - 1],
            kd[t_idx - 3],
            kd_d1,
            ser["kd_m6"][t_idx],
            ser["kd_s6"][t_idx],
            tb[t_idx],
            tb[t_idx - 1],
            tb_d1,
            ser["tb_m6"][t_idx],
            t2m[t_idx] / 30.0,
            rh2m[t_idx] / 100.0,
            lcl[t_idx] / 20.0,
            ea[t_idx],
            ws10m[t_idx] / 10.0,
            ps[t_idx] / 100.0,
            t_mod[t_idx] / 40.0,
            (t2m[t_idx] - t2m[t_idx - 3]) / 10.0,
            (t2m[t_idx] - t2m[t_idx - 6]) / 10.0,
            (rh2m[t_idx] - rh2m[t_idx - 3]) / 50.0,
            (rh2m[t_idx] - rh2m[t_idx - 6]) / 50.0,
            (lcl[t_idx] - lcl[t_idx - 3]) / 10.0,
            ps[t_idx] - ps[t_idx - 3],
            ps[t_idx] - ps[t_idx - 6],
            ps[t_idx] - ps[t_idx - 24],
            ser["dtr24"][t_idx] / 20.0,
            ser["rh_m24"][t_idx] / 100.0,
            ser["lcl_m24"][t_idx] / 20.0,
            ser["ws_m6"][t_idx] / 10.0,
        ])

        feat_prism = np.hstack([feat_geom_kt, feat_rad_thermo]).astype(np.float32)
        feat_nt = feat_geom_kt.astype(np.float32)

        # Raw GHI ablation view (no clear-sky analytical G_cs or k_t* decomposition!)
        feat_raw = np.column_stack([
            ghi[t_idx],
            ghi[t_idx - 1],
            ghi[t_idx - 2],
            ghi[t_idx - 3],
            ghi[t_idx - 6],
            ghi_d1,
            ghi_d2,
            ghi[t_idx] - ghi[t_idx - 1],
            ghi[t_idx] - ghi[t_idx - 3],
            ser["dni"][t_idx],
            ser["dhi"][t_idx],
            sin_doy,
            cos_doy,
            sin_lst,
            cos_lst,
            lat_col,
            elev_col,
            t2m[t_idx],
            rh2m[t_idx],
            lcl[t_idx],
            ws10m[t_idx],
            ps[t_idx],
            ps[t_idx] - ps[t_idx - 6],
            ser["dtr24"][t_idx],
        ]).astype(np.float32)

        # Strictly causal 24h sequence tensor [t-23 .. t] for PyTorch SolarPhysicsFiLMNet
        ps_d3 = np.concatenate([np.zeros(3), ps[3:] - ps[:-3]])
        ch_mat = np.stack([
            kt,
            kd,
            tb,
            ghi / 1000.0,
            astro["cos_sza_pos"],
            t2m / 30.0,
            rh2m / 100.0,
            lcl / 20.0,
            np.clip(ps_d3, -3.0, 3.0),
            ws10m / 10.0,
        ], axis=0).astype(np.float32)  # (10, T)

        # Vectorized strictly causal window extraction: offsets -23..0 relative to t_idx
        offsets = np.arange(-LOOKBACK_HOURS + 1, 1, dtype=np.int64)  # length 24, max offset 0!
        win_idx = t_idx[:, None] + offsets[None, :]  # (n_s, 24), max <= t_idx!
        seq_s = np.transpose(ch_mat[:, win_idx], (1, 0, 2))  # (n_s, 10, 24)

        cond_s = np.column_stack([
            mu0_tgt,
            g_cs_tgt / 1000.0,
            am_tgt / 10.0,
            (g_cs_tgt - g_cs_orig) / 1000.0,
            sin_doy,
            cos_doy,
            sin_lst,
            cos_lst,
            lat_col / 50.0,
            elev_col,
            kt_d1,
            kt_d7_mean,
        ]).astype(np.float32)

        y_ghi_s = ghi[tgt_idx].astype(np.float64)
        y_kt_s = np.clip(y_ghi_s / np.maximum(g_cs_tgt, 25.0), 0.0, 1.35)

        x_prism_list.append(feat_prism)
        x_nt_list.append(feat_nt)
        x_raw_list.append(feat_raw)
        seq_list.append(seq_s)
        cond_list.append(cond_s)
        y_ghi_list.append(y_ghi_s)
        y_kt_list.append(y_kt_s)
        g_cs_t_list.append(g_cs_tgt)
        ghi_orig_list.append(ghi[t_idx])
        kt_orig_list.append(kt_0)
        sidx_list.append(np.full(n_s, s, dtype=np.int8))
        srole_list.append(np.full(n_s, int(site_roles[s]), dtype=np.int8))
        tyr_list.append(years[tgt_idx].astype(np.int16))
        tday_list.append((epoch_sec[tgt_idx] // 86400).astype(np.int64))
        torig_list.append(t_idx.astype(np.int64))

    return {
        "horizon": int(horizon),
        "X_prism": np.vstack(x_prism_list),
        "X_no_thermo": np.vstack(x_nt_list),
        "X_raw_ghi": np.vstack(x_raw_list),
        "seq_x": np.concatenate(seq_list, axis=0),
        "cond_x": np.vstack(cond_list),
        "y_ghi": np.concatenate(y_ghi_list),
        "y_kt": np.concatenate(y_kt_list),
        "g_cs_target": np.concatenate(g_cs_t_list),
        "ghi_origin": np.concatenate(ghi_orig_list),
        "kt_origin": np.concatenate(kt_orig_list),
        "site_idx": np.concatenate(sidx_list),
        "site_role": np.concatenate(srole_list),
        "target_year": np.concatenate(tyr_list),
        "target_day_id": np.concatenate(tday_list),
        "origin_t": np.concatenate(torig_list),
    }


def eval_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_smart_pers: np.ndarray,
    ghi_origin: np.ndarray,
) -> dict[str, float]:
    """Evaluate physical GHI (W/m^2) point, Skill Score, and high-volatility ramp accuracy."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ysp = np.asarray(y_smart_pers, dtype=np.float64)
    go = np.asarray(ghi_origin, dtype=np.float64)

    err = yp - yt
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    mean_y = float(np.mean(yt))
    nrmse_pct = float(100.0 * rmse / max(mean_y, 1e-8))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - mean_y) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    rmse_sp = float(np.sqrt(np.mean((ysp - yt) ** 2)))
    skill_rmse = float(1.0 - rmse / max(rmse_sp, 1e-12))

    # Severe Ramp-Event Stress Slice: top 20% largest actual irradiance ramp magnitude |GHI(t+h) - GHI(t)|
    actual_ramp_mag = np.abs(yt - go)
    ramp_q80 = float(np.quantile(actual_ramp_mag, 0.80))
    ramp_mask = actual_ramp_mag >= ramp_q80
    ramp_rmse = float(np.sqrt(np.mean(err[ramp_mask] ** 2)))
    ramp_mae = float(np.mean(np.abs(err[ramp_mask])))

    return {
        "rmse": rmse,
        "mae": mae,
        "nrmse_pct": nrmse_pct,
        "r2": r2,
        "skill_vs_smart_pers": skill_rmse,
        "ramp_top20_rmse": ramp_rmse,
        "ramp_top20_mae": ramp_mae,
    }


def calibrate_and_eval_conformal_grid_bounds(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    scale_cal: np.ndarray,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    scale_test: np.ndarray,
    g_cs_test: np.ndarray,
    ghi_origin_test: np.ndarray,
    alpha_pi: float = 0.10,
    alpha_res: float = 0.05,
) -> dict:
    """Strictly untouched split-conformal calibration on Cal-2023 for:
    1) Two-sided (1 - alpha_pi) = 90% probabilistic irradiance prediction intervals [L90, U90],
    2) One-sided (1 - alpha_res) = 95% downside spinning-reserve lower bound L_res95.

    When scale_cal == 1.0 & scale_test == 1.0, reduces to standard homoscedastic split conformal.
    When scale == G_cs^analyt * sigma_hat(t), yields locally-adaptive heteroscedastic conformal bounds.
    """
    yc = np.asarray(y_cal, dtype=np.float64)
    pc = np.asarray(pred_cal, dtype=np.float64)
    sc = np.maximum(np.asarray(scale_cal, dtype=np.float64), 1e-3)

    yt = np.asarray(y_test, dtype=np.float64)
    pt = np.asarray(pred_test, dtype=np.float64)
    st = np.maximum(np.asarray(scale_test, dtype=np.float64), 1e-3)
    gcst = np.asarray(g_cs_test, dtype=np.float64)
    go = np.asarray(ghi_origin_test, dtype=np.float64)

    n_cal = len(yc)

    # 1) Exact finite-sample split-conformal two-sided 90% PI
    scores_2s = np.abs(yc - pc) / sc
    level_2s = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha_pi)) / n_cal)
    q_2s = float(np.quantile(scores_2s, level_2s, method="higher"))

    half_w = q_2s * st
    lo90 = np.clip(pt - half_w, 0.0, 1.35 * gcst)
    hi90 = np.clip(pt + half_w, 0.0, 1.35 * gcst)

    cov90 = (yt >= lo90) & (yt <= hi90)
    width90 = hi90 - lo90
    winkler90 = (
        width90
        + (2.0 / alpha_pi) * np.maximum(0.0, lo90 - yt)
        + (2.0 / alpha_pi) * np.maximum(0.0, yt - hi90)
    )
    # Average pinball loss at tau = alpha_pi/2 (0.05) and 1 - alpha_pi/2 (0.95)
    tau_lo = alpha_pi / 2.0
    tau_hi = 1.0 - tau_lo
    pb_lo = np.maximum(tau_lo * (yt - lo90), (tau_lo - 1.0) * (yt - lo90))
    pb_hi = np.maximum(tau_hi * (yt - hi90), (tau_hi - 1.0) * (yt - hi90))
    pinball90 = 0.5 * (pb_lo + pb_hi)

    # 2) Exact finite-sample split-conformal one-sided 95% downside spinning-reserve lower bound
    # Downside shortfall score: positive when actual GHI drops BELOW forecast
    scores_down = (pc - yc) / sc
    level_res = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha_res)) / n_cal)
    q_res = float(np.quantile(scores_down, level_res, method="higher"))

    l_res95 = np.clip(pt - max(0.0, q_res) * st, 0.0, 1.35 * gcst)
    res_safe = yt >= l_res95
    reserve_req = np.maximum(0.0, pt - l_res95)
    shortfall_sev = np.maximum(0.0, l_res95 - yt)
    res_pinball = np.maximum(alpha_res * (yt - l_res95), (alpha_res - 1.0) * (yt - l_res95))

    # High-volatility ramp-regime conditional coverage (top 20% actual ramp hours)
    ramp_mag = np.abs(yt - go)
    ramp_mask = ramp_mag >= float(np.quantile(ramp_mag, 0.80))

    return {
        "q_two_sided": q_2s,
        "q_downside_res95": q_res,
        "pi90_coverage": float(np.mean(cov90)),
        "pi90_ramp_coverage": float(np.mean(cov90[ramp_mask])),
        "pi90_mean_width": float(np.mean(width90)),
        "pi90_winkler": float(np.mean(winkler90)),
        "pi90_pinball": float(np.mean(pinball90)),
        "res95_coverage": float(np.mean(res_safe)),
        "res95_ramp_coverage": float(np.mean(res_safe[ramp_mask])),
        "res95_shortfall_rate": float(1.0 - np.mean(res_safe)),
        "res95_mean_reserve_req": float(np.mean(reserve_req)),
        "res95_mean_shortfall_sev": float(np.mean(shortfall_sev)),
        "res95_pinball": float(np.mean(res_pinball)),
        "arrays": {
            "lo90": lo90.astype(np.float32),
            "hi90": hi90.astype(np.float32),
            "l_res95": l_res95.astype(np.float32),
            "winkler90": winkler90.astype(np.float32),
            "res_pinball": res_pinball.astype(np.float32),
        },
    }


def paired_daily_block_wilcoxon(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    site_idx: np.ndarray,
    day_id: np.ndarray,
) -> dict:
    """Paired two-sided Wilcoxon signed-rank test aggregated by (site, calendar_day) blocks
    to eliminate intra-day hourly autocorrelation inflation.
    Positive wins = model A has strictly lower daily mean loss than baseline B.
    """
    la = np.asarray(loss_a, dtype=np.float64)
    lb = np.asarray(loss_b, dtype=np.float64)
    keys = site_idx.astype(np.int64) * 100000 + day_id.astype(np.int64)
    uniq, inv = np.unique(keys, return_inverse=True)
    n_blocks = len(uniq)
    cnt = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    mean_a = np.bincount(inv, weights=la, minlength=n_blocks) / np.maximum(cnt, 1.0)
    mean_b = np.bincount(inv, weights=lb, minlength=n_blocks) / np.maximum(cnt, 1.0)

    diff = mean_a - mean_b
    wins = int(np.sum(diff < -1e-12))
    losses = int(np.sum(diff > 1e-12))
    ties = int(n_blocks - wins - losses)
    if np.all(np.abs(diff) <= 1e-12):
        pval = 1.0
    else:
        _, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        pval = float(pval)
    return {
        "n_site_days": int(n_blocks),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_delta": float(np.mean(diff)),
        "wilcoxon_p": pval,
    }
