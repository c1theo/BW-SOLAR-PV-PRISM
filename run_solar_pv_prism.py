"""Full Zero-Leakage Multi-Site Solar PV Irradiance & Ramp Probabilistic Forecasting +
Locally-Adaptive Conformal Grid-Reserve Bounds Benchmark Runner for BW-SOLAR-PV-PRISM.

Protocol:
    - Corpus: Official NASA Langley POWER (CERES SYN1deg Ed. 4.1 + MERRA-2) 7-site US SURFRAD
      climate-zone archive (2020-2024, 306,936 hourly site-observations, SHA-256 pinned).
    - Horizons: h in {1h, 3h, 6h} daytime target hours (analytical solar zenith <= 82 deg).
    - Strict Temporal & Spatial Zero-Overlap Splits:
        Train: 5 In-Site stations (BON, DRA, FPK, PSU, SXF) across 2020-2022
               (3-year Leave-One-Year-Out OOF for convex SuperLearner & volatility scale training)
        Locked Cal-2023: 5 In-Site stations across full seasonal year 2023 (100% untouched
               during base model training, stacking, and volatility model fitting; used strictly
               for exact finite-sample Split-Conformal 90% PI & 95% Spinning-Reserve calibration)
        Locked Test-2024 In-Site: 5 In-Site stations across unseen future year 2024
        Locked Test-2024 Spatial-OOD: 2 completely unseen climate-zone stations (TBL High-Altitude
               Alpine CO, GWN Humid Subtropical MS) across unseen future year 2024
    - Models (13 distinct models & ablations across all 3 horizons):
        1. BW-SOLAR-PV-PRISM (5-family Clear-Sky SuperLearner + Locally-Adaptive Conformal)
        2. Abl_Homoscedastic_Conformal (PRISM point + constant-width homoscedastic Conformal)
        3. Abl_EqualAvg (Equal 1/5 average of the 5 Clear-Sky families)
        4. Abl_NoCNN (4-family SuperLearner without RTX 4060 SolarPhysicsFiLMNet)
        5. LightGBM_ClearSky (n_jobs=1, force_col_wise=True)
        6. CatBoost_ClearSky
        7. XGBoost_ClearSky
        8. SolarPhysicsFiLMNet (RTX 4060 Multi-Scale 1D-CNN + Physics-FiLM)
        9. Ridge_ClearSky
       10. Abl_NoThermodynamics (LightGBM without DNI/DHI partitioning & LCL/RH/T2M/PS physics)
       11. Abl_RawGHI_NoClearSky (LightGBM predicting raw GHI directly without Clear-Sky physics)
       12. Smart_Persistence_ClearSky (Official solar Skill Score reference: k_t*(t) * G_cs(t+h))
       13. Naive_Persistence (GHI(t))
       14. Climatology_ClearSky (Train mean k_t* * G_cs(t+h))
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV

from solar_pv_models import fit_predict_film_cnn
from solar_pv_physics import (
    HORIZONS,
    RESULTS_DIR,
    build_horizon_dataset,
    calibrate_and_eval_conformal_grid_bounds,
    eval_point_metrics,
    load_solar_corpus,
    paired_daily_block_wilcoxon,
)

warnings.filterwarnings("ignore", category=UserWarning)

SUMMARY_PATH = RESULTS_DIR / "solar_pv_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "solar_pv_replay.npz"

BASE_FAMILIES = (
    "ridge_clearsky",
    "lgbm_clearsky",
    "catboost_clearsky",
    "xgb_clearsky",
    "film_cnn_clearsky",
)

ALL_MODELS = (
    "bw_solar_pv_prism",
    "abl_homoscedastic_conformal",
    "abl_equal_avg",
    "abl_no_cnn",
    "lgbm_clearsky",
    "catboost_clearsky",
    "xgb_clearsky",
    "film_cnn_clearsky",
    "ridge_clearsky",
    "abl_no_thermo",
    "abl_raw_ghi_no_clearsky",
    "smart_persistence",
    "naive_persistence",
    "climatology_clearsky",
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reconstruct_ghi(kt_pred: np.ndarray, g_cs: np.ndarray) -> np.ndarray:
    return np.clip(kt_pred, 0.0, 1.35) * g_cs


def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_evals: list[np.ndarray]) -> list[np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    Z_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    model = RidgeCV(alphas=np.logspace(-1, 4, 25))
    model.fit(Z_tr, y_tr, sample_weight=w_tr)
    return [model.predict(np.clip((xe - mu) / sd, -6.0, 6.0)).astype(np.float64) for xe in X_evals]


def _fit_lgbm(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_evals: list[np.ndarray], seed: int) -> list[np.ndarray]:
    model = lgb.LGBMRegressor(
        n_estimators=450,
        learning_rate=0.045,
        num_leaves=39,
        max_depth=8,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=1,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    return [model.predict(xe).astype(np.float64) for xe in X_evals]


def _fit_catboost(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_evals: list[np.ndarray], seed: int) -> list[np.ndarray]:
    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.055,
        depth=6,
        l2_leaf_reg=4.0,
        random_seed=seed,
        thread_count=6,
        verbose=0,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    return [model.predict(xe).astype(np.float64) for xe in X_evals]


def _fit_xgb(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_evals: list[np.ndarray], seed: int) -> list[np.ndarray]:
    use_cuda = torch.cuda.is_available()
    model = xgb.XGBRegressor(
        n_estimators=450,
        learning_rate=0.045,
        max_depth=7,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.5,
        tree_method="hist",
        device="cuda" if use_cuda else "cpu",
        n_jobs=1,
        random_state=seed,
        verbosity=0,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    return [model.predict(xe).astype(np.float64) for xe in X_evals]


def _solve_simplex_weights(oof_ghi_mat: np.ndarray, y_true_ghi: np.ndarray) -> np.ndarray:
    """Solve non-negative convex simplex weights minimizing physical W/m^2 MSE strictly on OOF."""
    m = oof_ghi_mat.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        pred = np.matmul(oof_ghi_mat, w)
        diff = pred - y_true_ghi
        return float(np.mean(diff * diff))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _fit_volatility_scale_model(
    X_oof: np.ndarray,
    oof_kt_mat: np.ndarray,
    prism_oof_kt: np.ndarray,
    y_oof_kt: np.ndarray,
    kt_orig_oof: np.ndarray,
    X_evals: list[np.ndarray],
    eval_kt_mats: list[np.ndarray],
    prism_eval_kts: list[np.ndarray],
    kt_orig_evals: list[np.ndarray],
    seed: int,
) -> list[np.ndarray]:
    """Strictly inside-train (2020-2022 OOF ONLY) heteroscedastic residual-scale estimator.

    Predicts local dimensionless clear-sky residual volatility s_hat(t) >= 0.025 from causal
    radiative/thermodynamic features + 5-family ensemble spread + forecasted clear-sky ramp size.
    Zero touch of Cal-2023 or Test-2024!
    """
    def _aug(X: np.ndarray, mat_kt: np.ndarray, p_kt: np.ndarray, kto: np.ndarray) -> np.ndarray:
        ens_std = np.std(mat_kt, axis=1)
        ens_rng = np.max(mat_kt, axis=1) - np.min(mat_kt, axis=1)
        pred_ramp = np.abs(p_kt - kto)
        cloud_mid = np.clip(p_kt, 0.0, 1.0) * (1.0 - np.clip(p_kt, 0.0, 1.0))  # peaks in broken clouds
        return np.column_stack([X, ens_std, ens_rng, pred_ramp, cloud_mid, p_kt]).astype(np.float32)

    Z_tr = _aug(X_oof, oof_kt_mat, prism_oof_kt, kt_orig_oof)
    abs_res = np.abs(y_oof_kt - prism_oof_kt)

    vol_model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=19,
        max_depth=5,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=1,
        force_col_wise=True,
        verbose=-1,
    )
    vol_model.fit(Z_tr, abs_res)

    out_scales = []
    for X_e, m_e, p_e, ko_e in zip(X_evals, eval_kt_mats, prism_eval_kts, kt_orig_evals):
        Z_e = _aug(X_e, m_e, p_e, ko_e)
        s_hat = np.clip(vol_model.predict(Z_e).astype(np.float64), 0.025, 0.80)
        out_scales.append(s_hat)
    return out_scales


def run_hostile_causality_audit(corpus: dict) -> dict:
    """Live hostile +1e9 future-timestep corruption invariance check at cutoff t_cut = 30000."""
    t_cut = 30000
    corrupt_corpus = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in corpus.items()}
    corrupt_corpus["data"][:, t_cut + 1 :, :] = 1e9

    audit = {}
    for h in HORIZONS:
        d_clean = build_horizon_dataset(corpus, horizon=h)
        d_corr = build_horizon_dataset(corrupt_corpus, horizon=h)
        m_pre = d_clean["origin_t"] <= t_cut
        assert np.array_equal(m_pre, d_corr["origin_t"] <= t_cut)
        drifts = {
            "X_prism": float(np.max(np.abs(d_clean["X_prism"][m_pre] - d_corr["X_prism"][m_pre]))),
            "X_no_thermo": float(np.max(np.abs(d_clean["X_no_thermo"][m_pre] - d_corr["X_no_thermo"][m_pre]))),
            "X_raw_ghi": float(np.max(np.abs(d_clean["X_raw_ghi"][m_pre] - d_corr["X_raw_ghi"][m_pre]))),
            "seq_x": float(np.max(np.abs(d_clean["seq_x"][m_pre] - d_corr["seq_x"][m_pre]))),
            "cond_x": float(np.max(np.abs(d_clean["cond_x"][m_pre] - d_corr["cond_x"][m_pre]))),
        }
        max_d = max(drifts.values())
        assert max_d == 0.0, f"Hostile future corruption drift at h={h}: {drifts}"
        audit[f"h{h}"] = {"t_cut": t_cut, "n_checked": int(np.sum(m_pre)), "max_drift": max_d, "views": drifts}
    return audit


def run_shuffled_target_null_control(d_h1: dict) -> dict:
    """5-seed shuffled-target null control proving zero target leakage in X_prism."""
    tr_m = (d_h1["site_role"] == 0) & (d_h1["target_year"] <= 2022)
    te_m = d_h1["target_year"] == 2024
    X_tr = d_h1["X_prism"][tr_m]
    X_te = d_h1["X_prism"][te_m]
    y_kt_tr = d_h1["y_kt"][tr_m]
    y_kt_te = d_h1["y_kt"][te_m]
    w_tr = (d_h1["g_cs_target"][tr_m] / 1000.0) ** 2

    kt_r2s = []
    for seed in (101, 202, 303, 404, 505):
        rng = np.random.default_rng(seed)
        y_shuf = rng.permutation(y_kt_tr)
        p_kt = _fit_ridge(X_tr, y_shuf, w_tr, [X_te])[0]
        ss_res = float(np.sum((p_kt - y_kt_te) ** 2))
        ss_tot = float(np.sum((y_kt_te - y_kt_te.mean()) ** 2))
        kt_r2s.append(float(1.0 - ss_res / max(ss_tot, 1e-12)))
    return {
        "horizon": 1,
        "seeds": [101, 202, 303, 404, 505],
        "kt_r2_per_seed": kt_r2s,
        "mean_kt_r2": float(np.mean(kt_r2s)),
        "max_kt_r2": float(np.max(kt_r2s)),
    }


def main() -> None:
    t_start = time.time()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[INIT] BW-SOLAR-PV-PRISM on {device_name} (OMP/BLAS/MKL=1, LGBM n_jobs=1 force_col_wise=True)", flush=True)

    corpus = load_solar_corpus()
    print(
        f"[CORPUS] 7 sites x {corpus['data'].shape[1]} hrs = {corpus['data'].shape[0]*corpus['data'].shape[1]:,} site-hours",
        flush=True,
    )

    # 1. Hostile +1e9 future-timestep corruption audit
    print("[AUDIT] Running live hostile +1e9 future-timestep corruption check...", flush=True)
    causality_audit = run_hostile_causality_audit(corpus)
    print("[AUDIT] Bit-exact 0.000000e+00 drift verified across all horizons and tensor views!", flush=True)

    horizon_summaries = {}
    replay_store = {}
    null_control = None

    for h in HORIZONS:
        t_h = time.time()
        print(f"\n==================== HORIZON h = {h}h ====================", flush=True)
        d = build_horizon_dataset(corpus, horizon=h)
        if h == 1:
            null_control = run_shuffled_target_null_control(d)
            print(f"[NULL] 5-seed shuffled-target k_t* R^2 mean={null_control['mean_kt_r2']:.6f}", flush=True)

        tr_m = (d["site_role"] == 0) & (d["target_year"] <= 2022)
        cal_m = (d["site_role"] == 0) & (d["target_year"] == 2023)
        te_in_m = (d["site_role"] == 0) & (d["target_year"] == 2024)
        te_ood_m = (d["site_role"] == 1) & (d["target_year"] == 2024)
        te_pool_m = d["target_year"] == 2024

        # Verify strict temporal & spatial disjointness
        assert int(np.sum(tr_m & cal_m)) == 0
        assert int(np.sum(tr_m & te_pool_m)) == 0
        assert int(np.sum(cal_m & te_pool_m)) == 0
        assert int(np.sum(te_in_m & te_ood_m)) == 0
        assert int(np.sum(te_in_m | te_ood_m)) == int(np.sum(te_pool_m))

        n_tr = int(np.sum(tr_m))
        n_cal = int(np.sum(cal_m))
        n_in = int(np.sum(te_in_m))
        n_ood = int(np.sum(te_ood_m))
        print(f"[SPLIT h={h}h] Train={n_tr:,} | Cal-2023={n_cal:,} | Test-2024 In-Site={n_in:,} | Spatial-OOD={n_ood:,}", flush=True)

        X_tr, X_cal, X_te = d["X_prism"][tr_m], d["X_prism"][cal_m], d["X_prism"][te_pool_m]
        seq_tr, seq_cal, seq_te = d["seq_x"][tr_m], d["seq_x"][cal_m], d["seq_x"][te_pool_m]
        cond_tr, cond_cal, cond_te = d["cond_x"][tr_m], d["cond_x"][cal_m], d["cond_x"][te_pool_m]
        y_kt_tr = d["y_kt"][tr_m]
        y_ghi_tr = d["y_ghi"][tr_m]
        g_cs_tr = d["g_cs_target"][tr_m]
        g_cs_cal = d["g_cs_target"][cal_m]
        g_cs_te = d["g_cs_target"][te_pool_m]
        y_ghi_cal = d["y_ghi"][cal_m]
        y_ghi_te = d["y_ghi"][te_pool_m]
        yr_tr = d["target_year"][tr_m]
        w_tr = (g_cs_tr / 1000.0) ** 2

        # Step A: Strictly inside-Train 3-Year Leave-One-Year-Out OOF for 5 orthogonal families
        oof_kt = {m: np.zeros(n_tr, dtype=np.float64) for m in BASE_FAMILIES}
        for fold_idx, val_yr in enumerate((2020, 2021, 2022)):
            f_tr = yr_tr != val_yr
            f_va = yr_tr == val_yr
            seed_f = 1000 * h + 100 * fold_idx + 42

            oof_kt["ridge_clearsky"][f_va] = _fit_ridge(X_tr[f_tr], y_kt_tr[f_tr], w_tr[f_tr], [X_tr[f_va]])[0]
            oof_kt["lgbm_clearsky"][f_va] = _fit_lgbm(X_tr[f_tr], y_kt_tr[f_tr], w_tr[f_tr], [X_tr[f_va]], seed_f)[0]
            oof_kt["catboost_clearsky"][f_va] = _fit_catboost(X_tr[f_tr], y_kt_tr[f_tr], w_tr[f_tr], [X_tr[f_va]], seed_f)[0]
            oof_kt["xgb_clearsky"][f_va] = _fit_xgb(X_tr[f_tr], y_kt_tr[f_tr], w_tr[f_tr], [X_tr[f_va]], seed_f)[0]
            oof_kt["film_cnn_clearsky"][f_va] = fit_predict_film_cnn(
                seq_tr[f_tr], cond_tr[f_tr], y_kt_tr[f_tr], g_cs_tr[f_tr],
                [seq_tr[f_va]], [cond_tr[f_va]], epochs=16, batch_size=512, seed=seed_f
            )[0]
            print(f"  [OOF h={h}h] Fold {val_yr} complete", flush=True)

        # Solve strictly inside-train convex simplex SuperLearner weights in physical W/m^2 space
        oof_kt_mat = np.column_stack([oof_kt[m] for m in BASE_FAMILIES])
        oof_ghi_mat = np.column_stack([_reconstruct_ghi(oof_kt[m], g_cs_tr) for m in BASE_FAMILIES])
        w_prism = _solve_simplex_weights(oof_ghi_mat, y_ghi_tr)
        # Ablation No-CNN (first 4 tabular families only)
        w_nocnn = _solve_simplex_weights(oof_ghi_mat[:, :4], y_ghi_tr)
        print(
            f"  [STACK h={h}h] PRISM weights: "
            + ", ".join(f"{m}={w_prism[i]:.3f}" for i, m in enumerate(BASE_FAMILIES)),
            flush=True,
        )

        # Step B: Refit full 5 families on ALL Train 2020-2022 -> predict Cal-2023 & Test-2024
        seed_full = 5000 * h + 77
        cal_kt, te_kt = {}, {}
        cal_kt["ridge_clearsky"], te_kt["ridge_clearsky"] = _fit_ridge(X_tr, y_kt_tr, w_tr, [X_cal, X_te])
        cal_kt["lgbm_clearsky"], te_kt["lgbm_clearsky"] = _fit_lgbm(X_tr, y_kt_tr, w_tr, [X_cal, X_te], seed_full)
        cal_kt["catboost_clearsky"], te_kt["catboost_clearsky"] = _fit_catboost(X_tr, y_kt_tr, w_tr, [X_cal, X_te], seed_full)
        cal_kt["xgb_clearsky"], te_kt["xgb_clearsky"] = _fit_xgb(X_tr, y_kt_tr, w_tr, [X_cal, X_te], seed_full)
        cal_kt["film_cnn_clearsky"], te_kt["film_cnn_clearsky"] = fit_predict_film_cnn(
            seq_tr, cond_tr, y_kt_tr, g_cs_tr,
            [seq_cal, seq_te], [cond_cal, cond_te], epochs=20, batch_size=512, seed=seed_full
        )

        # Step C: Fit ablation & canonical baselines strictly on Train 2020-2022
        cal_nt_kt, te_nt_kt = _fit_lgbm(
            d["X_no_thermo"][tr_m], y_kt_tr, w_tr,
            [d["X_no_thermo"][cal_m], d["X_no_thermo"][te_pool_m]], seed_full + 11
        )
        cal_raw_ghi, te_raw_ghi = _fit_lgbm(
            d["X_raw_ghi"][tr_m], y_ghi_tr, np.ones(n_tr, dtype=np.float64),
            [d["X_raw_ghi"][cal_m], d["X_raw_ghi"][te_pool_m]], seed_full + 22
        )
        cal_raw_ghi = np.clip(cal_raw_ghi, 0.0, 1600.0)
        te_raw_ghi = np.clip(te_raw_ghi, 0.0, 1600.0)

        kt_clim_mean = float(np.average(y_kt_tr, weights=w_tr))

        # Assemble physical W/m^2 predictions for all 14 models on Cal-2023 and Test-2024
        cal_kt_mat = np.column_stack([cal_kt[m] for m in BASE_FAMILIES])
        te_kt_mat = np.column_stack([te_kt[m] for m in BASE_FAMILIES])

        cal_ghi_mat = np.column_stack([_reconstruct_ghi(cal_kt[m], g_cs_cal) for m in BASE_FAMILIES])
        te_ghi_mat = np.column_stack([_reconstruct_ghi(te_kt[m], g_cs_te) for m in BASE_FAMILIES])

        prism_oof_kt = np.matmul(oof_kt_mat, w_prism)
        prism_cal_kt = np.matmul(cal_kt_mat, w_prism)
        prism_te_kt = np.matmul(te_kt_mat, w_prism)

        preds_cal = {
            "bw_solar_pv_prism": np.matmul(cal_ghi_mat, w_prism),
            "abl_homoscedastic_conformal": np.matmul(cal_ghi_mat, w_prism),
            "abl_equal_avg": cal_ghi_mat.mean(axis=1),
            "abl_no_cnn": np.matmul(cal_ghi_mat[:, :4], w_nocnn),
            "lgbm_clearsky": _reconstruct_ghi(cal_kt["lgbm_clearsky"], g_cs_cal),
            "catboost_clearsky": _reconstruct_ghi(cal_kt["catboost_clearsky"], g_cs_cal),
            "xgb_clearsky": _reconstruct_ghi(cal_kt["xgb_clearsky"], g_cs_cal),
            "film_cnn_clearsky": _reconstruct_ghi(cal_kt["film_cnn_clearsky"], g_cs_cal),
            "ridge_clearsky": _reconstruct_ghi(cal_kt["ridge_clearsky"], g_cs_cal),
            "abl_no_thermo": _reconstruct_ghi(cal_nt_kt, g_cs_cal),
            "abl_raw_ghi_no_clearsky": cal_raw_ghi,
            "smart_persistence": _reconstruct_ghi(d["kt_origin"][cal_m], g_cs_cal),
            "naive_persistence": d["ghi_origin"][cal_m].astype(np.float64),
            "climatology_clearsky": _reconstruct_ghi(np.full(n_cal, kt_clim_mean), g_cs_cal),
        }
        preds_te = {
            "bw_solar_pv_prism": np.matmul(te_ghi_mat, w_prism),
            "abl_homoscedastic_conformal": np.matmul(te_ghi_mat, w_prism),
            "abl_equal_avg": te_ghi_mat.mean(axis=1),
            "abl_no_cnn": np.matmul(te_ghi_mat[:, :4], w_nocnn),
            "lgbm_clearsky": _reconstruct_ghi(te_kt["lgbm_clearsky"], g_cs_te),
            "catboost_clearsky": _reconstruct_ghi(te_kt["catboost_clearsky"], g_cs_te),
            "xgb_clearsky": _reconstruct_ghi(te_kt["xgb_clearsky"], g_cs_te),
            "film_cnn_clearsky": _reconstruct_ghi(te_kt["film_cnn_clearsky"], g_cs_te),
            "ridge_clearsky": _reconstruct_ghi(te_kt["ridge_clearsky"], g_cs_te),
            "abl_no_thermo": _reconstruct_ghi(te_nt_kt, g_cs_te),
            "abl_raw_ghi_no_clearsky": te_raw_ghi,
            "smart_persistence": _reconstruct_ghi(d["kt_origin"][te_pool_m], g_cs_te),
            "naive_persistence": d["ghi_origin"][te_pool_m].astype(np.float64),
            "climatology_clearsky": _reconstruct_ghi(np.full(len(y_ghi_te), kt_clim_mean), g_cs_te),
        }

        # Step D: Locally-Adaptive Heteroscedastic Clear-Sky Volatility Scale (trained ONLY on OOF 2020-2022!)
        s_cal_kt, s_te_kt = _fit_volatility_scale_model(
            X_tr, oof_kt_mat, prism_oof_kt, y_kt_tr, d["kt_origin"][tr_m],
            [X_cal, X_te], [cal_kt_mat, te_kt_mat], [prism_cal_kt, prism_te_kt],
            [d["kt_origin"][cal_m], d["kt_origin"][te_pool_m]], seed=seed_full + 33
        )
        scale_adapt_cal = g_cs_cal * s_cal_kt
        scale_adapt_te = g_cs_te * s_te_kt

        # Evaluate ALL 14 models across 3 locked Test-2024 slices: In-Site (5), Spatial-OOD (2), Pooled (7)
        role_te = d["site_role"][te_pool_m]
        sidx_te = d["site_idx"][te_pool_m]
        day_te = d["target_day_id"][te_pool_m]
        go_te = d["ghi_origin"][te_pool_m]
        in_sub = role_te == 0
        ood_sub = role_te == 1
        all_sub = np.ones(len(y_ghi_te), dtype=bool)

        slices = {"in_site_5": in_sub, "spatial_ood_2": ood_sub, "pooled_7": all_sub}

        model_metrics = {}
        conformal_metrics = {}
        prism_arrays = {}

        for mk in ALL_MODELS:
            # Locally-adaptive heteroscedastic scale for bw_solar_pv_prism; homoscedastic (scale=1.0)
            # for abl_homoscedastic_conformal and standalone/raw baselines (and clear-sky proportional
            # scale for smart_persistence? Use standard homoscedastic scale=1.0 for baselines so
            # abl_homoscedastic_conformal isolates the exact gain of our adaptive scale!).
            if mk == "bw_solar_pv_prism":
                sc_cal, sc_te = scale_adapt_cal, scale_adapt_te
            else:
                sc_cal = np.ones_like(y_ghi_cal, dtype=np.float64)
                sc_te = np.ones_like(y_ghi_te, dtype=np.float64)

            model_metrics[mk] = {}
            conformal_metrics[mk] = {}
            for sk, smask in slices.items():
                model_metrics[mk][sk] = eval_point_metrics(
                    y_ghi_te[smask], preds_te[mk][smask], preds_te["smart_persistence"][smask], go_te[smask]
                )
                cf = calibrate_and_eval_conformal_grid_bounds(
                    y_ghi_cal, preds_cal[mk], sc_cal,
                    y_ghi_te[smask], preds_te[mk][smask], sc_te[smask],
                    g_cs_te[smask], go_te[smask],
                    alpha_pi=0.10, alpha_res=0.05,
                )
                if mk == "bw_solar_pv_prism" and sk == "pooled_7":
                    prism_arrays = cf["arrays"]
                conformal_metrics[mk][sk] = {k: v for k, v in cf.items() if k != "arrays"}

        # Paired Daily-Block Two-Sided Wilcoxon Tests (PRISM vs every baseline on Pooled 7, In-Site 5, OOD 2)
        se_prism = (preds_te["bw_solar_pv_prism"] - y_ghi_te) ** 2
        winkler_prism = prism_arrays["winkler90"].astype(np.float64)
        res_pb_prism = prism_arrays["res_pinball"].astype(np.float64)

        wilcoxon_table = {}
        for mk in ALL_MODELS:
            if mk == "bw_solar_pv_prism":
                continue
            se_b = (preds_te[mk] - y_ghi_te) ** 2
            cf_b = calibrate_and_eval_conformal_grid_bounds(
                y_ghi_cal, preds_cal[mk], np.ones_like(y_ghi_cal),
                y_ghi_te, preds_te[mk], np.ones_like(y_ghi_te),
                g_cs_te, go_te, alpha_pi=0.10, alpha_res=0.05,
            )
            wink_b = cf_b["arrays"]["winkler90"].astype(np.float64)
            rpb_b = cf_b["arrays"]["res_pinball"].astype(np.float64)

            wilcoxon_table[mk] = {}
            for sk, smask in slices.items():
                wilcoxon_table[mk][sk] = {
                    "mse_daily": paired_daily_block_wilcoxon(se_prism[smask], se_b[smask], sidx_te[smask], day_te[smask]),
                    "winkler90_daily": paired_daily_block_wilcoxon(winkler_prism[smask], wink_b[smask], sidx_te[smask], day_te[smask]),
                    "res95_pinball_daily": paired_daily_block_wilcoxon(res_pb_prism[smask], rpb_b[smask], sidx_te[smask], day_te[smask]),
                }

        # Per-site breakdown for Test-2024 (all 7 sites individually)
        site_codes = [str(c) for c in corpus["site_codes"]]
        per_site = {}
        for s_i, scode in enumerate(site_codes):
            sm = sidx_te == s_i
            pm = eval_point_metrics(
                y_ghi_te[sm], preds_te["bw_solar_pv_prism"][sm], preds_te["smart_persistence"][sm], go_te[sm]
            )
            cf_s = calibrate_and_eval_conformal_grid_bounds(
                y_ghi_cal, preds_cal["bw_solar_pv_prism"], scale_adapt_cal,
                y_ghi_te[sm], preds_te["bw_solar_pv_prism"][sm], scale_adapt_te[sm],
                g_cs_te[sm], go_te[sm], alpha_pi=0.10, alpha_res=0.05,
            )
            per_site[scode] = {
                "role": "in_site" if int(corpus["site_roles"][s_i]) == 0 else "spatial_ood",
                "n_hours": int(np.sum(sm)),
                "prism_rmse": pm["rmse"],
                "prism_mae": pm["mae"],
                "prism_skill_vs_sp": pm["skill_vs_smart_pers"],
                "smart_pers_rmse": eval_point_metrics(
                    y_ghi_te[sm], preds_te["smart_persistence"][sm], preds_te["smart_persistence"][sm], go_te[sm]
                )["rmse"],
                "raw_ghi_rmse": eval_point_metrics(
                    y_ghi_te[sm], preds_te["abl_raw_ghi_no_clearsky"][sm], preds_te["smart_persistence"][sm], go_te[sm]
                )["rmse"],
                "pi90_coverage": cf_s["pi90_coverage"],
                "pi90_winkler": cf_s["pi90_winkler"],
                "res95_coverage": cf_s["res95_coverage"],
                "res95_mean_reserve_req": cf_s["res95_mean_reserve_req"],
            }

        # Print horizon scoreboard summary
        p_in = model_metrics["bw_solar_pv_prism"]["in_site_5"]
        p_ood = model_metrics["bw_solar_pv_prism"]["spatial_ood_2"]
        p_pool = model_metrics["bw_solar_pv_prism"]["pooled_7"]
        c_pool = conformal_metrics["bw_solar_pv_prism"]["pooled_7"]
        c_homo = conformal_metrics["abl_homoscedastic_conformal"]["pooled_7"]
        sp_pool = model_metrics["smart_persistence"]["pooled_7"]
        raw_pool = model_metrics["abl_raw_ghi_no_clearsky"]["pooled_7"]
        print(
            f"[RESULT h={h}h in {time.time()-t_h:.1f}s] PRISM Pooled RMSE={p_pool['rmse']:.2f} W/m^2 "
            f"(InSite={p_in['rmse']:.2f}, OOD={p_ood['rmse']:.2f}) | Skill={100*p_pool['skill_vs_smart_pers']:+.2f}% "
            f"vs SmartPers={sp_pool['rmse']:.2f}, RawGHI={raw_pool['rmse']:.2f}",
            flush=True,
        )
        print(
            f"  [CONFORMAL h={h}h] PRISM PI90 Cov={100*c_pool['pi90_coverage']:.2f}% (Ramp={100*c_pool['pi90_ramp_coverage']:.2f}%), "
            f"Winkler={c_pool['pi90_winkler']:.1f} vs Homo={c_homo['pi90_winkler']:.1f} | "
            f"Res95 Cov={100*c_pool['res95_coverage']:.2f}% (Req={c_pool['res95_mean_reserve_req']:.1f} vs Homo={c_homo['res95_mean_reserve_req']:.1f} W/m^2)",
            flush=True,
        )

        horizon_summaries[f"h{h}"] = {
            "horizon_hours": h,
            "counts": {
                "train_2020_2022": n_tr,
                "cal_2023": n_cal,
                "test_2024_in_site_5": n_in,
                "test_2024_spatial_ood_2": n_ood,
                "test_2024_pooled_7": int(len(y_ghi_te)),
            },
            "superlearner_weights": {m: float(w_prism[i]) for i, m in enumerate(BASE_FAMILIES)},
            "abl_no_cnn_weights": {m: float(w_nocnn[i]) for i, m in enumerate(BASE_FAMILIES[:4])},
            "models": model_metrics,
            "conformal_grid_bounds": conformal_metrics,
            "paired_daily_wilcoxon_vs_prism": wilcoxon_table,
            "per_site_2024": per_site,
        }

        # Store full arrays for zero-shared-code independent offline NPZ replay
        replay_store[f"h{h}_y_cal"] = y_ghi_cal.astype(np.float64)
        replay_store[f"h{h}_y_test"] = y_ghi_te.astype(np.float64)
        replay_store[f"h{h}_g_cs_cal"] = g_cs_cal.astype(np.float64)
        replay_store[f"h{h}_g_cs_test"] = g_cs_te.astype(np.float64)
        replay_store[f"h{h}_ghi_orig_test"] = go_te.astype(np.float64)
        replay_store[f"h{h}_site_idx_test"] = sidx_te.astype(np.int8)
        replay_store[f"h{h}_site_role_test"] = role_te.astype(np.int8)
        replay_store[f"h{h}_day_id_test"] = day_te.astype(np.int64)
        replay_store[f"h{h}_scale_adapt_cal"] = scale_adapt_cal.astype(np.float64)
        replay_store[f"h{h}_scale_adapt_test"] = scale_adapt_te.astype(np.float64)
        for mk in ALL_MODELS:
            replay_store[f"h{h}_{mk}_cal"] = preds_cal[mk].astype(np.float64)
            replay_store[f"h{h}_{mk}_test"] = preds_te[mk].astype(np.float64)

    # Compute Cross-Horizon Macro Averages (mean across h=1h, 3h, 6h)
    macro_models = {}
    for mk in ALL_MODELS:
        macro_models[mk] = {}
        for sk in ("in_site_5", "spatial_ood_2", "pooled_7"):
            macro_models[mk][sk] = {
                "macro_rmse": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["rmse"] for h in HORIZONS])),
                "macro_mae": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["mae"] for h in HORIZONS])),
                "macro_nrmse_pct": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["nrmse_pct"] for h in HORIZONS])),
                "macro_r2": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["r2"] for h in HORIZONS])),
                "macro_skill_vs_sp": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["skill_vs_smart_pers"] for h in HORIZONS])),
                "macro_ramp_top20_rmse": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["ramp_top20_rmse"] for h in HORIZONS])),
                "macro_pi90_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_coverage"] for h in HORIZONS])),
                "macro_pi90_ramp_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_ramp_coverage"] for h in HORIZONS])),
                "macro_pi90_winkler": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_winkler"] for h in HORIZONS])),
                "macro_pi90_width": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_mean_width"] for h in HORIZONS])),
                "macro_res95_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_coverage"] for h in HORIZONS])),
                "macro_res95_ramp_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_ramp_coverage"] for h in HORIZONS])),
                "macro_res95_reserve_req": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_mean_reserve_req"] for h in HORIZONS])),
                "macro_res95_pinball": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_pinball"] for h in HORIZONS])),
            }

    np.savez_compressed(REPLAY_PATH, **replay_store)
    elapsed = time.time() - t_start

    summary = {
        "benchmark_id": "BW-SOLAR-PV-PRISM",
        "author": "Theo Coleman (BespokeWorks AI Ltd)",
        "hardware": device_name,
        "cloud_spend_usd": 0.0,
        "elapsed_seconds": float(elapsed),
        "corpus": {
            "source": "NASA Langley Research Center POWER (CERES SYN1deg Ed. 4.1 + MERRA-2)",
            "n_sites": 7,
            "in_site_codes": ["BON", "DRA", "FPK", "PSU", "SXF"],
            "spatial_ood_codes": ["TBL", "GWN"],
            "years": "2020-2024",
            "total_site_hours": int(corpus["data"].shape[0] * corpus["data"].shape[1]),
        },
        "horizons": list(HORIZONS),
        "models_list": list(ALL_MODELS),
        "causality_hostile_corruption_audit": causality_audit,
        "shuffled_target_null_control": null_control,
        "macro_3horizon_scoreboard": macro_models,
        "by_horizon": horizon_summaries,
        "artifacts": {
            "replay_npz": REPLAY_PATH.name,
            "replay_bytes": REPLAY_PATH.stat().st_size,
            "replay_sha256": _sha256(REPLAY_PATH),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] BW-SOLAR-PV-PRISM complete in {elapsed:.1f}s")
    print(f"  Summary: {SUMMARY_PATH.name} ({SUMMARY_PATH.stat().st_size:,} bytes, SHA-256 {_sha256(SUMMARY_PATH)})")
    print(f"  Replay : {REPLAY_PATH.name} ({REPLAY_PATH.stat().st_size:,} bytes, SHA-256 {_sha256(REPLAY_PATH)})")


if __name__ == "__main__":
    main()
