"""Hostile OP-16 Verification Suite for BW-SOLAR-PV-PRISM on Official NASA POWER 7-Site Corpus.

Checks:
1. Official 35-file NASA POWER (2020-2024 x 7 US SURFRAD sites) raw JSON SHA-256 & NPZ cache integrity.
2. Strict temporal (Train 2020-2022 / Cal 2023 / Test 2024) & spatial (5 In-Site / 2 Spatial-OOD) zero overlap.
3. Bit-exact 0.000000e+00 hostile +1e9 future-timestep corruption invariance on ALL tabular feature views,
   24h sequence tensors, FiLM conditioning tensors, AND PyTorch SolarPhysicsFiLMNet forward output.
4. 5-seed shuffled-target null control proving zero target leakage in the causal feature pipeline.
5. Independent ZERO-SHARED-CODE float64 NPZ replay across ALL 14 models x 3 horizons x 3 slices (126 evals),
   exact Split-Conformal 90% PI & 95% Spinning-Reserve metrics, and Paired Daily-Block Wilcoxon p-values.
6. Strictly generic repo-wide hygiene across ALL *.py, *.md, *.json files (zero em/en dashes, zero commercial
   restrictions / TabPFN, zero local user-directory paths, zero secrets, zero at-handles).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import RidgeCV

from solar_pv_models import SolarPhysicsFiLMNet
from solar_pv_physics import (
    CACHE_PATH,
    DATA_DIR,
    HORIZONS,
    MANIFEST_PATH,
    RESULTS_DIR,
    ROOT,
    build_horizon_dataset,
    load_solar_corpus,
)

SUMMARY_PATH = RESULTS_DIR / "solar_pv_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "solar_pv_replay.npz"
PAPER_PATH = ROOT / "BW_SOLAR_PV_PRISM_PAPER.md"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_nasa_power_sha256_and_counts():
    assert MANIFEST_PATH.exists(), "Missing manifest_solar_pv_sha256.json"
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert man["counts"]["n_sites"] == 7
    assert man["counts"]["n_in_site"] == 5
    assert man["counts"]["n_spatial_ood_sites"] == 2
    assert man["counts"]["n_raw_files"] == 35
    assert man["counts"]["n_hours_per_site"] == 43848
    assert man["counts"]["total_site_hours"] == 7 * 43848

    assert CACHE_PATH.exists(), "Missing solar_pv_7site_2020_2024.npz"
    assert CACHE_PATH.stat().st_size == man["cache_file"]["bytes"]
    assert _sha256(CACHE_PATH) == man["cache_file"]["sha256"]

    for fname, meta in man["raw_files"].items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing raw NASA POWER file: {fname}"
        assert p.stat().st_size == meta["bytes"], f"Byte mismatch on {fname}"
        assert _sha256(p) == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_2_strict_temporal_and_spatial_disjointness():
    corpus = load_solar_corpus()
    diffs = np.diff(corpus["epoch_sec"])
    assert np.all(diffs == 3600), "Non-hourly timestamp gap in corpus"

    in_sites = set(corpus["site_codes"][corpus["site_roles"] == 0].tolist())
    ood_sites = set(corpus["site_codes"][corpus["site_roles"] == 1].tolist())
    assert len(in_sites) == 5 and len(ood_sites) == 2
    assert len(in_sites & ood_sites) == 0

    for h in HORIZONS:
        d = build_horizon_dataset(corpus, horizon=h)
        tr_m = (d["site_role"] == 0) & (d["target_year"] <= 2022)
        cal_m = (d["site_role"] == 0) & (d["target_year"] == 2023)
        te_in_m = (d["site_role"] == 0) & (d["target_year"] == 2024)
        te_ood_m = (d["site_role"] == 1) & (d["target_year"] == 2024)

        assert int(np.sum(tr_m)) > 40000
        assert int(np.sum(cal_m)) > 14000
        assert int(np.sum(te_in_m)) > 14000
        assert int(np.sum(te_ood_m)) > 5500

        # Zero pairwise overlap across all 4 partitions
        assert int(np.sum(tr_m & cal_m)) == 0
        assert int(np.sum(tr_m & te_in_m)) == 0
        assert int(np.sum(tr_m & te_ood_m)) == 0
        assert int(np.sum(cal_m & te_in_m)) == 0
        assert int(np.sum(cal_m & te_ood_m)) == 0
        assert int(np.sum(te_in_m & te_ood_m)) == 0

        # Strict chronological ordering: max origin_t in train < min origin_t in cal < min origin_t in test
        assert int(d["origin_t"][tr_m].max()) < int(d["origin_t"][cal_m].min())
        assert int(d["origin_t"][cal_m].max()) < int(d["origin_t"][te_in_m].min())


def test_3_hostile_future_corruption_invariance_1e9():
    """Corrupt ALL observations after t_cut=30000 with +1e9 across ALL 9 channels
    and verify bit-exact 0.000000e+00 drift on every tabular view, 24h sequence tensor,
    FiLM condition tensor, and PyTorch SolarPhysicsFiLMNet forward output.
    """
    corpus = load_solar_corpus()
    t_cut = 30000
    corrupt = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in corpus.items()}
    corrupt["data"][:, t_cut + 1 :, :] = 1e9

    torch.manual_seed(7)
    net = SolarPhysicsFiLMNet(seq_channels=10, cond_dim=12, hidden=32)
    net.eval()

    for h in HORIZONS:
        d_clean = build_horizon_dataset(corpus, horizon=h)
        d_corr = build_horizon_dataset(corrupt, horizon=h)
        m_pre = d_clean["origin_t"] <= t_cut
        assert np.array_equal(m_pre, d_corr["origin_t"] <= t_cut)

        for key in ("X_prism", "X_no_thermo", "X_raw_ghi", "seq_x", "cond_x"):
            drift = float(np.max(np.abs(d_clean[key][m_pre] - d_corr[key][m_pre])))
            assert drift == 0.0, f"Future leak detected at h={h} in {key}: max_drift={drift}"

        # Also verify live PyTorch SolarPhysicsFiLMNet forward pass invariance on boundary samples
        idx_sub = np.where(m_pre)[0][-256:]
        with torch.no_grad():
            o_clean = net(
                torch.from_numpy(d_clean["seq_x"][idx_sub]),
                torch.from_numpy(d_clean["cond_x"][idx_sub]),
            ).numpy()
            o_corr = net(
                torch.from_numpy(d_corr["seq_x"][idx_sub]),
                torch.from_numpy(d_corr["cond_x"][idx_sub]),
            ).numpy()
        nn_drift = float(np.max(np.abs(o_clean - o_corr)))
        assert nn_drift == 0.0, f"PyTorch SolarPhysicsFiLMNet future leak at h={h}: {nn_drift}"


def test_4_shuffled_target_null_control():
    corpus = load_solar_corpus()
    d = build_horizon_dataset(corpus, horizon=1)
    tr_m = (d["site_role"] == 0) & (d["target_year"] <= 2022)
    te_m = d["target_year"] == 2024
    X_tr, X_te = d["X_prism"][tr_m], d["X_prism"][te_m]
    y_tr, y_te = d["y_kt"][tr_m], d["y_kt"][te_m]

    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    Z_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    Z_te = np.clip((X_te - mu) / sd, -6.0, 6.0)

    r2s = []
    for seed in (101, 202, 303, 404, 505):
        rng = np.random.default_rng(seed)
        y_shuf = rng.permutation(y_tr)
        m = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(Z_tr, y_shuf)
        pred = m.predict(Z_te)
        ss_res = float(np.sum((pred - y_te) ** 2))
        ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
        r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
    assert float(np.mean(r2s)) < 0.02, f"Shuffled-target null suspiciously high: {r2s}"


def test_5_independent_zero_shared_code_npz_replay():
    """Recompute EVERY point, ramp, Split-Conformal 90% PI / 95% Reserve, and Paired Daily-Block
    Wilcoxon metric from raw float64 arrays in solar_pv_replay.npz without calling ANY helper
    from solar_pv_physics.py.
    """
    assert SUMMARY_PATH.exists() and REPLAY_PATH.exists()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert _sha256(REPLAY_PATH) == summary["artifacts"]["replay_sha256"]
    z = np.load(REPLAY_PATH, allow_pickle=False)

    def _indep_point(yt, yp, ysp, go):
        err = yp - yt
        rmse = float(np.sqrt(np.mean(err * err)))
        mae = float(np.mean(np.abs(err)))
        nrmse = float(100.0 * rmse / max(float(np.mean(yt)), 1e-8))
        r2 = float(1.0 - np.sum(err * err) / max(float(np.sum((yt - np.mean(yt)) ** 2)), 1e-12))
        rmse_sp = float(np.sqrt(np.mean((ysp - yt) ** 2)))
        skill = float(1.0 - rmse / max(rmse_sp, 1e-12))
        rmag = np.abs(yt - go)
        rm = rmag >= float(np.quantile(rmag, 0.80))
        r_rmse = float(np.sqrt(np.mean(err[rm] ** 2)))
        r_mae = float(np.mean(np.abs(err[rm])))
        return rmse, mae, nrmse, r2, skill, r_rmse, r_mae

    def _indep_conformal(yc, pc, sc, yt, pt, st, gcst, go):
        nc = len(yc)
        sc_safe = np.maximum(sc, 1e-3)
        st_safe = np.maximum(st, 1e-3)
        q2 = float(np.quantile(np.abs(yc - pc) / sc_safe, min(1.0, np.ceil((nc + 1) * 0.90) / nc), method="higher"))
        lo = np.clip(pt - q2 * st_safe, 0.0, 1.35 * gcst)
        hi = np.clip(pt + q2 * st_safe, 0.0, 1.35 * gcst)
        cov = (yt >= lo) & (yt <= hi)
        w = hi - lo
        wink = w + 20.0 * np.maximum(0.0, lo - yt) + 20.0 * np.maximum(0.0, yt - hi)

        qr = float(np.quantile((pc - yc) / sc_safe, min(1.0, np.ceil((nc + 1) * 0.95) / nc), method="higher"))
        lres = np.clip(pt - max(0.0, qr) * st_safe, 0.0, 1.35 * gcst)
        safe = yt >= lres
        req = np.maximum(0.0, pt - lres)
        rpb = np.maximum(0.05 * (yt - lres), -0.95 * (yt - lres))

        rmag = np.abs(yt - go)
        rm = rmag >= float(np.quantile(rmag, 0.80))
        return {
            "pi90_coverage": float(np.mean(cov)),
            "pi90_ramp_coverage": float(np.mean(cov[rm])),
            "pi90_mean_width": float(np.mean(w)),
            "pi90_winkler": float(np.mean(wink)),
            "res95_coverage": float(np.mean(safe)),
            "res95_ramp_coverage": float(np.mean(safe[rm])),
            "res95_mean_reserve_req": float(np.mean(req)),
            "res95_pinball": float(np.mean(rpb)),
            "wink_arr": wink,
            "rpb_arr": rpb,
        }

    def _indep_daily_wilcoxon(la, lb, sidx, did):
        keys = sidx.astype(np.int64) * 100000 + did.astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        ma = np.bincount(inv, weights=la, minlength=len(uniq)) / np.maximum(cnt, 1.0)
        mb = np.bincount(inv, weights=lb, minlength=len(uniq)) / np.maximum(cnt, 1.0)
        diff = ma - mb
        wins = int(np.sum(diff < -1e-12))
        losses = int(np.sum(diff > 1e-12))
        pval = 1.0 if np.all(np.abs(diff) <= 1e-12) else float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox")[1])
        return wins, losses, pval

    max_drift = 0.0
    for h in HORIZONS:
        hs = summary["by_horizon"][f"h{h}"]
        yc = z[f"h{h}_y_cal"]
        yt = z[f"h{h}_y_test"]
        gcst = z[f"h{h}_g_cs_test"]
        go = z[f"h{h}_ghi_orig_test"]
        sidx = z[f"h{h}_site_idx_test"]
        srole = z[f"h{h}_site_role_test"]
        did = z[f"h{h}_day_id_test"]
        sc_a_cal = z[f"h{h}_scale_adapt_cal"]
        sc_a_te = z[f"h{h}_scale_adapt_test"]
        ysp = z[f"h{h}_smart_persistence_test"]

        slices = {
            "in_site_5": srole == 0,
            "spatial_ood_2": srole == 1,
            "pooled_7": np.ones(len(yt), dtype=bool),
        }

        prism_cf_pool = _indep_conformal(
            yc, z[f"h{h}_bw_solar_pv_prism_cal"], sc_a_cal,
            yt, z[f"h{h}_bw_solar_pv_prism_test"], sc_a_te, gcst, go,
        )
        se_prism = (z[f"h{h}_bw_solar_pv_prism_test"] - yt) ** 2

        for mk in summary["models_list"]:
            pc = z[f"h{h}_{mk}_cal"]
            pt = z[f"h{h}_{mk}_test"]
            sc_c = sc_a_cal if mk == "bw_solar_pv_prism" else np.ones_like(yc)
            sc_t = sc_a_te if mk == "bw_solar_pv_prism" else np.ones_like(yt)

            for sk, sm in slices.items():
                rmse, mae, nrmse, r2, skill, r_rmse, r_mae = _indep_point(yt[sm], pt[sm], ysp[sm], go[sm])
                logged = hs["models"][mk][sk]
                for val, key in (
                    (rmse, "rmse"), (mae, "mae"), (nrmse, "nrmse_pct"),
                    (r2, "r2"), (skill, "skill_vs_smart_pers"),
                    (r_rmse, "ramp_top20_rmse"), (r_mae, "ramp_top20_mae"),
                ):
                    d_err = abs(val - logged[key])
                    max_drift = max(max_drift, d_err)
                    assert d_err < 1e-6, f"Point drift h={h} {mk} {sk} {key}: {d_err}"

                cf = _indep_conformal(yc, pc, sc_c, yt[sm], pt[sm], sc_t[sm], gcst[sm], go[sm])
                clog = hs["conformal_grid_bounds"][mk][sk]
                for key in (
                    "pi90_coverage", "pi90_ramp_coverage", "pi90_mean_width", "pi90_winkler",
                    "res95_coverage", "res95_ramp_coverage", "res95_mean_reserve_req", "res95_pinball",
                ):
                    d_err = abs(cf[key] - clog[key])
                    max_drift = max(max_drift, d_err)
                    assert d_err < 1e-6, f"Conformal drift h={h} {mk} {sk} {key}: {d_err}"

            if mk != "bw_solar_pv_prism":
                se_b = (pt - yt) ** 2
                cf_b_pool = _indep_conformal(yc, pc, np.ones_like(yc), yt, pt, np.ones_like(yt), gcst, go)
                for sk, sm in slices.items():
                    wlog = hs["paired_daily_wilcoxon_vs_prism"][mk][sk]
                    for la, lb, wk in (
                        (se_prism[sm], se_b[sm], "mse_daily"),
                        (prism_cf_pool["wink_arr"][sm], cf_b_pool["wink_arr"][sm], "winkler90_daily"),
                        (prism_cf_pool["rpb_arr"][sm], cf_b_pool["rpb_arr"][sm], "res95_pinball_daily"),
                    ):
                        w_cnt, l_cnt, pv = _indep_daily_wilcoxon(la, lb, sidx[sm], did[sm])
                        assert w_cnt == wlog[wk]["wins"] and l_cnt == wlog[wk]["losses"]
                        assert abs(pv - wlog[wk]["wilcoxon_p"]) < 1e-9

    assert max_drift < 1e-6


def test_6_generic_hygiene_zero_dashes_handles_paths_tabpfn():
    """Scan ALL *.py, *.md, *.json deliverables with strictly generic regexes only."""
    secret_or_path_re = re.compile(
        r"(BEGIN (RSA|OPENSSH|EC|PGP) PRIVATE KEY"
        r"|AKIA[0-9A-Z]{16}"
        r"|ghp_[A-Za-z0-9]{20,}"
        r"|sk-[A-Za-z0-9]{20,}"
        r"|[A-Za-z]:\\Users\\)",
        re.IGNORECASE,
    )
    tabpfn_re = re.compile(r"\btabpfn\b", re.IGNORECASE)
    at_char = chr(64)
    checked = 0

    for ext in ("*.py", "*.md", "*.json"):
        for p in sorted(ROOT.rglob(ext)):
            parts = set(p.parts)
            if ".pytest_cache" in parts or "__pycache__" in parts:
                continue
            # Raw verbatim NASA POWER JSON files in data/ are upstream federal payloads
            if p.parent == DATA_DIR and p.name.startswith("nasa_power_"):
                continue
            txt = p.read_text(encoding="utf-8")
            checked += 1
            assert "\u2014" not in txt, f"Em dash U+2014 found in {p.name}"
            assert "\u2013" not in txt, f"En dash U+2013 found in {p.name}"
            assert at_char not in txt, f"Forbidden at-character found in {p.name}"
            assert secret_or_path_re.search(txt) is None, f"Secret or local user path found in {p.name}"
            if p.name != Path(__file__).name:
                assert tabpfn_re.search(txt) is None, f"Commercial-restricted reference in {p.name}"
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert "tabpfn" not in alias.name.lower()
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        assert "tabpfn" not in node.module.lower()

    assert checked >= 7, f"Expected at least 7 scanned deliverables, found {checked}"
