"""Senior-reviewer rigor suite:
  1. App 1 (CD&S 1,074 unique): Apples-to-apples Fused3+Color baselines vs SSDR MM PHO
     on the identical inner training fold (fixes asymmetric baseline split/feature budget).
  2. App 1 Paired cluster bootstrap 95% CIs (B=5,000 over dHash64 groups) for QWK/MAE/NLL/RPS/Brier.
  3. App 1 Leave-One-Date-Out (LODO) check: 2020-07-15 (n=171) <-> 2020-07-19 (n=906).
  4. App 2 (Perambalur 2025, n=1,436): Validation-calibrated Beta-Binomial dispersion phi*
     for tree baselines (fixes in-sample training residual bias in _tree_worker.py),
     plus Newey-West HAC (lag=6) Diebold-Mariano tests and 7-day moving-block bootstrap 95% CIs.

Writes additive reviewer-rigor CSVs/JSON and fig_reviewer_rigor_lodo_and_dm.png without
modifying raw data or earlier saved summary JSON files.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import gammaln
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "Code"
sys.path.insert(0, str(CODE_DIR / "src"))
sys.path.insert(0, str(CODE_DIR))

from baselines.models import (
    evaluate_ordinal_probs,
    run_tabular_count_baselines,
    run_tabular_ordinal_baselines,
    train_structured_gam_ssdr,
)
from scripts.run_real_cds_1077_nested import (
    build_color_splines,
    cluster_near_duplicates,
    extract_leaf_color_traits,
    extract_timm_features,
    fit_mm_pho_fold,
    fit_temp_on_inner_val,
    probs_from_eta_and_cuts,
)
from scripts.run_real_india_perambalur_app import load_merged_real_perambalur
from ssdr import compute_crps_beta_binomial, compute_qwk
from ssdr.data_pipeline import build_structured_design_matrix

METRICS = ROOT / "Experiments" / "metrics"
FIGS = ROOT / "Experiments" / "figures"
OV_FIGS = ROOT / "Overleaf" / "figures"
for d in [METRICS, FIGS, OV_FIGS]:
    d.mkdir(parents=True, exist_ok=True)


def _nll_per_sample(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y)), y])


def _rps_per_sample(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    cdf = np.cumsum(p[:, :-1], axis=1)
    grades = np.arange(p.shape[1] - 1)[None, :]
    yt = (y[:, None] <= grades).astype(np.float64)
    return np.sum((cdf - yt) ** 2, axis=1)


def _brier_per_sample(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return np.sum((p - oh) ** 2, axis=1)


def _crps_bb_per_sample(mu: np.ndarray, phi: np.ndarray, m_trials: int, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ks = np.arange(m_trials + 1, dtype=np.float64)
    m_f = float(m_trials)
    log_comb = gammaln(m_f + 1.0) - gammaln(ks + 1.0) - gammaln(m_f - ks + 1.0)
    nlls = np.empty(len(y), dtype=np.float64)
    crpss = np.empty(len(y), dtype=np.float64)
    for i, (mu_i, phi_i, y_i) in enumerate(zip(mu, phi, y)):
        a = max(float(mu_i) * float(phi_i), 1e-3)
        b = max((1.0 - float(mu_i)) * float(phi_i), 1e-3)
        log_num = gammaln(ks + a) + gammaln(m_f - ks + b) - gammaln(m_f + a + b)
        log_den = gammaln(a) + gammaln(b) - gammaln(a + b)
        pmf = np.exp(log_comb + log_num - log_den)
        pmf /= pmf.sum()
        cdf = np.cumsum(pmf)
        crpss[i] = np.sum((cdf - (ks >= y_i).astype(np.float64)) ** 2)
        nlls[i] = -np.log(max(pmf[int(y_i)], 1e-12))
    return nlls, crpss


def diebold_mariano_hac(d: np.ndarray, lag: int = 6) -> dict[str, float]:
    """Two-sided Diebold-Mariano test using Newey-West HAC variance (Bartlett kernel)."""
    x = np.asarray(d, dtype=np.float64)
    T = len(x)
    dbar = float(np.mean(x))
    xc = x - dbar
    gamma0 = float(np.dot(xc, xc) / T)
    lrv = gamma0
    for k in range(1, min(lag, T - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        gk = float(np.dot(xc[k:], xc[:-k]) / T)
        lrv += 2.0 * w * gk
    var_mean = max(lrv / T, 1e-18)
    stat = dbar / math.sqrt(var_mean)
    pval = float(2.0 * (1.0 - norm.cdf(abs(stat))))
    return {"mean_diff": round(dbar, 5), "dm_stat": round(stat, 3), "p_value": round(pval, 6)}


def moving_block_bootstrap_ci(d: np.ndarray, block_len: int = 7, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(d, dtype=np.float64)
    T = len(x)
    n_blocks = math.ceil(T / block_len)
    max_start = T - block_len
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:T]
        means[b] = x[idx].mean()
    return round(float(np.quantile(means, 0.025)), 5), round(float(np.quantile(means, 0.975)), 5)


def cluster_bootstrap_app1(
    y: np.ndarray,
    groups: np.ndarray,
    probs_ref: np.ndarray,
    probs_other: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    buckets = [np.where(inv == gi)[0] for gi in range(len(uniq_g))]
    n_g = len(uniq_g)

    nll_d = _nll_per_sample(probs_ref, y) - _nll_per_sample(probs_other, y)
    rps_d = _rps_per_sample(probs_ref, y) - _rps_per_sample(probs_other, y)
    bri_d = _brier_per_sample(probs_ref, y) - _brier_per_sample(probs_other, y)
    pr_ref = probs_ref.argmax(axis=1)
    pr_oth = probs_other.argmax(axis=1)
    mae_d = np.abs(pr_ref - y).astype(np.float64) - np.abs(pr_oth - y).astype(np.float64)

    qwk_b = np.empty(n_boot, dtype=np.float64)
    nll_b = np.empty(n_boot, dtype=np.float64)
    rps_b = np.empty(n_boot, dtype=np.float64)
    bri_b = np.empty(n_boot, dtype=np.float64)
    mae_b = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([buckets[g] for g in pick])
        qwk_b[b] = compute_qwk(y[idx], pr_ref[idx], 5) - compute_qwk(y[idx], pr_oth[idx], 5)
        nll_b[b] = nll_d[idx].mean()
        rps_b[b] = rps_d[idx].mean()
        bri_b[b] = bri_d[idx].mean()
        mae_b[b] = mae_d[idx].mean()

    def pack(arr, obs):
        lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        return {"diff": round(float(obs), 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "sig_95": bool(lo > 0 or hi < 0)}

    return {
        "qwk": pack(qwk_b, compute_qwk(y, pr_ref, 5) - compute_qwk(y, pr_oth, 5)),
        "mae": pack(mae_b, mae_d.mean()),
        "nll": pack(nll_b, nll_d.mean()),
        "rps": pack(rps_b, rps_d.mean()),
        "brier": pack(bri_b, bri_d.mean()),
    }


def run_app1_rigor() -> dict:
    print("=== [1/2] App 1: Fair Fused3+Color CV, Cluster Bootstrap CIs & Leave-One-Date-Out ===")
    df = pd.read_csv(ROOT / "Data" / "Metadata" / "cds_all_1077_manifest.csv")
    df = df.drop_duplicates(subset=["sha256_orig"]).reset_index(drop=True)
    groups = cluster_near_duplicates(df["dhash64_hex"].tolist(), max_hamming=4)
    y = df["grade_0_4"].to_numpy(dtype=np.int64)
    paths = [ROOT / p for p in df["local_224_path"].tolist()]
    dates = df["exif_datetime"].astype(str).str[:10].to_numpy()
    print(f"  Unique={len(df)} | groups={len(np.unique(groups))} | dates={dict(zip(*np.unique(dates, return_counts=True)))}")

    color_df = extract_leaf_color_traits(paths)
    X_color = color_df.to_numpy(dtype=np.float32)

    feats = {}
    for label, tid in [("ResNet18", "resnet18"), ("EfficientNetB0", "efficientnet_b0"), ("ViT_Tiny", "vit_tiny_patch16_224")]:
        feats[label] = extract_timm_features(tid, paths, batch_size=32)

    # A. Apples-to-apples nested 5-fold: identical tr split AND identical Fused3+Color features
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    base_names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
    oof_fair: dict[str, np.ndarray] = {f"{nm} (Fair Fused3+Color, tr)": np.zeros((len(df), 5)) for nm in base_names}
    oof_fair["SSDR_MM_LeafColor+Fused3_PHO_NestedTS"] = np.zeros((len(df), 5))
    seeds = [42, 101, 202, 303, 404]

    for fi, (tr_full, te) in enumerate(outer_cv.split(np.zeros(len(df)), y, groups)):
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + fi)
        itr_rel, iva_rel = next(inner_cv.split(np.zeros(len(tr_full)), y[tr_full], groups[tr_full]))
        tr, va = tr_full[itr_rel], tr_full[iva_rel]

        pca_tr, pca_va, pca_te = [], [], []
        for bl in ["ResNet18", "EfficientNetB0", "ViT_Tiny"]:
            pca = PCA(n_components=32, random_state=42)
            pca_tr.append(pca.fit_transform(feats[bl][tr]))
            pca_va.append(pca.transform(feats[bl][va]))
            pca_te.append(pca.transform(feats[bl][te]))
        Zf_tr = np.hstack(pca_tr).astype(np.float32)
        Zf_va = np.hstack(pca_va).astype(np.float32)
        Zf_te = np.hstack(pca_te).astype(np.float32)

        # Baselines get exact same tr rows and exact same Fused3+Color matrix
        Xb_tr = np.hstack([Zf_tr, X_color[tr]]).astype(np.float32)
        Xb_te = np.hstack([Zf_te, X_color[te]]).astype(np.float32)
        rt = run_tabular_ordinal_baselines(Xb_tr, y[tr], Xb_te, y[te], num_classes=5, seed=42 + fi)
        for nm, (_, pr) in rt.items():
            oof_fair[f"{nm} (Fair Fused3+Color, tr)"][te] = pr

        Xc_tr, Xc_va, Xc_te, S_pen = build_color_splines(X_color[tr], X_color[va], X_color[te], n_basis=6)
        ev_m, et_m, cm_m = [], [], []
        for s in seeds:
            ev_i, et_i, c_i, _, _, _, _ = fit_mm_pho_fold(Xc_tr, Xc_va, Xc_te, S_pen, Zf_tr, Zf_va, Zf_te, y[tr], l2_img=0.10, seed=s + fi * 19)
            ev_m.append(ev_i); et_m.append(et_i); cm_m.append(c_i)
        cm = np.mean(cm_m, axis=0)
        t_fold = fit_temp_on_inner_val(np.mean(ev_m, axis=0), cm, y[va])
        oof_fair["SSDR_MM_LeafColor+Fused3_PHO_NestedTS"][te] = np.mean(
            [probs_from_eta_and_cuts(et_m[si], cm, t_fold) for si in range(5)], axis=0
        )

    fair_rows = [{"model": k, **evaluate_ordinal_probs(v, y)} for k, v in oof_fair.items()]
    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(METRICS / "app1_fair_fused3_comparison.csv", index=False)
    print("\n  Fair Apples-to-Apples Fused3+Color (same tr rows):")
    print(fair_df.to_string(index=False))

    # Paired cluster bootstrap CIs (SSDR MM Fused3 minus each fair baseline)
    ref_p = oof_fair["SSDR_MM_LeafColor+Fused3_PHO_NestedTS"]
    boot_rows = []
    boot_dict = {}
    for nm in base_names:
        k = f"{nm} (Fair Fused3+Color, tr)"
        res = cluster_bootstrap_app1(y, groups, ref_p, oof_fair[k], n_boot=5000, seed=42)
        boot_dict[nm] = res
        boot_rows.append({
            "baseline": nm,
            **{f"{m}_{s}": res[m][s] for m in ["qwk", "mae", "nll", "rps", "brier"] for s in ["diff", "ci95_lo", "ci95_hi", "sig_95"]},
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(METRICS / "app1_bootstrap_cis.csv", index=False)
    print("\n  Paired cluster bootstrap 95% CIs (SSDR MM Fused3 - Baseline):")
    for r in boot_rows:
        print(f"    vs {r['baseline']:18s}: dQWK={r['qwk_diff']:+.4f} [{r['qwk_ci95_lo']:+.4f},{r['qwk_ci95_hi']:+.4f}] | dNLL={r['nll_diff']:+.4f} [{r['nll_ci95_lo']:+.4f},{r['nll_ci95_hi']:+.4f}] | dRPS={r['rps_diff']:+.4f} [{r['rps_ci95_lo']:+.4f},{r['rps_ci95_hi']:+.4f}]")

    # B. Leave-One-Date-Out (LODO): train on one date, test on the other
    lodo_rows = []
    uniq_dates = sorted(np.unique(dates))
    for te_date in uniq_dates:
        tr_all = np.where(dates != te_date)[0]
        te_idx = np.where(dates == te_date)[0]
        # Inner split inside tr_all for nested T*
        icv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=77)
        ir, iv = next(icv.split(np.zeros(len(tr_all)), y[tr_all], groups[tr_all]))
        tr_i, va_i = tr_all[ir], tr_all[iv]

        p_tr, p_va, p_te = [], [], []
        for bl in ["ResNet18", "EfficientNetB0", "ViT_Tiny"]:
            pca = PCA(n_components=32, random_state=42)
            p_tr.append(pca.fit_transform(feats[bl][tr_i]))
            p_va.append(pca.transform(feats[bl][va_i]))
            p_te.append(pca.transform(feats[bl][te_idx]))
        Zf_tr = np.hstack(p_tr).astype(np.float32)
        Zf_va = np.hstack(p_va).astype(np.float32)
        Zf_te = np.hstack(p_te).astype(np.float32)

        Xb_tr = np.hstack([Zf_tr, X_color[tr_i]]).astype(np.float32)
        Xb_te = np.hstack([Zf_te, X_color[te_idx]]).astype(np.float32)
        rt = run_tabular_ordinal_baselines(Xb_tr, y[tr_i], Xb_te, y[te_idx], num_classes=5, seed=42)
        for nm, (m, _) in rt.items():
            lodo_rows.append({"test_date": te_date, "n_train": int(len(tr_i)), "n_test": int(len(te_idx)), "model": nm, **m})

        Xc_tr, Xc_va, Xc_te, S_pen = build_color_splines(X_color[tr_i], X_color[va_i], X_color[te_idx], n_basis=6)
        ev_m, et_m, cm_m = [], [], []
        for s in seeds:
            ev_s, et_s, c_s, _, _, _, _ = fit_mm_pho_fold(Xc_tr, Xc_va, Xc_te, S_pen, Zf_tr, Zf_va, Zf_te, y[tr_i], l2_img=0.10, seed=s)
            ev_m.append(ev_s); et_m.append(et_s); cm_m.append(c_s)
        cm = np.mean(cm_m, axis=0)
        t_opt = fit_temp_on_inner_val(np.mean(ev_m, axis=0), cm, y[va_i])
        pr_ssdr = np.mean([probs_from_eta_and_cuts(et_m[si], cm, t_opt) for si in range(5)], axis=0)
        m_ssdr = evaluate_ordinal_probs(pr_ssdr, y[te_idx])
        lodo_rows.append({"test_date": te_date, "n_train": int(len(tr_i)), "n_test": int(len(te_idx)), "model": "SSDR_MM_Fused3_PHO_TS", **m_ssdr})

    lodo_df = pd.DataFrame(lodo_rows)
    lodo_df.to_csv(METRICS / "app1_lodo_date_shift.csv", index=False)
    print("\n  Leave-One-Date-Out (LODO) Temporal Shift:")
    print(lodo_df.to_string(index=False))

    # Grade distribution per date (important to report transparently!)
    date_dist = {
        dt: {f"G{g+1}": int(((dates == dt) & (y == g)).sum()) for g in range(5)}
        for dt in uniq_dates
    }
    return {
        "fair_fused3_comparison": fair_rows,
        "bootstrap_cis_ssdr_minus_baseline": boot_dict,
        "lodo_date_shift": lodo_rows,
        "date_grade_counts": date_dist,
    }


def run_app2_rigor() -> tuple[dict, pd.DataFrame]:
    print("\n=== [2/2] App 2: Fair Val-Calibrated Tree CRPS, HAC Diebold-Mariano & Block Bootstrap ===")
    df, feat_cols = load_merged_real_perambalur()
    y_cnt = df["target_leaf_wet_days_next7d"].round().astype(np.int64).clip(0, 7).to_numpy()
    tier_map = np.array([0, 1, 1, 2, 2, 3, 3, 4], dtype=np.int64)
    y_ord = tier_map[y_cnt]
    m_trials = np.full(len(df), 7, dtype=np.int64)
    tr = np.where((df["year"] <= 2023).to_numpy())[0]
    va = np.where((df["year"] == 2024).to_numpy())[0]
    te = np.where((df["year"] == 2025).to_numpy())[0]
    te_dates = df.iloc[te]["date"].to_numpy()

    tab_raw = df[feat_cols].to_numpy(dtype=np.float32)
    coords = df[["latitude", "longitude"]].to_numpy(dtype=np.float32)
    doy = df["doy"].to_numpy(dtype=np.float32)
    rad = 2.0 * np.pi * doy / 365.0
    X_tree = np.column_stack([tab_raw, np.sin(rad), np.cos(rad), coords]).astype(np.float32)

    spline_names = ["era5_sm0_7_7d_lag", "era5_dpd_7d_lag", "era5_rain_sum_7d_lag", "era5_cloud_7d_lag", "GWETROOT_7d_lag"]
    spline_idx = [feat_cols.index(nm) for nm in spline_names if nm in feat_cols]
    dm = build_structured_design_matrix(tab_raw, coords, doy, tr, va, te, spline_col_indices=spline_idx, n_bspline_basis=8, n_doy_basis=8, n_tps_basis=4)

    # Fair validation-calibrated Beta-Binomial tree baselines (phi* fit on held-out 2024!)
    cnt_trees_cal, tree_arrs = run_tabular_count_baselines(
        X_tree[tr], y_cnt[tr], X_tree[te], y_cnt[te],
        m_trials=7, seed=42, X_va=X_tree[va], y_va=y_cnt[va], return_per_sample=True,
    )
    bb_res = [
        train_structured_gam_ssdr(
            dm["X_tr"], y_cnt[tr], dm["X_va"], y_cnt[va], dm["X_te"], y_cnt[te],
            dm["penalty_tensor"], "beta_binomial",
            total_trials_tr=m_trials[tr], total_trials_va=m_trials[va], total_trials_te=m_trials[te],
            epochs=150, lr=0.04, seed=s,
        )
        for s in [42, 101, 202, 303, 404]
    ]
    mu_ens = np.mean([r["mu"] for r in bb_res], axis=0)
    phi_ens = np.mean([r["phi"] for r in bb_res], axis=0)
    mean_ens = np.mean([r["mean"] for r in bb_res], axis=0)
    ssdr_nll_cnt, ssdr_crps_cnt = _crps_bb_per_sample(mu_ens, phi_ens, 7, y_cnt[te])

    # Load previous in-sample-phi tree CRPS for transparent before/after comparison
    prev_cnt = pd.read_csv(METRICS / "app2_real_perambalur_count_metrics.csv").set_index("model")["crps_bb"].to_dict()

    # Daily cross-section-averaged differentials (T=359 unique dates in 2025; Newey-West lag=6)
    cnt_rows = []
    uniq_te_dates = sorted(np.unique(te_dates))
    date_idx = [np.where(te_dates == dt)[0] for dt in uniq_te_dates]

    for nm, m in cnt_trees_cal.items():
        diff_crps_i = ssdr_crps_cnt - tree_arrs[f"{nm}_crps"]
        diff_nll_i = ssdr_nll_cnt - tree_arrs[f"{nm}_nll"]
        d_crps_t = np.array([diff_crps_i[ix].mean() for ix in date_idx])
        d_nll_t = np.array([diff_nll_i[ix].mean() for ix in date_idx])
        dm_crps = diebold_mariano_hac(d_crps_t, lag=6)
        dm_nll = diebold_mariano_hac(d_nll_t, lag=6)
        lo_c, hi_c = moving_block_bootstrap_ci(d_crps_t, block_len=7, n_boot=5000, seed=42)
        cnt_rows.append({
            "baseline": nm,
            "tree_crps_old_insample_phi": prev_cnt.get(nm),
            "tree_crps_val2024_mle_phi": m["crps_bb_approx"],
            "tree_nll_val2024_mle_phi": m["nll"],
            "tree_phi_val2024": m["phi_val_mle"],
            "tree_mae": m["mae"],
            "tree_rmse": m["rmse"],
            "ssdr_5seed_crps": round(float(ssdr_crps_cnt.mean()), 4),
            "ssdr_5seed_nll": round(float(ssdr_nll_cnt.mean()), 4),
            "crps_diff_ssdr_minus_tree": dm_crps["mean_diff"],
            "crps_ci95_lo": lo_c,
            "crps_ci95_hi": hi_c,
            "crps_dm_stat_hac6": dm_crps["dm_stat"],
            "crps_dm_p_hac6": dm_crps["p_value"],
            "nll_diff_ssdr_minus_tree": dm_nll["mean_diff"],
            "nll_dm_stat_hac6": dm_nll["dm_stat"],
            "nll_dm_p_hac6": dm_nll["p_value"],
        })

    cnt_df = pd.DataFrame(cnt_rows)
    cnt_df.to_csv(METRICS / "app2_count_val_calibrated_dm_hac.csv", index=False)
    print("\n  Count 0..7 (Old in-sample phi vs Val-2024 MLE phi + Newey-West HAC lag=6 DM test):")
    print(cnt_df[["baseline", "tree_crps_old_insample_phi", "tree_crps_val2024_mle_phi", "tree_phi_val2024", "ssdr_5seed_crps", "crps_dm_stat_hac6", "crps_dm_p_hac6"]].to_string(index=False))

    # Ordinal HAC DM tests (SSDR GAM_CLM_5Seed_TS vs baselines)
    tree_ord = run_tabular_ordinal_baselines(X_tree[tr], y_ord[tr], X_tree[te], y_ord[te], num_classes=5, seed=42)
    gam_ord_res = [
        train_structured_gam_ssdr(dm["X_tr"], y_ord[tr], dm["X_va"], y_ord[va], dm["X_te"], y_ord[te], dm["penalty_tensor"], "cumulative_link", epochs=140, lr=0.03, seed=s)
        for s in [42, 101, 202, 303, 404]
    ]
    p_ens = np.mean([r["probs"] for r in gam_ord_res], axis=0)
    ssdr_onll = _nll_per_sample(p_ens, y_ord[te])
    ssdr_orps = _rps_per_sample(p_ens, y_ord[te])

    ord_rows = []
    for nm, (m_b, p_b) in tree_ord.items():
        d_nll_i = ssdr_onll - _nll_per_sample(p_b, y_ord[te])
        d_rps_i = ssdr_orps - _rps_per_sample(p_b, y_ord[te])
        d_nll_t = np.array([d_nll_i[ix].mean() for ix in date_idx])
        d_rps_t = np.array([d_rps_i[ix].mean() for ix in date_idx])
        dm_n = diebold_mariano_hac(d_nll_t, lag=6)
        dm_r = diebold_mariano_hac(d_rps_t, lag=6)
        lo_r, hi_r = moving_block_bootstrap_ci(d_rps_t, block_len=7, n_boot=5000, seed=42)
        ord_rows.append({
            "baseline": nm,
            "tree_nll": m_b["nll"], "ssdr_nll": round(float(ssdr_onll.mean()), 4),
            "nll_diff": dm_n["mean_diff"], "nll_dm_stat_hac6": dm_n["dm_stat"], "nll_dm_p_hac6": dm_n["p_value"],
            "tree_rps": m_b["rps"], "ssdr_rps": round(float(ssdr_orps.mean()), 4),
            "rps_diff": dm_r["mean_diff"], "rps_ci95_lo": lo_r, "rps_ci95_hi": hi_r,
            "rps_dm_stat_hac6": dm_r["dm_stat"], "rps_dm_p_hac6": dm_r["p_value"],
        })
    ord_df = pd.DataFrame(ord_rows)
    ord_df.to_csv(METRICS / "app2_ordinal_dm_hac.csv", index=False)
    print("\n  Ordinal 0..4 (SSDR GAM-CLM 5-Seed TS vs Baselines, HAC lag=6 DM test):")
    print(ord_df[["baseline", "tree_nll", "ssdr_nll", "nll_dm_stat_hac6", "nll_dm_p_hac6", "tree_rps", "ssdr_rps", "rps_dm_stat_hac6", "rps_dm_p_hac6"]].to_string(index=False))

    return {
        "n_unique_test_dates": len(uniq_te_dates),
        "ssdr_5seed_count_mae": round(float(np.mean(np.abs(mean_ens - y_cnt[te]))), 4),
        "ssdr_5seed_count_rmse": round(float(np.sqrt(np.mean((mean_ens - y_cnt[te]) ** 2))), 4),
        "ssdr_5seed_count_crps": round(float(ssdr_crps_cnt.mean()), 4),
        "ssdr_5seed_count_nll": round(float(ssdr_nll_cnt.mean()), 4),
        "count_val_calibrated_dm_hac": cnt_rows,
        "ordinal_dm_hac": ord_rows,
    }, cnt_df


def make_figure(app1: dict, app2_cnt: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=200)

    # A: App 1 Fair Fused3+Color QWK vs NLL
    fair = pd.DataFrame(app1["fair_fused3_comparison"])
    lbls = [m.split(" (")[0].replace("SSDR_MM_LeafColor+Fused3_PHO_NestedTS", "SSDR MM PHO") for m in fair["model"]]
    y_pos = np.arange(len(fair))
    colors = ["#1b7837" if "SSDR" in m else "#7f8c8d" for m in fair["model"]]
    axes[0].barh(y_pos, fair["qwk"], color=colors)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(lbls, fontsize=8.5)
    axes[0].invert_yaxis(); axes[0].set_xlim(0.75, 0.90)
    axes[0].set_xlabel("OOF QWK (Identical Fused3+Color, tr)")
    axes[0].set_title("A. App 1 Apples-to-Apples QWK")
    axes[0].grid(axis="x", alpha=0.25)

    # B: App 1 Leave-One-Date-Out QWK
    lodo = pd.DataFrame(app1["lodo_date_shift"])
    piv = lodo.pivot(index="model", columns="test_date", values="qwk")
    xp = np.arange(len(piv))
    w = 0.36
    cols = list(piv.columns)
    for ci, dt in enumerate(cols):
        axes[1].bar(xp + (ci - 0.5) * w, piv[dt].values, width=w, label=f"Test {dt}")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels([n.replace("SSDR_MM_Fused3_PHO_TS", "SSDR PHO").replace("LogisticRegression", "LogReg").replace("RandomForest", "RF") for n in piv.index], rotation=20, fontsize=8)
    axes[1].set_ylabel("QWK under Date Shift")
    axes[1].set_title("B. CD&S Leave-One-Date-Out Shift")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)

    # C: App 2 Old vs Val-2024 MLE phi CRPS vs SSDR Beta-Binomial
    xc = np.arange(len(app2_cnt))
    axes[2].bar(xc - 0.25, app2_cnt["tree_crps_old_insample_phi"], width=0.24, color="#bdbdbd", label="Old in-sample phi")
    axes[2].bar(xc, app2_cnt["tree_crps_val2024_mle_phi"], width=0.24, color="#2c7fb8", label="Val-2024 MLE phi")
    axes[2].bar(xc + 0.25, app2_cnt["ssdr_5seed_crps"], width=0.24, color="#1b7837", label="SSDR Beta-Binomial")
    axes[2].set_xticks(xc); axes[2].set_xticklabels(app2_cnt["baseline"], fontsize=8.5)
    axes[2].set_ylim(0, 1.68)
    axes[2].set_ylabel("2025 Count CRPS (Lower = Better)")
    axes[2].set_title("C. Fair Tree Calibration vs SSDR CRPS")
    axes[2].legend(fontsize=7.2, loc="upper center", ncol=3, frameon=True); axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = FIGS / "fig_reviewer_rigor_lodo_and_dm.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OV_FIGS / out.name)
    plt.close(fig)
    print(f"\nSaved {out}")


def main() -> None:
    t0 = time.time()
    app1 = run_app1_rigor()
    app2, app2_cnt = run_app2_rigor()
    make_figure(app1, app2_cnt)
    summary = {
        "purpose": "Reviewer-rigor audits: fair Fused3+Color CV, cluster bootstrap CIs, CD&S LODO, val-2024 MLE phi CRPS, HAC(lag=6) Diebold-Mariano tests",
        "app1": app1,
        "app2": app2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = METRICS / "reviewer_rigor_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
