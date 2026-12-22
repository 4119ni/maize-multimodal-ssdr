"""Execute full Phase 6 & 7 Multimodal SSDR benchmark suite (Track 2 Real + Track 1 3-Modality) and generate all figures.

Saves every metric strictly to Experiments/metrics/, test predictions to Experiments/predictions/,
and 300-DPI publication figures to Experiments/figures/ (and copies key figures to Overleaf/figures/).
Never overwrites Overleaf/sections/02_literature_review.tex or Literature_Review_PDFs/.
"""

from __future__ import annotations

import json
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = PROJECT_ROOT / "Code"
sys.path.insert(0, str(CODE_DIR / "src"))
sys.path.insert(0, str(CODE_DIR))

from baselines.models import (
    evaluate_ordinal_probs,
    run_tabular_count_baselines,
    run_tabular_ordinal_baselines,
    train_multimodal_ssdr_member,
    train_single_modality_baseline,
    train_structured_gam_ssdr,
)
from ssdr import (
    SSDRDeepEnsemble,
    TemperatureScaler,
    compute_brier,
    compute_ece,
    compute_nll_ordinal,
    compute_qwk,
    compute_rps,
)
from ssdr.data_pipeline import (
    build_structured_design_matrix,
    build_track1_controlled_multimodal_dataset,
    load_track2_perambalur_dataset,
)

EXP_DIR = PROJECT_ROOT / "Experiments"
METRICS_DIR = EXP_DIR / "metrics"
PRED_DIR = EXP_DIR / "predictions"
FIG_DIR = EXP_DIR / "figures"
OVERLEAF_FIG_DIR = PROJECT_ROOT / "Overleaf" / "figures"

for d in [METRICS_DIR, PRED_DIR, FIG_DIR, OVERLEAF_FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def run_track2_real_perambalur_experiments() -> dict:
    """Track 2: 100% REAL Perambalur NASA POWER (2021-2025) + SoilGrids 250m WCS."""
    print("\n================ TRACK 2: REAL PERAMBALUR DATA ================")
    data = load_track2_perambalur_dataset(PROJECT_ROOT)
    tr, va, te = data["train_idx"], data["val_idx"], data["test_idx"]
    print(f"Rows: total={len(data['y_ord'])} | train(2021-23)={len(tr)} | val(2024)={len(va)} | test(2025)={len(te)}")
    print(f"Weather cols ({len(data['weather_cols'])}), Soil cols ({len(data['soil_cols'])})")
    print("Ordinal risk grade counts (test 2025):", {k: int((data["y_ord"][te] == k).sum()) for k in range(5)})

    # Tabular raw matrix for tree baselines (weather lags + soil + cyclic sin/cos DOY + coords)
    doy_rad = 2.0 * np.pi * data["doy"] / 365.0
    X_tree = np.column_stack([
        data["tab_raw"],
        np.sin(doy_rad),
        np.cos(doy_rad),
        data["coords"],
    ]).astype(np.float32)

    # Structured design matrix for GAM / SSDR (train-only scalers, P-splines on key weather lags, cyclic DOY, optional TPS)
    key_spline_cols = [i for i, c in enumerate(data["tab_cols"]) if c in ("T2M_mean_7d_lag", "RH2M_mean_7d_lag", "PRECTOT_sum_7d_lag", "VPD_mean_7d_lag")]
    dm = build_structured_design_matrix(
        data["tab_raw"], data["coords"], data["doy"], tr, va, te,
        spline_col_indices=key_spline_cols,
        n_bspline_basis=8, n_doy_basis=8, n_tps_basis=4,
    )
    print("Structured matrix:", dm["X_tr"].shape, "| blocks:", [b["name"] for b in dm["block_meta"]])

    # 1. Ordinal Risk Index (0..4) — RF, XGBoost, LightGBM, CatBoost, Logistic + Structured SSDR (CLM + TempScale)
    tree_ord = run_tabular_ordinal_baselines(
        X_tree[tr], data["y_ord"][tr], X_tree[te], data["y_ord"][te], num_classes=5, seed=42
    )
    gam_ord = train_structured_gam_ssdr(
        dm["X_tr"], data["y_ord"][tr], dm["X_va"], data["y_ord"][va], dm["X_te"], data["y_ord"][te],
        penalty_tensor=dm["penalty_tensor"], dist_family="cumulative_link", epochs=120, lr=0.03, seed=42,
    )

    ord_rows = []
    for name, (m, _) in tree_ord.items():
        ord_rows.append({"model": name, **m})
    ord_rows.append({"model": "SSDR_Structured_GAM_CLM_Raw", **gam_ord["raw_metrics"]})
    ord_rows.append({"model": "SSDR_Structured_GAM_CLM_TempScaled", **gam_ord["cal_metrics"]})

    # Text-assisted SSDR on Track 2 (causal pre-observation advisory text + real weather/soil splines + PHO)
    mm_t2, mm_t2_info = train_multimodal_ssdr_member(
        dm["X_tr"], None, data["text_emb"][tr], data["y_ord"][tr],
        dm["X_va"], None, data["text_emb"][va], data["y_ord"][va],
        penalty_tensor=dm["penalty_tensor"], ortho_mode="pho_phogam",
        mm_pho_mode="parallel", epochs=25, batch_size=64, lr=2e-3, seed=42,
    )
    mm_t2.eval()
    with torch.no_grad():
        va_eta = mm_t2(torch.tensor(dm["X_va"]), text_emb=torch.tensor(data["text_emb"][va]))["eta"]
        te_eta = mm_t2(torch.tensor(dm["X_te"]), text_emb=torch.tensor(data["text_emb"][te]))["eta"]
    t2_scaler = TemperatureScaler(1.0)
    t2_temp = t2_scaler.fit(mm_t2.head, va_eta, torch.tensor(data["y_ord"][va], dtype=torch.long))
    t2_probs_cal = mm_t2.head.predict_probs(t2_scaler(te_eta)).detach().numpy()
    ord_rows.append({"model": "SSDR_WeatherSoil_AdvisoryText_PHO_TS", **evaluate_ordinal_probs(t2_probs_cal, data["y_ord"][te])})

    ord_df = pd.DataFrame(ord_rows)
    ord_df.to_csv(METRICS_DIR / "track2_perambalur_ordinal_metrics.csv", index=False)
    print("\nTrack 2 Ordinal Risk Proxy (2025 Temporal Test):")
    print(ord_df.to_string(index=False))

    # 2. Count Target (0..7 high-RH days next 7 days) — RF, XGBoost, LightGBM, CatBoost vs SSDR Beta-Binomial
    cnt_trees = run_tabular_count_baselines(
        X_tree[tr], data["y_count"][tr], X_tree[te], data["y_count"][te], m_trials=7, seed=42
    )
    gam_bb = train_structured_gam_ssdr(
        dm["X_tr"], data["y_count"][tr], dm["X_va"], data["y_count"][va], dm["X_te"], data["y_count"][te],
        penalty_tensor=dm["penalty_tensor"], dist_family="beta_binomial",
        total_trials_tr=data["total_trials"][tr],
        total_trials_va=data["total_trials"][va],
        total_trials_te=data["total_trials"][te],
        epochs=140, lr=0.04, seed=42,
    )
    cnt_rows = [{"model": k, **v} for k, v in cnt_trees.items()]
    cnt_rows.append({
        "model": "SSDR_Structured_GAM_BetaBinomial",
        "mae": gam_bb["metrics"]["mae"],
        "rmse": gam_bb["metrics"]["rmse"],
        "crps_bb_approx": gam_bb["metrics"]["crps"],
        "nll": gam_bb["metrics"]["nll"],
    })
    cnt_df = pd.DataFrame(cnt_rows)
    cnt_df.to_csv(METRICS_DIR / "track2_perambalur_count_metrics.csv", index=False)
    print("\nTrack 2 Count Risk Proxy 0..7 (2025 Temporal Test):")
    print(cnt_df.to_string(index=False))

    # Save 2025 test predictions
    te_df = data["df"].iloc[te][["date", "point_id", "block", "latitude", "longitude", "T2M", "RH2M", "PRECTOTCORR"]].copy()
    te_df["y_count_true"] = data["y_count"][te]
    te_df["y_count_pred_bb_mean"] = np.round(gam_bb["mean"], 3)
    te_df["y_count_pred_bb_std"] = np.round(np.sqrt(gam_bb["variance"]), 3)
    te_df["y_ord_true"] = data["y_ord"][te]
    te_df["y_ord_pred_ssdr_pho"] = t2_probs_cal.argmax(axis=1)
    te_df.to_csv(PRED_DIR / "track2_perambalur_2025_predictions.csv", index=False)

    summary = {
        "provenance": data["provenance"],
        "n_total": int(len(data["y_ord"])),
        "n_train_2021_2023": int(len(tr)),
        "n_val_2024": int(len(va)),
        "n_test_2025": int(len(te)),
        "structured_blocks": dm["block_meta"],
        "gam_ord_temperature": gam_ord["temperature"],
        "mm_t2_temperature": round(t2_temp, 4),
        "mm_t2_pho_residual": mm_t2_info["pho_residual"],
        "ordinal_metrics": ord_rows,
        "count_metrics": cnt_rows,
    }
    (METRICS_DIR / "track2_perambalur_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Figures for Track 2 real weather, soil, and model comparison
    _plot_track2_climatology(data["df"])
    _plot_track2_soilgrids()
    _plot_track2_model_comparison(ord_df, cnt_df)
    _plot_track2_smooth_effects(data, dm, gam_ord)
    return summary


def run_track1_multimodal_experiments() -> dict:
    """Track 1: Full 3-modality benchmark (Image + Weather/Soil/Spatial/DOY + Agronomic Text)."""
    print("\n================ TRACK 1: FULL 3-MODALITY BENCHMARK ================")
    data = build_track1_controlled_multimodal_dataset(PROJECT_ROOT, n_samples=1200, img_size=64, seed=42)
    tr, va, te = data["train_idx"], data["val_idx"], data["test_idx"]
    print(f"Provenance: {data['provenance']}")
    print(f"Split: train={len(tr)} | val={len(va)} | test={len(te)} | img={data['images'].shape} | txt={data['text_emb'].shape}")

    # Build structured matrix (real Perambalur marginal weather/soil + TPS spatial + Cyclic DOY)
    dm = build_structured_design_matrix(
        data["tab_raw"], data["coords"], data["doy"], tr, va, te,
        spline_col_indices=[0, 1, 2],  # temp_7d, rh_7d, rain_7d B-splines
        n_bspline_basis=8, n_doy_basis=8, n_tps_basis=8,
        target_df_smooth=3.0, target_df_doy=3.5, target_df_tps=2.5,
    )
    print("Structured matrix:", dm["X_tr"].shape, "| blocks:", [b["name"] for b in dm["block_meta"]])

    # 1. Tabular baselines: Logistic, RF, XGBoost, LightGBM, CatBoost
    doy_rad = 2.0 * np.pi * data["doy"] / 365.0
    X_tree = np.column_stack([data["tab_raw"], np.sin(doy_rad), np.cos(doy_rad), data["coords"]]).astype(np.float32)
    tree_res = run_tabular_ordinal_baselines(X_tree[tr], data["y_ord"][tr], X_tree[te], data["y_ord"][te], num_classes=5, seed=42)

    # 2. Single-modality baselines: Image-only CNN & Text-only Encoder
    img_metrics, _ = train_single_modality_baseline(
        data["images"][tr], data["y_ord"][tr], data["images"][va], data["y_ord"][va],
        data["images"][te], data["y_ord"][te], modality="image", epochs=14, batch_size=32, seed=42,
    )
    txt_metrics, _ = train_single_modality_baseline(
        data["text_emb"][tr], data["y_ord"][tr], data["text_emb"][va], data["y_ord"][va],
        data["text_emb"][te], data["y_ord"][te], modality="text", epochs=18, batch_size=32, seed=42,
    )

    # 3. Structured-Only GAM/SSDR
    gam_res = train_structured_gam_ssdr(
        dm["X_tr"], data["y_ord"][tr], dm["X_va"], data["y_ord"][va], dm["X_te"], data["y_ord"][te],
        penalty_tensor=dm["penalty_tensor"], dist_family="cumulative_link", epochs=120, lr=0.04, seed=42,
    )

    # 4. Orthogonalization ablations (all 3 modalities fused: structured + image + text)
    m_none, info_none = train_multimodal_ssdr_member(
        dm["X_tr"], data["images"][tr], data["text_emb"][tr], data["y_ord"][tr],
        dm["X_va"], data["images"][va], data["text_emb"][va], data["y_ord"][va],
        dm["penalty_tensor"], ortho_mode="none", epochs=14, batch_size=32, seed=42,
    )
    m_ono, info_ono = train_multimodal_ssdr_member(
        dm["X_tr"], data["images"][tr], data["text_emb"][tr], data["y_ord"][tr],
        dm["X_va"], data["images"][va], data["text_emb"][va], data["y_ord"][va],
        dm["penalty_tensor"], ortho_mode="ono_svd_float32", epochs=14, batch_size=32, seed=42,
    )
    m_pho, info_pho = train_multimodal_ssdr_member(
        dm["X_tr"], data["images"][tr], data["text_emb"][tr], data["y_ord"][tr],
        dm["X_va"], data["images"][va], data["text_emb"][va], data["y_ord"][va],
        dm["penalty_tensor"], ortho_mode="pho_phogam", mm_pho_mode="parallel", epochs=14, batch_size=32, seed=42,
    )

    # 5. Full 5-seed Deep Ensemble + Hierarchical MultiModalityPHO + TemperatureScaler
    seeds = [42, 101, 202, 303, 404]
    ens_members = []
    pho_residuals = []
    for s in seeds:
        m_s, info_s = train_multimodal_ssdr_member(
            dm["X_tr"], data["images"][tr], data["text_emb"][tr], data["y_ord"][tr],
            dm["X_va"], data["images"][va], data["text_emb"][va], data["y_ord"][va],
            dm["penalty_tensor"], ortho_mode="pho_phogam", mm_pho_mode="hierarchical",
            epochs=14, batch_size=32, seed=s,
        )
        ens_members.append(m_s)
        pho_residuals.append(info_s["pho_residual"])

    ensemble = SSDRDeepEnsemble(ens_members)
    xe_t = torch.tensor(dm["X_te"], dtype=torch.float32)
    ie_t = torch.tensor(data["images"][te], dtype=torch.float32)
    te_t = torch.tensor(data["text_emb"][te], dtype=torch.float32)
    xv_t = torch.tensor(dm["X_va"], dtype=torch.float32)
    iv_t = torch.tensor(data["images"][va], dtype=torch.float32)
    tv_t = torch.tensor(data["text_emb"][va], dtype=torch.float32)
    yv_t = torch.tensor(data["y_ord"][va], dtype=torch.long)

    # Single-member hierarchical PHO metrics
    with torch.no_grad():
        p_none = m_none.head.predict_probs(m_none(xe_t, image=ie_t, text_emb=te_t)["eta"]).numpy()
        p_ono = m_ono.head.predict_probs(m_ono(xe_t, image=ie_t, text_emb=te_t)["eta"]).numpy()
        p_pho = m_pho.head.predict_probs(m_pho(xe_t, image=ie_t, text_emb=te_t)["eta"]).numpy()
        p_hier1 = ens_members[0].head.predict_probs(ens_members[0](xe_t, image=ie_t, text_emb=te_t)["eta"]).numpy()

        # Test-time batch invariance check (b=1 vs b=32) on hierarchical MultiModalityPHO
        eta_b32 = ens_members[0](xe_t[:32], image=ie_t[:32], text_emb=te_t[:32])["eta"]
        eta_b1 = ens_members[0](xe_t[:1], image=ie_t[:1], text_emb=te_t[:1])["eta"]
        batch_inv_err = float((eta_b32[:1] - eta_b1).abs().max().item())

        # Ensemble before vs after post-hoc TemperatureScaler
        unc_raw = ensemble.predict_uncertainty(x_struct=xe_t, image=ie_t, text_emb=te_t)
        p_ens_raw = unc_raw["probs"].numpy()

        val_etas = torch.stack([m(xv_t, image=iv_t, text_emb=tv_t)["eta"] for m in ens_members], dim=0)
        te_etas = torch.stack([m(xe_t, image=ie_t, text_emb=te_t)["eta"] for m in ens_members], dim=0)

    t_scaler = TemperatureScaler(1.0)
    t_opt = t_scaler.fit(ens_members[0].head, val_etas.mean(dim=0), yv_t)
    with torch.no_grad():
        cal_probs_list = [m.head.predict_probs(t_scaler(te_etas[i])).numpy() for i, m in enumerate(ens_members)]
    p_ens_cal = np.mean(cal_probs_list, axis=0)

    # Exact Hierarchical MultiModalityPHO per-modality variance attribution
    with torch.no_grad():
        dec = ens_members[0].decompose_modalities(xe_t, image=ie_t, text_emb=te_t)
    mod_vars = {
        "Structured (Weather+Soil+DOY+TPS)": float(dec["eta_str"].var().item()),
        "Leaf Image CNN (Residual)": float(dec["eta_image"].var().item()),
        "Agronomic Text (Unique Residual)": float(dec["eta_text"].var().item()),
    }
    var_tot = sum(mod_vars.values()) + 1e-12
    mod_shares_pct = {k: round(100.0 * v / var_tot, 2) for k, v in mod_vars.items()}

    # Collect comparison table
    rows = []
    for name, (m, _) in tree_res.items():
        rows.append({"model": f"{name} (Tab only)", **m})
    rows.append({"model": "ImageOnly_CNN", **img_metrics})
    rows.append({"model": "TextOnly_NLP", **txt_metrics})
    rows.append({"model": "SSDR_Structured_GAM_Only", **gam_res["cal_metrics"]})
    rows.append({"model": "SSDR_MM_NoOZ", **evaluate_ordinal_probs(p_none, data["y_ord"][te])})
    rows.append({"model": "SSDR_MM_ONO_SVD", **evaluate_ordinal_probs(p_ono, data["y_ord"][te])})
    rows.append({"model": "SSDR_MM_PHO_Parallel", **evaluate_ordinal_probs(p_pho, data["y_ord"][te])})
    rows.append({"model": "SSDR_MM_MultiPHO_Hier_1Seed", **evaluate_ordinal_probs(p_hier1, data["y_ord"][te])})
    rows.append({"model": "SSDR_MM_MultiPHO_5Seed_Raw", **evaluate_ordinal_probs(p_ens_raw, data["y_ord"][te])})
    rows.append({"model": "SSDR_MM_MultiPHO_5Seed_TempScaled", **evaluate_ordinal_probs(p_ens_cal, data["y_ord"][te])})

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(METRICS_DIR / "track1_multimodal_benchmark_metrics.csv", index=False)
    print("\nTrack 1 Full 3-Modality Benchmark (Test Set N=240):")
    print(comp_df.to_string(index=False))

    # 6. Pairwise Modality Ablation (Tab+Img, Tab+Txt, Img+Txt, Tab+Img+Txt)
    m_tab_img, _ = train_multimodal_ssdr_member(
        dm["X_tr"], data["images"][tr], None, data["y_ord"][tr],
        dm["X_va"], data["images"][va], None, data["y_ord"][va],
        dm["penalty_tensor"], ortho_mode="pho_phogam", mm_pho_mode="parallel", epochs=14, batch_size=32, seed=42,
    )
    m_tab_txt, _ = train_multimodal_ssdr_member(
        dm["X_tr"], None, data["text_emb"][tr], data["y_ord"][tr],
        dm["X_va"], None, data["text_emb"][va], data["y_ord"][va],
        dm["penalty_tensor"], ortho_mode="pho_phogam", mm_pho_mode="parallel", epochs=14, batch_size=32, seed=42,
    )
    zero_x_tr = np.zeros((len(tr), 1), dtype=np.float32)
    zero_x_va = np.zeros((len(va), 1), dtype=np.float32)
    zero_x_te = np.zeros((len(te), 1), dtype=np.float32)
    m_img_txt, _ = train_multimodal_ssdr_member(
        zero_x_tr, data["images"][tr], data["text_emb"][tr], data["y_ord"][tr],
        zero_x_va, data["images"][va], data["text_emb"][va], data["y_ord"][va],
        torch.zeros((1, 1)), ortho_mode="none", epochs=14, batch_size=32, seed=42,
    )
    with torch.no_grad():
        p_ti = m_tab_img.head.predict_probs(m_tab_img(xe_t, image=ie_t)["eta"]).numpy()
        p_tt = m_tab_txt.head.predict_probs(m_tab_txt(xe_t, text_emb=te_t)["eta"]).numpy()
        p_it = m_img_txt.head.predict_probs(m_img_txt(torch.tensor(zero_x_te), image=ie_t, text_emb=te_t)["eta"]).numpy()

    abl_rows = [
        {"modality_set": "Structured_Only (Weather+Soil+DOY+TPS)", **gam_res["cal_metrics"]},
        {"modality_set": "Image_Only (CNN)", **img_metrics},
        {"modality_set": "Text_Only (Advisory NLP)", **txt_metrics},
        {"modality_set": "Structured + Image (PHO)", **evaluate_ordinal_probs(p_ti, data["y_ord"][te])},
        {"modality_set": "Structured + Text (PHO)", **evaluate_ordinal_probs(p_tt, data["y_ord"][te])},
        {"modality_set": "Image + Text (No Structured)", **evaluate_ordinal_probs(p_it, data["y_ord"][te])},
        {"modality_set": "All 3: Struct + Image + Text (MultiPHO+5Seed+TS)", **evaluate_ordinal_probs(p_ens_cal, data["y_ord"][te])},
    ]
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(METRICS_DIR / "track1_modality_ablation.csv", index=False)
    print("\nTrack 1 Modality Ablation:")
    print(abl_df.to_string(index=False))

    # Save predictions + uncertainty
    pred_df = pd.DataFrame({
        "y_true": data["y_ord"][te],
        "y_pred_ens_cal": p_ens_cal.argmax(axis=1),
        "ens_mean_grade": np.round(unc_raw["mean"].numpy(), 4),
        "aleatoric_var": np.round(unc_raw["aleatoric_var"].numpy(), 4),
        "epistemic_var": np.round(unc_raw["epistemic_var"].numpy(), 4),
        "total_var": np.round(unc_raw["total_var"].numpy(), 4),
        "epistemic_mi": np.round(unc_raw["epistemic_mi"].numpy(), 4),
        "eta_str_true": np.round(data["eta_str_true"][te], 4),
        "eta_str_pred": np.round(dec["eta_str"].squeeze().numpy(), 4),
        "eta_image_pred": np.round(dec["eta_image"].squeeze().numpy(), 4),
        "eta_text_pred": np.round(dec["eta_text"].squeeze().numpy(), 4),
    })
    pred_df.to_csv(PRED_DIR / "track1_multimodal_test_predictions.csv", index=False)

    # Check partial-effect correlation between recovered eta_str and true eta_str
    corr_none = float(np.corrcoef(m_none(xe_t, image=ie_t, text_emb=te_t)["eta_str"].detach().squeeze().numpy(), data["eta_str_true"][te])[0, 1])
    corr_pho = float(np.corrcoef(dec["eta_str"].squeeze().numpy(), data["eta_str_true"][te])[0, 1])

    summary = {
        "provenance": data["provenance"],
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "ensemble_seeds": seeds,
        "optimal_temperature": round(t_opt, 4),
        "max_pho_residual_5seed": float(max(pho_residuals)),
        "batch_invariance_err_b1_vs_b32": batch_inv_err,
        "mean_aleatoric_var": round(float(unc_raw["aleatoric_var"].mean().item()), 4),
        "mean_epistemic_var": round(float(unc_raw["epistemic_var"].mean().item()), 4),
        "mean_predictive_entropy": round(float(unc_raw["predictive_entropy"].mean().item()), 4),
        "mean_epistemic_mi": round(float(unc_raw["epistemic_mi"].mean().item()), 4),
        "eta_str_recovery_corr_no_oz": round(corr_none, 4),
        "eta_str_recovery_corr_multi_pho": round(corr_pho, 4),
        "modality_variance_share_pct": mod_shares_pct,
        "benchmark_metrics": rows,
        "ablation_metrics": abl_rows,
    }
    (METRICS_DIR / "track1_multimodal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPHO Residual (5-seed max): {max(pho_residuals):.2e} | Batch Invariance (b=1 vs b=32): {batch_inv_err:.2e}")
    print(f"TempScaler T*={t_opt:.4f} | eta_str corr: NoOZ={corr_none:.4f} vs MultiPHO={corr_pho:.4f}")
    print(f"Modality Variance Share (%): {mod_shares_pct}")

    # Generate figures
    _plot_track1_benchmark(comp_df)
    _plot_track1_ablation_attribution(abl_df, mod_shares_pct)
    _plot_calibration_uncertainty(data["y_ord"][te], p_ens_raw, p_ens_cal, unc_raw)
    return summary


# --- Publication Figures (300 DPI) ---

def _plot_track2_climatology(df: pd.DataFrame) -> None:
    ctr = df[df["point_id"] == "PBL_CTR"].copy() if "PBL_CTR" in df["point_id"].values else df.copy()
    monthly = ctr.groupby("month").agg(
        t_mean=("T2M", "mean"),
        t_max=("T2M_MAX", "mean"),
        t_min=("T2M_MIN", "mean"),
        rh_mean=("RH2M", "mean"),
        rain_m=("PRECTOTCORR", lambda s: s.sum() / max(ctr["year"].nunique(), 1)),
    ).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=200)
    axes[0].fill_between(monthly["month"], monthly["t_min"], monthly["t_max"], alpha=0.22, color="#d95f02", label="Min–Max")
    axes[0].plot(monthly["month"], monthly["t_mean"], marker="o", color="#d95f02", lw=2, label="Mean T2M")
    axes[0].set_title("A. Monthly Temperature (°C)"); axes[0].set_xticks(range(1, 13)); axes[0].set_xlabel("Month"); axes[0].set_ylabel("°C"); axes[0].grid(alpha=0.25); axes[0].legend()

    axes[1].bar(monthly["month"], monthly["rain_m"], color="#2b8cbe")
    axes[1].set_title("B. Mean Monthly Rainfall (mm)"); axes[1].set_xticks(range(1, 13)); axes[1].set_xlabel("Month"); axes[1].set_ylabel("mm / month"); axes[1].grid(axis="y", alpha=0.25)

    axes[2].plot(monthly["month"], monthly["rh_mean"], marker="s", color="#1b7837", lw=2, label="Mean RH2M")
    axes[2].axhline(75, linestyle="--", color="#e31a1c", label="Fungal Risk RH≥75%")
    axes[2].set_title("C. Monthly Relative Humidity (%)"); axes[2].set_xticks(range(1, 13)); axes[2].set_xlabel("Month"); axes[2].set_ylabel("RH (%)"); axes[2].grid(alpha=0.25); axes[2].legend()

    fig.suptitle("Perambalur District Real Agro-Climatology (NASA POWER, 2021–2025, Track 2)", y=1.02, fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_track2_perambalur_climatology.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OVERLEAF_FIG_DIR / out.name)
    plt.close(fig)


def _plot_track2_soilgrids() -> None:
    sp = PROJECT_ROOT / "Data" / "Soil" / "perambalur_soilgrids_summary.csv"
    if not sp.exists():
        return
    sdf = pd.read_csv(sp)
    focus = sdf[sdf["type"].isin(["district_center", "block_focus"])].copy()
    if focus.empty:
        focus = sdf.head(4).copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), dpi=200)
    x = np.arange(len(focus))
    labels = [f"{r['point_id']}\n({r['block']})" for _, r in focus.iterrows()]
    if {"soil_clay_0_30cm", "soil_silt_0_30cm", "soil_sand_0_30cm"}.issubset(focus.columns):
        clay = focus["soil_clay_0_30cm"].to_numpy()
        silt = focus["soil_silt_0_30cm"].to_numpy()
        sand = focus["soil_sand_0_30cm"].to_numpy()
        axes[0].bar(x, clay, label="Clay (%)", color="#8c510a")
        axes[0].bar(x, silt, bottom=clay, label="Silt (%)", color="#dfc27d")
        axes[0].bar(x, sand, bottom=clay + silt, label="Sand (%)", color="#f6e8c3", edgecolor="#999999")
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=15)
        axes[0].set_ylabel("Soil Texture (%)"); axes[0].set_title("A. 0–30 cm Soil Texture Composition"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.2)

    w = 0.25
    for idx_p, (col, lbl, clr) in enumerate([("soil_phh2o_0_30cm", "pH (H2O)", "#386cb0"), ("soil_soc_0_30cm", "SOC (g/kg)", "#1b7837"), ("soil_cec_0_30cm", "CEC (cmol/kg)", "#7570b3")]):
        if col in focus.columns:
            axes[1].bar(x + (idx_p - 1) * w, focus[col].to_numpy(), width=w, label=lbl, color=clr)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylabel("Measured Value"); axes[1].set_title("B. Chemical Soil Properties (0–30 cm)"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.2)

    fig.suptitle("Perambalur Real Soil Properties (ISRIC SoilGrids 250 m WCS, Track 2)", y=1.02, fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_track2_soilgrids_profiles.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OVERLEAF_FIG_DIR / out.name)
    plt.close(fig)


def _plot_track2_model_comparison(ord_df: pd.DataFrame, cnt_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=200)
    y_pos = np.arange(len(ord_df))
    colors = ["#2c7fb8" if "SSDR" in m else "#969696" for m in ord_df["model"]]
    axes[0].barh(y_pos, ord_df["rps"], color=colors)
    axes[0].set_yticks(y_pos); axes[0].set_yticklabels(ord_df["model"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Ranked Probability Score (Lower = Better)")
    axes[0].set_title("A. Ordinal Risk Proxy (2025 Test, RPS)")
    axes[0].grid(axis="x", alpha=0.25)

    yc = np.arange(len(cnt_df))
    c_colors = ["#1b7837" if "SSDR" in m else "#969696" for m in cnt_df["model"]]
    axes[1].barh(yc, cnt_df["crps_bb_approx"], color=c_colors)
    axes[1].set_yticks(yc); axes[1].set_yticklabels(cnt_df["model"], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("CRPS (Lower = Better)")
    axes[1].set_title("B. High-RH Count Risk 0–7 (2025 Test, CRPS)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Track 2 Real Perambalur Temporal Forecast (Train 2021–23 | Val 2024 | Test 2025)", y=1.02, fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_track2_model_comparison.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OVERLEAF_FIG_DIR / out.name)
    plt.close(fig)


def _plot_track2_smooth_effects(data: dict, dm: dict, gam_ord: dict) -> None:
    doy_grid = np.linspace(1.0, 365.0, 365)
    B_doy = dm["cyclic_basis"].transform(doy_grid)
    # Locate cyclic DOY column slice
    offset = 0
    doy_slice = None
    for b in dm["block_meta"]:
        if b["name"] == "cyclic_doy_365":
            doy_slice = slice(offset, offset + b["cols"])
            break
        offset += b["cols"]
    if doy_slice is None:
        return
    w = gam_ord["model"].linear.weight.detach().numpy()[0, doy_slice]
    eff_doy = B_doy @ w

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    ax.plot(doy_grid, eff_doy, color="#1b7837", lw=2.3)
    ax.axhline(0.0, linestyle="--", color="#666666", lw=1)
    ax.axvspan(244, 365, color="#2b8cbe", alpha=0.10, label="NE Monsoon / Purattasi Window")
    ax.set_xlabel("Day of Year (Cyclic Period = 365)")
    ax.set_ylabel("Smooth Partial Effect on Risk Log-Odds")
    ax.set_title("Learned Periodic Seasonal Effect (Cyclic B-Spline, Perambalur 2021–2023)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "fig_ssdr_smooth_effects.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_track1_benchmark(comp_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=200)
    y = np.arange(len(comp_df))
    colors = ["#1b7837" if "MultiPHO_5Seed_TempScaled" in m else ("#2c7fb8" if "SSDR_MM" in m else "#969696") for m in comp_df["model"]]

    axes[0].barh(y, comp_df["rps"], color=colors)
    axes[0].set_yticks(y); axes[0].set_yticklabels(comp_df["model"], fontsize=8)
    axes[0].invert_yaxis(); axes[0].set_xlabel("RPS (Lower = Better)"); axes[0].set_title("A. Proper Scoring Rule (RPS)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, comp_df["qwk"], color=colors)
    axes[1].set_yticks(y); axes[1].set_yticklabels(comp_df["model"], fontsize=8)
    axes[1].invert_yaxis(); axes[1].set_xlabel("QWK (Higher = Better)"); axes[1].set_title("B. Ordinal Agreement (QWK)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Track 1 Full 3-Modality Benchmark: Baselines vs. Multimodal SSDR + MultiModalityPHO", y=1.01, fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_track1_multimodal_benchmark.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OVERLEAF_FIG_DIR / out.name)
    plt.close(fig)


def _plot_track1_ablation_attribution(abl_df: pd.DataFrame, mod_shares_pct: dict[str, float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), dpi=200)
    y = np.arange(len(abl_df))
    colors = ["#1b7837" if "All 3" in m else "#41b6c4" for m in abl_df["modality_set"]]
    axes[0].barh(y, abl_df["qwk"], color=colors)
    axes[0].set_yticks(y); axes[0].set_yticklabels(abl_df["modality_set"], fontsize=8)
    axes[0].invert_yaxis(); axes[0].set_xlabel("Validation/Test QWK (Higher = Better)")
    axes[0].set_title("A. Modality Subset Ablation")
    axes[0].grid(axis="x", alpha=0.25)

    lbls = list(mod_shares_pct.keys())
    vals = list(mod_shares_pct.values())
    axes[1].pie(vals, labels=lbls, autopct="%1.1f%%", startangle=140, colors=["#2c7fb8", "#1b7837", "#d95f02"], textprops={"fontsize": 8})
    axes[1].set_title("B. Hierarchical MultiModalityPHO\nUnique Variance Attribution (%)")

    fig.suptitle("Track 1 Multimodal Fusion Ablation & Exact Per-Modality Attribution", y=1.02, fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_track1_modality_ablation_and_attribution.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OVERLEAF_FIG_DIR / out.name)
    plt.close(fig)


def _plot_calibration_uncertainty(y_true: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray, unc: dict) -> None:
    ece_r, bins_r = compute_ece(p_raw, y_true, n_bins=8)
    ece_c, bins_c = compute_ece(p_cal, y_true, n_bins=8)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    if bins_r:
        axes[0].plot([b["confidence"] for b in bins_r], [b["accuracy"] for b in bins_r], marker="o", color="#d95f02", label=f"Before TS (ECE={ece_r:.3f})")
    if bins_c:
        axes[0].plot([b["confidence"] for b in bins_c], [b["accuracy"] for b in bins_c], marker="s", color="#1b7837", label=f"After TS (ECE={ece_c:.3f})")
    axes[0].set_xlabel("Mean Predicted Confidence"); axes[0].set_ylabel("Empirical Top-1 Accuracy")
    axes[0].set_title("A. Reliability Diagram (Before vs. After TemperatureScaler)")
    axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    k = min(12, len(y_true))
    idx = np.arange(k)
    av = unc["aleatoric_var"][:k].numpy()
    ev = unc["epistemic_var"][:k].numpy()
    axes[1].bar(idx, av, color="#386cb0", label="Aleatoric Var")
    axes[1].bar(idx, ev, bottom=av, color="#f0027f", label="Epistemic Var")
    axes[1].set_xticks(idx); axes[1].set_xticklabels([f"S{i+1}" for i in idx], fontsize=8)
    axes[1].set_ylabel("Ordinal Variance")
    axes[1].set_title("B. 5-Seed Deep Ensemble Uncertainty Decomposition")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8)

    fig.suptitle("Calibration & Aleatoric/Epistemic Uncertainty (Track 1 3-Modality Test Set)", y=1.02, fontsize=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_track1_calibration_and_uncertainty.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OVERLEAF_FIG_DIR / out.name)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    t2 = run_track2_real_perambalur_experiments()
    t1 = run_track1_multimodal_experiments()
    meta = {
        "completed_in_sec": round(time.time() - t0, 1),
        "track2_provenance": t2["provenance"],
        "track1_provenance": t1["provenance"],
    }
    (METRICS_DIR / "pipeline_run_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nALL EXPERIMENTS & FIGURES COMPLETE in {meta['completed_in_sec']}s.")


if __name__ == "__main__":
    main()
