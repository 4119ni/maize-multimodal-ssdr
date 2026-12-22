"""Application 2: REAL India (Perambalur, TN) Multi-API Agro-Climatic Disease-Risk Forecasting (2021-2025).

100% REAL OBSERVED DATA — zero synthetic features, zero fake labels:
- NASA POWER AG daily weather (2021-2025, 4 Perambalur points)
- Open-Meteo ERA5-Land historical daily reanalysis (soil moisture 0-7 & 7-28 cm, dew point, ET0, cloud, rain hours, VPD max)
- NASA POWER satellite surface/root-zone soil wetness, cloud amount, PAR
- ISRIC SoilGrids 250m WCS depth-weighted 0-30 cm (clay, silt, sand, soc, phh2o, bdod, cec)
- Sentinel-2 L2A Planetary Computer STAC scene catalog & NDVI/EVI samples (visualized & summarized separately — never naively imputed across cloudy monsoon months!)

Targets (strictly physical observed future atmospheric outcomes [t, t+6] predicted from causal lags <= t-1):
- Count target (m=7): nocturnal leaf-wetness / fungal-conducive days (T - Tdew <= 4 C OR RH >= 80% OR rain >= 3 h)
- Ordinal risk tier (0..4): 0d -> 0, 1-2d -> 1, 3-4d -> 2, 5-6d -> 3, 7d -> 4.
Explicitly labeled as agro-epidemiological environmental risk proxy (NOT observed Perambalur disease severity).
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
    train_structured_gam_ssdr,
)
from ssdr import BetaBinomialHead, CumulativeLinkHead, StructuredAdditivePredictor, TemperatureScaler, compute_crps_beta_binomial
from ssdr.data_pipeline import build_structured_design_matrix

DATA = PROJECT_ROOT / "Data"
METRICS_DIR = PROJECT_ROOT / "Experiments" / "metrics"
PRED_DIR = PROJECT_ROOT / "Experiments" / "predictions"
FIG_DIR = PROJECT_ROOT / "Experiments" / "figures"
OVERLEAF_FIG_DIR = PROJECT_ROOT / "Overleaf" / "figures"

for d in [METRICS_DIR, PRED_DIR, FIG_DIR, OVERLEAF_FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_merged_real_perambalur() -> tuple[pd.DataFrame, list[str]]:
    w_nasa = pd.read_csv(DATA / "Weather" / "perambalur_weather_causal_lags.csv", parse_dates=["date"])
    w_era5 = pd.read_csv(DATA / "Weather" / "perambalur_era5_openmeteo_daily.csv", parse_dates=["date"])
    sat_p = pd.read_csv(DATA / "satellite" / "perambalur_nasa_power_soilwet_cloud.csv", parse_dates=["date"])
    soil = pd.read_csv(DATA / "Soil" / "perambalur_soilgrids_summary.csv")

    # Causal shifted satellite soil wetness & cloud features
    sat_p = sat_p.sort_values(["point_id", "date"]).reset_index(drop=True)
    for col in ["GWETTOP", "GWETROOT", "CLOUD_AMT", "ALLSKY_SFC_PAR_TOT"]:
        sat_p[f"{col}_7d_lag"] = sat_p.groupby("point_id")[col].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())

    era5_keep = [
        "date", "point_id",
        "era5_tmean_7d_lag", "era5_rh_7d_lag", "era5_dpd_7d_lag",
        "era5_rain_sum_7d_lag", "era5_rain_hrs_7d_lag", "era5_et0_sum_7d_lag",
        "era5_cloud_7d_lag", "era5_sm0_7_7d_lag", "era5_sm7_28_7d_lag",
        "era5_vpdmax_7d_lag", "era5_wet_days_7d_lag",
        "era5_sm0_7_30d_lag", "era5_rain_sum_30d_lag",
        "target_leaf_wet_days_next7d",
    ]
    nasa_keep = [
        "date", "point_id", "block", "latitude", "longitude", "year", "month", "doy",
        "T2M_mean_7d_lag", "RH2M_mean_7d_lag", "PRECTOT_sum_7d_lag", "VPD_mean_7d_lag",
        "GDD_sum_7d_lag", "WS2M_mean_7d_lag", "SDM_risk_days_7d_lag",
        "T2M", "RH2M", "PRECTOTCORR",
    ]
    sat_keep = ["date", "point_id", "GWETTOP_7d_lag", "GWETROOT_7d_lag", "CLOUD_AMT_7d_lag", "ALLSKY_SFC_PAR_TOT_7d_lag"]
    soil_keep = [
        "point_id", "soil_clay_0_30cm", "soil_silt_0_30cm", "soil_sand_0_30cm",
        "soil_soc_0_30cm", "soil_phh2o_0_30cm", "soil_bdod_0_30cm", "soil_cec_0_30cm",
    ]

    df = w_nasa[nasa_keep].merge(w_era5[era5_keep], on=["date", "point_id"], how="inner")
    df = df.merge(sat_p[sat_keep], on=["date", "point_id"], how="inner")
    df = df.merge(soil[soil_keep], on="point_id", how="left")

    feature_cols = [c for c in df.columns if c.endswith("_lag") or c.startswith("soil_")]
    df = df.dropna(subset=feature_cols + ["target_leaf_wet_days_next7d"]).sort_values(["date", "point_id"]).reset_index(drop=True)
    return df, feature_cols


def main() -> None:
    t0 = time.time()
    df, feat_cols = load_merged_real_perambalur()
    y_cnt = df["target_leaf_wet_days_next7d"].round().astype(np.int64).clip(0, 7).to_numpy()
    tier_map = np.array([0, 1, 1, 2, 2, 3, 3, 4], dtype=np.int64)
    y_ord = tier_map[y_cnt]
    m_trials = np.full(len(df), 7, dtype=np.int64)

    tr = np.where((df["year"] <= 2023).to_numpy())[0]
    va = np.where((df["year"] == 2024).to_numpy())[0]
    te = np.where((df["year"] == 2025).to_numpy())[0]
    print(f"REAL MULTI-API PERAMBALUR DATASET: N={len(df)} | features={len(feat_cols)} | tr={len(tr)} va={len(va)} te={len(te)}")
    print("2025 test leaf-wetness ordinal counts:", {k: int((y_ord[te] == k).sum()) for k in range(5)})

    tab_raw = df[feat_cols].to_numpy(dtype=np.float32)
    coords = df[["latitude", "longitude"]].to_numpy(dtype=np.float32)
    doy = df["doy"].to_numpy(dtype=np.float32)

    # Tree features (include sin/cos DOY + coordinates)
    rad = 2.0 * np.pi * doy / 365.0
    X_tree = np.column_stack([tab_raw, np.sin(rad), np.cos(rad), coords]).astype(np.float32)

    # Structured SSDR design matrix with penalized cubic B-splines on key physical drivers
    spline_names = ["era5_sm0_7_7d_lag", "era5_dpd_7d_lag", "era5_rain_sum_7d_lag", "era5_cloud_7d_lag", "GWETROOT_7d_lag"]
    spline_idx = [feat_cols.index(nm) for nm in spline_names if nm in feat_cols]
    dm = build_structured_design_matrix(
        tab_raw, coords, doy, tr, va, te,
        spline_col_indices=spline_idx,
        n_bspline_basis=8, n_doy_basis=8, n_tps_basis=4,
    )
    print("SSDR structured matrix:", dm["X_tr"].shape, "| blocks:", [(b["name"], b["cols"], b["df"]) for b in dm["block_meta"]])

    # 1. Ordinal Risk Tier (0..4) — Logistic, RF, XGBoost, LightGBM, CatBoost vs 5-Seed SSDR CLM + TempScaler
    tree_ord = run_tabular_ordinal_baselines(X_tree[tr], y_ord[tr], X_tree[te], y_ord[te], num_classes=5, seed=42)
    ord_rows = [{"model": k, **m} for k, (m, _) in tree_ord.items()]

    gam_ord_res = [
        train_structured_gam_ssdr(dm["X_tr"], y_ord[tr], dm["X_va"], y_ord[va], dm["X_te"], y_ord[te], dm["penalty_tensor"], "cumulative_link", epochs=140, lr=0.03, seed=s)
        for s in [42, 101, 202, 303, 404]
    ]
    p_ens = np.mean([r["probs"] for r in gam_ord_res], axis=0)
    ord_rows.append({"model": "SSDR_MultiAPI_GAM_CLM_1Seed_Raw", **gam_ord_res[0]["raw_metrics"]})
    ord_rows.append({"model": "SSDR_MultiAPI_GAM_CLM_5Seed_TS", **evaluate_ordinal_probs(p_ens, y_ord[te])})
    ord_df = pd.DataFrame(ord_rows)
    ord_df.to_csv(METRICS_DIR / "app2_real_perambalur_ordinal_metrics.csv", index=False)
    print("\n=== APPLICATION 2A: REAL PERAMBALUR LEAF-WETNESS ORDINAL RISK (2025 TEST) ===")
    print(ord_df.to_string(index=False))

    # 2. Overdispersed Count Target (0..7 leaf-wet days) — Trees vs 5-Seed SSDR Beta-Binomial
    cnt_trees = run_tabular_count_baselines(X_tree[tr], y_cnt[tr], X_tree[te], y_cnt[te], m_trials=7, seed=42)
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
    aleat_cnt = np.mean([r["variance"] for r in bb_res], axis=0)
    epist_cnt = np.var([r["mean"] for r in bb_res], axis=0)
    crps_ens = compute_crps_beta_binomial(mu_ens, phi_ens, m_trials[te], y_cnt[te])
    bb_metrics = {
        "mae": round(float(np.mean(np.abs(mean_ens - y_cnt[te]))), 4),
        "rmse": round(float(np.sqrt(np.mean((mean_ens - y_cnt[te]) ** 2))), 4),
        "crps_bb": round(crps_ens, 4),
        "nll": round(float(np.mean([r["metrics"]["nll"] for r in bb_res])), 4),
    }

    cnt_rows = [{"model": k, "mae": v["mae"], "rmse": v["rmse"], "crps_bb": v["crps_bb_approx"], "nll": None} for k, v in cnt_trees.items()]
    cnt_rows.append({"model": "SSDR_MultiAPI_BetaBinomial_1Seed", "mae": bb_res[0]["metrics"]["mae"], "rmse": bb_res[0]["metrics"]["rmse"], "crps_bb": bb_res[0]["metrics"]["crps"], "nll": bb_res[0]["metrics"]["nll"]})
    cnt_rows.append({"model": "SSDR_MultiAPI_BetaBinomial_5Seed", **bb_metrics})
    cnt_df = pd.DataFrame(cnt_rows)
    cnt_df.to_csv(METRICS_DIR / "app2_real_perambalur_count_metrics.csv", index=False)
    print("\n=== APPLICATION 2B: REAL PERAMBALUR LEAF-WETNESS COUNT 0..7 (2025 TEST) ===")
    print(cnt_df.to_string(index=False))

    # Save 2025 predictions + uncertainty
    pred = df.iloc[te][["date", "point_id", "block", "T2M", "RH2M", "PRECTOTCORR", "era5_sm0_7_7d_lag", "era5_dpd_7d_lag"]].copy()
    pred["y_wet_days_true"] = y_cnt[te]
    pred["pred_wet_days_bb_mean"] = np.round(mean_ens, 3)
    pred["aleatoric_var"] = np.round(aleat_cnt, 4)
    pred["epistemic_var"] = np.round(epist_cnt, 4)
    pred["y_tier_true"] = y_ord[te]
    pred["pred_tier_ssdr"] = p_ens.argmax(axis=1)
    pred.to_csv(PRED_DIR / "app2_real_perambalur_2025_predictions.csv", index=False)

    # Summarize Sentinel-2 real scenes / NDVI if fetched
    s2_meta = {}
    s2_cat = DATA / "satellite" / "perambalur_sentinel2_stac_scenes.csv"
    s2_ndvi = DATA / "satellite" / "perambalur_sentinel2_ndvi_evi_samples.csv"
    if s2_cat.exists():
        cdf = pd.read_csv(s2_cat)
        s2_meta["n_scenes_2021_2025"] = int(len(cdf))
        s2_meta["pct_cloudy_gt40"] = round(100.0 * float((cdf["cloud_cover_pct"] > 40).mean()), 1)
    if s2_ndvi.exists():
        ndf = pd.read_csv(s2_ndvi)
        s2_meta["n_ndvi_evi_patches"] = int(len(ndf))
        s2_meta["ndvi_mean"] = round(float(ndf["ndvi_50m_mean"].mean()), 3)
        s2_meta["evi_mean"] = round(float(ndf["evi_50m_mean"].mean()), 3)

    summary = {
        "provenance": "REAL_INDIA_PERAMBALUR_4API (NASA POWER + Open-Meteo ERA5-Land + SoilGrids 250m WCS + NASA POWER SoilWet/Cloud/PAR; ZERO synthetic data)",
        "n_total": int(len(df)),
        "n_features": int(len(feat_cols)),
        "n_train_2021_2023": int(len(tr)),
        "n_val_2024": int(len(va)),
        "n_test_2025": int(len(te)),
        "sentinel2_summary": s2_meta,
        "ordinal_metrics": ord_rows,
        "count_metrics": cnt_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (METRICS_DIR / "app2_real_perambalur_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4-panel Real India Application Figure
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=200)

    # A: 2025 Real Leaf-Wetness Forecast Time Series (PBL_BLK_02 Veppanthattai)
    sub_b = pred[pred["block"] == "Veppanthattai"].sort_values("date")
    if sub_b.empty:
        sub_b = pred.sort_values("date")
    std_tot = np.sqrt(sub_b["aleatoric_var"] + sub_b["epistemic_var"])
    axes[0, 0].plot(sub_b["date"], sub_b["y_wet_days_true"], color="#333333", alpha=0.55, lw=1.0, label="Observed 7d Leaf-Wet Days")
    axes[0, 0].plot(sub_b["date"], sub_b["pred_wet_days_bb_mean"], color="#1b7837", lw=1.6, label="SSDR Beta-Binomial Mean")
    axes[0, 0].fill_between(sub_b["date"], np.clip(sub_b["pred_wet_days_bb_mean"] - 1.64 * std_tot, 0, 7), np.clip(sub_b["pred_wet_days_bb_mean"] + 1.64 * std_tot, 0, 7), color="#1b7837", alpha=0.18, label="90% Predictive Band")
    axes[0, 0].set_title("A. 2025 Real Perambalur (Veppanthattai) Forecast + 90% Band")
    axes[0, 0].set_ylabel("Fungal-Conducive Days (0–7)")
    axes[0, 0].tick_params(axis="x", rotation=20)
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.25)

    # B: Count CRPS Comparison
    yc = np.arange(len(cnt_df))
    c_clrs = ["#1b7837" if "5Seed" in m else ("#2c7fb8" if "SSDR" in m else "#969696") for m in cnt_df["model"]]
    axes[0, 1].barh(yc, cnt_df["crps_bb"], color=c_clrs)
    axes[0, 1].set_yticks(yc); axes[0, 1].set_yticklabels(cnt_df["model"], fontsize=8)
    axes[0, 1].invert_yaxis(); axes[0, 1].set_xlabel("CRPS (Lower = Better)")
    axes[0, 1].set_title("B. Real 2025 Count Forecast (CRPS)")
    axes[0, 1].grid(axis="x", alpha=0.25)

    # C: Real ERA5-Land Soil Moisture & Dew-Point Depression Seasonality
    m_df = df.groupby("month").agg(sm=("era5_sm0_7_7d_lag", "mean"), dpd=("era5_dpd_7d_lag", "mean"), wet=("target_leaf_wet_days_next7d", "mean")).reset_index()
    ax_c = axes[1, 0]
    ax_c.bar(m_df["month"], m_df["wet"], color="#a6bddb", alpha=0.7, label="Mean Wet Days / 7d")
    ax_c2 = ax_c.twinx()
    ax_c2.plot(m_df["month"], m_df["sm"], marker="o", color="#8c510a", lw=2, label="Soil Moist 0–7cm (m³/m³)")
    ax_c.set_xticks(range(1, 13)); ax_c.set_xlabel("Month")
    ax_c.set_ylabel("Fungal-Conducive Days (0–7)"); ax_c2.set_ylabel("Soil Moisture (m³/m³)")
    ax_c.set_title("C. Real ERA5-Land Soil Moisture vs Leaf-Wetness Risk")
    ax_c.grid(axis="y", alpha=0.2)

    # D: Real Sentinel-2 NDVI/EVI or Cloud Cover Seasonality
    if s2_cat.exists():
        cdf = pd.read_csv(s2_cat)
        cdf["month"] = pd.to_datetime(cdf["date"]).dt.month
        cm = cdf.groupby("month")["cloud_cover_pct"].mean().reset_index()
        axes[1, 1].bar(cm["month"], cm["cloud_cover_pct"], color="#636363", alpha=0.8, label="Mean Scene Cloud %")
        axes[1, 1].axhline(40, color="#e31a1c", ls="--", label="40% Optical Mask Limit")
        if s2_ndvi.exists():
            ndf = pd.read_csv(s2_ndvi)
            ndf["month"] = pd.to_datetime(ndf["date"]).dt.month
            ax_d2 = axes[1, 1].twinx()
            nm = ndf.groupby("month")["ndvi_50m_mean"].mean().reset_index()
            ax_d2.plot(nm["month"], nm["ndvi_50m_mean"], marker="^", color="#1b7837", lw=2, label="Clear 10m NDVI")
            ax_d2.set_ylabel("Sentinel-2 NDVI")
        axes[1, 1].set_xticks(range(1, 13)); axes[1, 1].set_xlabel("Month"); axes[1, 1].set_ylabel("Mean Cloud Cover (%)")
        axes[1, 1].set_title(f"D. Real Sentinel-2 L2A Cloud Cover & NDVI (n={len(cdf)} scenes)")
        axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis="y", alpha=0.2)
    else:
        axes[1, 1].text(0.5, 0.5, "Sentinel-2 catalog unavailable", ha="center", va="center")

    fig.suptitle("Application 2: Real India (Perambalur) Multi-API Agro-Climatic & Satellite Risk Forecasting (2021–2025)", y=1.01, fontsize=12)
    fig.tight_layout()
    out_fig = FIG_DIR / "fig_app2_real_perambalur_multiapi.png"
    fig.savefig(out_fig, dpi=220, bbox_inches="tight")
    shutil.copy2(out_fig, OVERLEAF_FIG_DIR / out_fig.name)
    plt.close(fig)
    print(f"Saved {out_fig} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
