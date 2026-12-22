"""Application 2B: Real Sentinel-1 SAR (VV/VH/RVI) vs. Full-Year Sentinel-2 Optical + Causal SAR Fusion.

Directly answers the NE monsoon cloud-cover gap in Perambalur, Tamil Nadu:
1. Compares FULL-YEAR (Jan-Dec 2021-2025) Sentinel-2 L2A tile 44PKT optical cloud cover
   against cloud-penetrating Sentinel-1 RTC (C-band VV/VH radar, orbit 92) coverage.
2. Tests strictly CAUSAL Sentinel-1 SAR fusion (backward merge_asof with allow_exact_matches=False
   so ONLY past radar passes <= t-1 are ever visible at day t!) inside Application 2's
   2025 Perambalur temporal test (Beta-Binomial CRPS + Cumulative Link NLL/RPS/ECE vs trees).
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
from ssdr import compute_crps_beta_binomial
from ssdr.data_pipeline import build_structured_design_matrix

DATA = ROOT / "Data"
SAT = DATA / "satellite"
METRICS = ROOT / "Experiments" / "metrics"
FIGS = ROOT / "Experiments" / "figures"
OV_FIGS = ROOT / "Overleaf" / "figures"
for d in [METRICS, FIGS, OV_FIGS]:
    d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    # Reuse base merged 4-API loader from run_real_india_perambalur_app
    sys.path.insert(0, str(CODE_DIR / "scripts"))
    from run_real_india_perambalur_app import load_merged_real_perambalur

    df, base_feats = load_merged_real_perambalur()
    sar_ts = pd.read_csv(SAT / "perambalur_sentinel1_sar_vv_vh_timeseries.csv", parse_dates=["date"])
    s1_cat = pd.read_csv(SAT / "perambalur_sentinel1_rtc_scenes.csv", parse_dates=["date"])
    s2_full = pd.read_csv(SAT / "perambalur_sentinel2_44pkt_fullyear_scenes.csv", parse_dates=["date"])

    # Strictly causal backward join per point_id (allow_exact_matches=False -> only passes strictly before date t!)
    sar_cols = ["vv_db_50m", "vh_db_50m", "vh_vv_db_ratio", "rvi_50m"]
    sar_clean = sar_ts[["date", "point_id", *sar_cols]].rename(columns={"date": "sar_date"}).sort_values("sar_date")
    df = df.sort_values("date").reset_index(drop=True)
    merged_parts = []
    for pid, gdf in df.groupby("point_id"):
        sdf = sar_clean[sar_clean["point_id"] == pid].drop(columns=["point_id"])
        if sdf.empty:
            continue
        m = pd.merge_asof(
            gdf.sort_values("date"),
            sdf.sort_values("sar_date"),
            left_on="date",
            right_on="sar_date",
            direction="backward",
            allow_exact_matches=False,
        )
        m["sar_age_days"] = (m["date"] - m["sar_date"]).dt.days.astype(float)
        merged_parts.append(m)
    mdf = pd.concat(merged_parts, ignore_index=True).dropna(subset=sar_cols + ["sar_age_days"]).sort_values(["date", "point_id"]).reset_index(drop=True)
    sar_feats = base_feats + sar_cols + ["sar_age_days"]
    print(f"REAL 5-API + SENTINEL-1 SAR PERAMBALUR DATASET: N={len(mdf)} | features={len(sar_feats)} (added {len(sar_cols)+1} causal SAR cols)")

    y_cnt = mdf["target_leaf_wet_days_next7d"].round().astype(np.int64).clip(0, 7).to_numpy()
    tier_map = np.array([0, 1, 1, 2, 2, 3, 3, 4], dtype=np.int64)
    y_ord = tier_map[y_cnt]
    m_trials = np.full(len(mdf), 7, dtype=np.int64)

    tr = np.where((mdf["year"] <= 2023).to_numpy())[0]
    va = np.where((mdf["year"] == 2024).to_numpy())[0]
    te = np.where((mdf["year"] == 2025).to_numpy())[0]
    print(f"Split: tr={len(tr)} (2021-2023) | va={len(va)} (2024) | te={len(te)} (2025)")

    coords = mdf[["latitude", "longitude"]].to_numpy(dtype=np.float32)
    doy = mdf["doy"].to_numpy(dtype=np.float32)
    rad = 2.0 * np.pi * doy / 365.0

    results = {}
    for tag, cols, sp_names in [
        ("NoSAR_4API", base_feats, ["era5_sm0_7_7d_lag", "era5_dpd_7d_lag", "era5_rain_sum_7d_lag", "era5_cloud_7d_lag", "GWETROOT_7d_lag"]),
        ("WithSAR_5API", sar_feats, ["era5_sm0_7_7d_lag", "era5_dpd_7d_lag", "era5_rain_sum_7d_lag", "era5_cloud_7d_lag", "GWETROOT_7d_lag", "vh_db_50m", "rvi_50m"]),
    ]:
        tab = mdf[cols].to_numpy(dtype=np.float32)
        X_tree = np.column_stack([tab, np.sin(rad), np.cos(rad), coords]).astype(np.float32)
        sp_idx = [cols.index(nm) for nm in sp_names if nm in cols]
        dm = build_structured_design_matrix(tab, coords, doy, tr, va, te, spline_col_indices=sp_idx, n_bspline_basis=8, n_doy_basis=8, n_tps_basis=4)

        ord_trees = run_tabular_ordinal_baselines(X_tree[tr], y_ord[tr], X_tree[te], y_ord[te], num_classes=5, seed=42)
        gam_ord = [train_structured_gam_ssdr(dm["X_tr"], y_ord[tr], dm["X_va"], y_ord[va], dm["X_te"], y_ord[te], dm["penalty_tensor"], "cumulative_link", epochs=140, lr=0.03, seed=s) for s in [42, 101, 202, 303, 404]]
        p_ord_ens = np.mean([r["probs"] for r in gam_ord], axis=0)
        ssdr_ord_m = evaluate_ordinal_probs(p_ord_ens, y_ord[te])

        cnt_trees = run_tabular_count_baselines(X_tree[tr], y_cnt[tr], X_tree[te], y_cnt[te], m_trials=7, seed=42)
        bb_res = [train_structured_gam_ssdr(dm["X_tr"], y_cnt[tr], dm["X_va"], y_cnt[va], dm["X_te"], y_cnt[te], dm["penalty_tensor"], "beta_binomial", total_trials_tr=m_trials[tr], total_trials_va=m_trials[va], total_trials_te=m_trials[te], epochs=150, lr=0.04, seed=s) for s in [42, 101, 202, 303, 404]]
        mu_e = np.mean([r["mu"] for r in bb_res], axis=0)
        phi_e = np.mean([r["phi"] for r in bb_res], axis=0)
        mean_e = np.mean([r["mean"] for r in bb_res], axis=0)
        bb_m = {
            "mae": round(float(np.mean(np.abs(mean_e - y_cnt[te]))), 4),
            "rmse": round(float(np.sqrt(np.mean((mean_e - y_cnt[te]) ** 2))), 4),
            "crps_bb": round(compute_crps_beta_binomial(mu_e, phi_e, m_trials[te], y_cnt[te]), 4),
            "nll": round(float(np.mean([r["metrics"]["nll"] for r in bb_res])), 4),
        }
        results[tag] = {
            "ordinal_ssdr_5seed_ts": ssdr_ord_m,
            "ordinal_trees": {k: m for k, (m, _) in ord_trees.items()},
            "count_ssdr_bb_5seed": bb_m,
            "count_trees": cnt_trees,
        }
        print(f"\n[{tag}] SSDR CLM: {ssdr_ord_m} | SSDR BB: {bb_m}")

    # Full-year optical vs SAR monthly availability summary
    s2_m = s2_full.groupby("month").agg(
        s2_scenes=("scene_id", "count"),
        s2_cloud_mean=("cloud_cover_pct", "mean"),
        s2_pct_clear_lt20=("cloud_cover_pct", lambda s: 100.0 * (s < 20).mean()),
    ).reset_index()
    s1_m = s1_cat.groupby("month").agg(s1_scenes=("scene_id", "count")).reset_index()
    comp_m = s2_m.merge(s1_m, on="month", how="outer").sort_values("month")
    comp_m.to_csv(METRICS / "app2_sar_vs_s2_monthly_coverage.csv", index=False)

    summary = {
        "provenance": "REAL_SENTINEL1_RTC_SAR + FULL_YEAR_SENTINEL2_44PKT + 4API_PERAMBALUR (ZERO synthetic data)",
        "n_s1_rtc_scenes_2021_2025": int(len(s1_cat)),
        "n_s1_sar_patch_rows": int(len(sar_ts)),
        "n_s1_sar_dates": int(sar_ts["date"].nunique()),
        "n_s2_44pkt_fullyear_scenes": int(len(s2_full)),
        "s2_44pkt_months_covered": sorted([int(x) for x in s2_full["month"].unique()]),
        "s2_44pkt_pct_cloudy_gt40": round(100.0 * float((s2_full["cloud_cover_pct"] > 40).mean()), 1),
        "s2_44pkt_pct_clear_lt20": round(100.0 * float((s2_full["cloud_cover_pct"] < 20).mean()), 1),
        "n_merged_rows": int(len(mdf)),
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "ablation": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (METRICS / "app2_sar_fusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4-panel Publication Figure: SAR vs Full-Year Optical + Real VV/VH/RVI Dynamics + Fusion Ablation
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=200)

    # A: Full-Year Sentinel-2 Cloud Cover vs Clear % (Jan-Dec!)
    axes[0, 0].bar(comp_m["month"], comp_m["s2_cloud_mean"], color="#737373", alpha=0.82, label="Mean S2 Cloud %")
    axes[0, 0].axhline(40, color="#cb181d", ls="--", lw=1.3, label="40% Optical Mask Limit")
    axes[0, 0].set_xticks(range(1, 13)); axes[0, 0].set_xlabel("Month (Full Year 2021–2025, Tile 44PKT)")
    axes[0, 0].set_ylabel("Mean Cloud Cover (%)")
    axes[0, 0].set_title(f"A. Full-Year S2 Optical Cloud Cover (n={len(s2_full)} scenes; {summary['s2_44pkt_pct_cloudy_gt40']}% >40%)")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(axis="y", alpha=0.25)

    # B: Sentinel-1 SAR vs Usable Clear S2 Scenes (<20% cloud) by Month
    s2_clear_cnt = s2_full[s2_full["cloud_cover_pct"] < 20].groupby("month")["scene_id"].count().reindex(range(1, 13), fill_value=0)
    s1_all_cnt = s1_cat.groupby("month")["scene_id"].count().reindex(range(1, 13), fill_value=0)
    w = 0.38
    xm = np.arange(1, 13)
    axes[0, 1].bar(xm - w/2, s2_clear_cnt.values, width=w, color="#fdae6b", label="Clear S2 Optical (<20% cloud)")
    axes[0, 1].bar(xm + w/2, s1_all_cnt.values, width=w, color="#1b7837", label="All S1-RTC SAR (Cloud-Free!)")
    axes[0, 1].set_xticks(xm); axes[0, 1].set_xlabel("Month (2021–2025 Total)")
    axes[0, 1].set_ylabel("Usable Scene Count")
    axes[0, 1].set_title(f"B. Cloud-Free Acquisitions: SAR (n={len(s1_cat)}) vs Clear Optical (n={int(s2_clear_cnt.sum())})")
    axes[0, 1].legend(fontsize=8); axes[0, 1].grid(axis="y", alpha=0.25)

    # C: Real Sentinel-1 VV/VH dB & RVI Seasonality over Perambalur Blocks
    msar = sar_ts.groupby("month")[["vv_db_50m", "vh_db_50m", "rvi_50m"]].mean().reset_index()
    axes[1, 0].plot(msar["month"], msar["vv_db_50m"], marker="o", color="#2c7fb8", lw=2, label="VV backscatter (dB)")
    axes[1, 0].plot(msar["month"], msar["vh_db_50m"], marker="s", color="#756bb1", lw=2, label="VH backscatter (dB)")
    ax_r = axes[1, 0].twinx()
    ax_r.plot(msar["month"], msar["rvi_50m"], marker="^", color="#1b7837", lw=2, ls="--", label="RVI = 4VH/(VV+VH)")
    axes[1, 0].set_xticks(range(1, 13)); axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("Backscatter (dB)"); ax_r.set_ylabel("Radar Veg. Index (RVI)")
    axes[1, 0].set_title(f"C. Real Sentinel-1 SAR Dynamics (Orbit 92, {sar_ts['date'].nunique()} Dates)")
    axes[1, 0].legend(loc="upper left", fontsize=7.5); ax_r.legend(loc="upper right", fontsize=7.5)
    axes[1, 0].grid(alpha=0.25)

    # D: Causal SAR Fusion Ablation (2025 Count CRPS)
    labels = ["CatBoost", "RF", "XGB", "LGBM", "SSDR BB"]
    no_sar = [
        results["NoSAR_4API"]["count_trees"]["CatBoost"]["crps_bb_approx"],
        results["NoSAR_4API"]["count_trees"]["RandomForest"]["crps_bb_approx"],
        results["NoSAR_4API"]["count_trees"]["XGBoost"]["crps_bb_approx"],
        results["NoSAR_4API"]["count_trees"]["LightGBM"]["crps_bb_approx"],
        results["NoSAR_4API"]["count_ssdr_bb_5seed"]["crps_bb"],
    ]
    w_sar = [
        results["WithSAR_5API"]["count_trees"]["CatBoost"]["crps_bb_approx"],
        results["WithSAR_5API"]["count_trees"]["RandomForest"]["crps_bb_approx"],
        results["WithSAR_5API"]["count_trees"]["XGBoost"]["crps_bb_approx"],
        results["WithSAR_5API"]["count_trees"]["LightGBM"]["crps_bb_approx"],
        results["WithSAR_5API"]["count_ssdr_bb_5seed"]["crps_bb"],
    ]
    xi = np.arange(len(labels))
    axes[1, 1].bar(xi - 0.19, no_sar, width=0.36, color="#969696", label="4-API (No SAR)")
    axes[1, 1].bar(xi + 0.19, w_sar, width=0.36, color="#1b7837", label="5-API (+ Causal S1 SAR)")
    axes[1, 1].set_xticks(xi); axes[1, 1].set_xticklabels(labels, fontsize=8.5)
    axes[1, 1].set_ylabel("2025 Test CRPS (Lower = Better)")
    axes[1, 1].set_title("D. Real 2025 Causal Sentinel-1 SAR Fusion Ablation")
    axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis="y", alpha=0.25)

    fig.suptitle("Perambalur Satellite Audit: Cloud-Penetrating Sentinel-1 SAR (VV/VH/RVI) vs. Full-Year Optical Sentinel-2", y=1.01, fontsize=11.8)
    fig.tight_layout()
    out_fig = FIGS / "fig_app2_sentinel1_sar_vs_optical.png"
    fig.savefig(out_fig, dpi=220, bbox_inches="tight")
    shutil.copy2(out_fig, OV_FIGS / out_fig.name)
    plt.close(fig)
    print(f"Saved {out_fig} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
