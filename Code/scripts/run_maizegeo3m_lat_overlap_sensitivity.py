#!/usr/bin/env python3
"""MaizeGeo3M 20N-50N Latitude-Overlap Sensitivity Check.

Evaluates saved 2-deg spatial-block OOF predictions strictly inside the
overlapping 20N-50N latitude band (n=141: 76 foliar_fungal, 65 host_zea_mays,
75 spatial blocks) and runs a fresh 5-fold spatial-block CV refit for
environment-only models inside 20N-50N to quantify how much performance
remains once temperate-vs-tropical latitude reporting bias is controlled.

Saves Experiments/metrics/track3_maizegeo3m_lat_overlap_sensitivity.json
without overwriting any existing metric file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "src"))
sys.path.insert(0, str(ROOT / "Code"))

from baselines.models import run_tabular_ordinal_baselines
from scripts.run_maizegeo3m_ssdr import (
    _eval_binary,
    _fit_mm_binary_pho,
    _impute_and_build_struct,
)


def main() -> None:
    oof = pd.read_csv(ROOT / "Experiments/predictions/track3_maizegeo3m_oof_predictions.csv")
    master = pd.read_csv(ROOT / "Data/MaizeGeo3M/maizegeo3m_master.csv")

    sub = oof[(oof["lat"] >= 20.0) & (oof["lat"] <= 50.0)].copy().reset_index(drop=True)
    y = sub["y_true"].to_numpy(dtype=np.int64)
    yr = pd.to_datetime(sub["observed_on"]).dt.year.to_numpy()
    yr_auc = max(float(roc_auc_score(y, yr)), 1.0 - float(roc_auc_score(y, yr)))
    lat_auc = max(float(roc_auc_score(y, sub["lat"].to_numpy())), 1.0 - float(roc_auc_score(y, sub["lat"].to_numpy())))

    oof_metrics = {
        "SSDR_Env_GAM_Only_OOF_subset": _eval_binary(sub["p_env_only"].to_numpy(), y),
        "SSDR_MM_PHO_Hierarchical_5Seed_OOF_subset": _eval_binary(sub["p_ssdr_hier_5seed"].to_numpy(), y),
        "CatBoost_All3_OOF_subset": _eval_binary(sub["p_catboost_all3"].to_numpy(), y),
    }

    m_sub = master[master["sample_id"].isin(sub["sample_id"])].copy().reset_index(drop=True)
    y_m = (m_sub["cohort"] == "foliar_fungal").astype(np.int64).to_numpy()
    g_m = m_sub["spatial_block_2deg"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    refit_oof = {
        k: np.zeros(len(m_sub))
        for k in [
            "SSDR_Env_GAM_Only",
            "LogisticRegression (EnvOnly)",
            "RandomForest (EnvOnly)",
            "XGBoost (EnvOnly)",
            "CatBoost (EnvOnly)",
        ]
    }
    for fi, (tr, te) in enumerate(cv.split(np.zeros(len(m_sub)), y_m, g_m)):
        X_tr, X_te, S_pen, raw_imp = _impute_and_build_struct(m_sub, tr, te)
        refit_oof["SSDR_Env_GAM_Only"][te], _ = _fit_mm_binary_pho(
            X_tr, X_te, S_pen, None, None, None, None, y_m[tr], seed=42 + fi
        )
        rt = run_tabular_ordinal_baselines(raw_imp[tr], y_m[tr], raw_imp[te], y_m[te], num_classes=2, seed=42 + fi)
        for nm in ["LogisticRegression", "RandomForest", "XGBoost", "CatBoost"]:
            refit_oof[f"{nm} (EnvOnly)"][te] = rt[nm][1][:, 1]

    refit_metrics = {k: _eval_binary(v, y_m) for k, v in refit_oof.items()}

    out = {
        "latitude_band": "20N-50N",
        "source_cohort": "MaizeGeo3M year-balanced foliar_fungal vs. host_zea_mays (pest_faw_india excluded)",
        "n_eval": int(len(sub)),
        "n_pos_foliar_fungal": int(y.sum()),
        "n_neg_host_zea_mays": int((1 - y).sum()),
        "n_spatial_blocks_2deg": int(sub["spatial_block_2deg"].nunique()),
        "year_only_shortcut_auc": round(yr_auc, 4),
        "lat_only_shortcut_auc": round(lat_auc, 4),
        "oof_subset_evaluation": oof_metrics,
        "fresh_spatial_cv_refit_env_only": refit_metrics,
    }
    out_path = ROOT / "Experiments/metrics/track3_maizegeo3m_lat_overlap_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
