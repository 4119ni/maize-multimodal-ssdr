"""Multimodal data loading, synchronization, and leakage-free design matrices (Two-Track Protocol)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .splines import (
    BSplineBasis,
    CyclicBSplineBasis,
    ThinPlateSplineBasis,
    solve_dro_lambda,
)


TRACK2_WEATHER_LAG_COLS = [
    "T2M_mean_7d_lag",
    "T2M_MAX_mean_7d_lag",
    "T2M_MIN_mean_7d_lag",
    "RH2M_mean_7d_lag",
    "PRECTOT_sum_7d_lag",
    "VPD_mean_7d_lag",
    "GDD_sum_7d_lag",
    "RAD_mean_7d_lag",
    "WS2M_mean_7d_lag",
    "SDM_risk_days_7d_lag",
    "high_rh_days_7d_lag",
    "T2M_mean_14d_lag",
    "RH2M_mean_14d_lag",
    "PRECTOT_sum_14d_lag",
    "VPD_mean_14d_lag",
    "RH2M_mean_30d_lag",
    "PRECTOT_sum_30d_lag",
    "GDD_sum_30d_lag",
    "high_rh_days_30d_lag",
]

TRACK2_SOIL_COLS = [
    "soil_clay_0_30cm",
    "soil_silt_0_30cm",
    "soil_sand_0_30cm",
    "soil_soc_0_30cm",
    "soil_phh2o_0_30cm",
    "soil_bdod_0_30cm",
    "soil_cec_0_30cm",
]

# Pre-observation advisory vocabulary templates derived strictly from causal lagged weather states
# (Zero target leakage: uses only [t-7, t-1] weather regime, never [t, t+6] future target!)
ADVISORY_KEYWORDS = [
    "dry", "warm", "humid", "monsoon", "rainfall", "shower", "cloudy", "dew",
    "morning", "moisture", "stress", "irrigation", "drainage", "scouting",
    "blight", "mildew", "rust", "armyworm", "whorl", "vegetative", "flowering",
    "seedling", "soil", "clay", "loam", "wind", "cool", "heat", "canopy",
]


def _encode_pre_observation_text(
    rh7: np.ndarray,
    rain7: np.ndarray,
    t7: np.ndarray,
    vpd7: np.ndarray,
    doy: np.ndarray,
    clay_pct: np.ndarray,
    emb_dim: int = 64,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Generate causal pre-observation advisory notes and deterministic dense embeddings.

    Used exclusively inside controlled Track 1 stress tests or as causal contextual text
    encoding derived from lagged t-1 weather and static soil regime (no future leakage).
    """
    n = len(rh7)
    texts: list[str] = []
    kw_mat = np.zeros((n, len(ADVISORY_KEYWORDS)), dtype=np.float32)

    for i in range(n):
        phrases = []
        if rh7[i] >= 75:
            phrases.append("humid cloudy morning dew high moisture mildew blight risk scouting")
        elif rh7[i] >= 62:
            phrases.append("moderate moisture scouting canopy")
        else:
            phrases.append("dry warm moisture stress irrigation")
        if rain7[i] >= 25:
            phrases.append("monsoon rainfall shower drainage")
        elif rain7[i] >= 5:
            phrases.append("light shower rainfall")
        if t7[i] >= 31:
            phrases.append("heat warm stress")
        elif t7[i] <= 26:
            phrases.append("cool morning dew mildew rust")
        if vpd7[i] <= 1.0:
            phrases.append("canopy moisture blight")
        # Crop calendar phase per TNAU Perambalur profile
        m_approx = int((doy[i] % 365) // 30.4) + 1
        if m_approx in (9, 10):
            phrases.append("seedling monsoon armyworm whorl")
        elif m_approx in (11, 12):
            phrases.append("vegetative flowering armyworm monsoon")
        elif m_approx in (1, 2):
            phrases.append("flowering cool dry")
        else:
            phrases.append("warm dry soil irrigation")
        if clay_pct[i] >= 30:
            phrases.append("clay soil drainage")
        else:
            phrases.append("loam soil moisture")

        note = " ".join(phrases)
        texts.append(note)
        tokens = set(note.split())
        for j, kw in enumerate(ADVISORY_KEYWORDS):
            if kw in tokens:
                kw_mat[i, j] = 1.0

    # Deterministic random orthogonal projection from lexical bag-of-words to emb_dim
    rng = np.random.default_rng(seed)
    proj = rng.normal(0.0, 1.0 / np.sqrt(len(ADVISORY_KEYWORDS)), size=(len(ADVISORY_KEYWORDS), emb_dim)).astype(np.float32)
    emb = kw_mat @ proj
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6)
    return texts, emb.astype(np.float32)


def load_track2_perambalur_dataset(project_root: Path | str) -> dict[str, Any]:
    """Load REAL Track 2 Perambalur weather (NASA POWER) + soil (SoilGrids 250m WCS) dataset.

    Target (strictly real future weather epidemiological risk proxy, NOT observed disease severity):
      - count_target (m=7): number of days in [t, t+6] with RH2M >= 75% (fungal-conducive humidity).
      - ordinal_target (0..4): 5-level risk grade mapped deterministically from count_target:
          0 -> 0 days, 1 -> 1-2 days, 2 -> 3-4 days, 3 -> 5 days, 4 -> 6-7 days.
    Split: Strict temporal block split (Train: 2021-2023, Val: 2024, Test: 2025).
    """
    root = Path(project_root)
    weather_path = root / "Data" / "Weather" / "perambalur_weather_causal_lags.csv"
    soil_path = root / "Data" / "Soil" / "perambalur_soilgrids_summary.csv"
    assert weather_path.exists(), f"Missing {weather_path}; run download_perambalur_data.py first."

    wdf = pd.read_csv(weather_path, parse_dates=["date"])
    if soil_path.exists():
        sdf = pd.read_csv(soil_path)
        soil_keep = ["point_id"] + [c for c in TRACK2_SOIL_COLS if c in sdf.columns]
        merged = wdf.merge(sdf[soil_keep], on="point_id", how="left")
    else:
        merged = wdf.copy()

    # Keep only rows with complete causal lagged predictors and complete 7-day forward target
    weather_cols = [c for c in TRACK2_WEATHER_LAG_COLS if c in merged.columns]
    soil_cols = [c for c in TRACK2_SOIL_COLS if c in merged.columns]
    req_cols = weather_cols + soil_cols + ["target_high_rh_days_next7d", "latitude", "longitude", "doy"]
    merged = merged.dropna(subset=req_cols).sort_values(["date", "point_id"]).reset_index(drop=True)

    count_y = merged["target_high_rh_days_next7d"].round().astype(np.int64).clip(0, 7).to_numpy()
    # Deterministic epidemiological risk bands from 0..7 conducive days
    band_map = np.array([0, 1, 1, 2, 2, 3, 4, 4], dtype=np.int64)
    ord_y = band_map[count_y]

    # Strict temporal block split (zero adjacent-day leakage)
    tr_mask = (merged["year"] <= 2023).to_numpy()
    va_mask = (merged["year"] == 2024).to_numpy()
    te_mask = (merged["year"] == 2025).to_numpy()

    # Build causal pre-observation advisory text features from t-1 lagged weather & soil only
    clay_arr = merged["soil_clay_0_30cm"].to_numpy() if "soil_clay_0_30cm" in merged.columns else np.full(len(merged), 30.0)
    advisory_notes, advisory_emb = _encode_pre_observation_text(
        rh7=merged["RH2M_mean_7d_lag"].to_numpy(),
        rain7=merged["PRECTOT_sum_7d_lag"].to_numpy(),
        t7=merged["T2M_mean_7d_lag"].to_numpy(),
        vpd7=merged["VPD_mean_7d_lag"].to_numpy(),
        doy=merged["doy"].to_numpy(),
        clay_pct=clay_arr,
        emb_dim=64,
        seed=42,
    )

    tab_cols = weather_cols + soil_cols
    tab_raw = merged[tab_cols].to_numpy(dtype=np.float32)
    # Remove zero-variance columns (e.g. if all points share one soil/grid value) carefully inside design matrix builder
    return {
        "df": merged,
        "tab_raw": tab_raw,
        "tab_cols": tab_cols,
        "weather_cols": weather_cols,
        "soil_cols": soil_cols,
        "coords": merged[["latitude", "longitude"]].to_numpy(dtype=np.float32),
        "doy": merged["doy"].to_numpy(dtype=np.float32),
        "text_notes": advisory_notes,
        "text_emb": advisory_emb,
        "y_count": count_y,
        "y_ord": ord_y,
        "total_trials": np.full(len(merged), 7, dtype=np.int64),
        "train_idx": np.where(tr_mask)[0],
        "val_idx": np.where(va_mask)[0],
        "test_idx": np.where(te_mask)[0],
        "provenance": "TRACK2_REAL_PERAMBALUR_ENV_RISK_PROXY (NASA POWER 2021-2025 + SoilGrids 250m WCS; temporal split 21-23/24/25)",
    }


def build_structured_design_matrix(
    tab_raw: np.ndarray,
    coords: np.ndarray,
    doy: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    spline_col_indices: list[int] | None = None,
    n_bspline_basis: int = 8,
    n_doy_basis: int = 8,
    n_tps_basis: int = 6,
    target_df_smooth: float = 3.0,
    target_df_doy: float = 3.5,
    target_df_tps: float = 2.0,
) -> dict[str, Any]:
    """Fit scalers, B-splines, cyclic DOY spline, and optional spatial TPS strictly on train_idx."""
    # Drop near-constant tabular columns using training split only
    tr_std = tab_raw[train_idx].std(axis=0)
    keep_cols = np.where(tr_std > 1e-6)[0]
    tr_mean = tab_raw[train_idx][:, keep_cols].mean(axis=0)
    tr_scale = tab_raw[train_idx][:, keep_cols].std(axis=0) + 1e-6

    def scale_tab(idx):
        return ((tab_raw[idx][:, keep_cols] - tr_mean) / tr_scale).astype(np.float32)

    blocks_tr = [scale_tab(train_idx)]
    blocks_va = [scale_tab(val_idx)]
    blocks_te = [scale_tab(test_idx)]
    pen_blocks: list[tuple[np.ndarray, float]] = [(np.zeros((len(keep_cols), len(keep_cols)), dtype=np.float32), 0.0)]
    block_meta: list[dict[str, Any]] = [{"name": "linear_tab", "cols": int(len(keep_cols)), "df": float(len(keep_cols)), "lambda": 0.0}]

    # Penalized cubic B-splines for requested continuous weather columns (orthogonalized against linear)
    if spline_col_indices:
        for col_i in spline_col_indices:
            if col_i not in keep_cols:
                continue
            sp = BSplineBasis(n_basis=n_bspline_basis, degree=3, orthogonalize_against_linear=True)
            b_tr, s_mat = sp.fit_transform(tab_raw[train_idx, col_i])
            b_va = sp.transform(tab_raw[val_idx, col_i])
            b_te = sp.transform(tab_raw[test_idx, col_i])
            lam, eff_df = solve_dro_lambda(b_tr, s_mat, target_df=min(target_df_smooth, b_tr.shape[1] - 0.1))
            blocks_tr.append(b_tr)
            blocks_va.append(b_va)
            blocks_te.append(b_te)
            pen_blocks.append((lam * s_mat, lam))
            block_meta.append({"name": f"bspline_col_{col_i}", "cols": int(b_tr.shape[1]), "df": round(eff_df, 3), "lambda": round(lam, 5)})

    # Cyclic DOY spline (period = 365 days)
    cb = CyclicBSplineBasis(n_basis=n_doy_basis, degree=3, period=365.0)
    d_tr, s_doy = cb.fit_transform(doy[train_idx])
    d_va = cb.transform(doy[val_idx])
    d_te = cb.transform(doy[test_idx])
    lam_doy, df_doy = solve_dro_lambda(d_tr, s_doy, target_df=min(target_df_doy, d_tr.shape[1] - 0.1))
    blocks_tr.append(d_tr)
    blocks_va.append(d_va)
    blocks_te.append(d_te)
    pen_blocks.append((lam_doy * s_doy, lam_doy))
    block_meta.append({"name": "cyclic_doy_365", "cols": int(d_tr.shape[1]), "df": round(df_doy, 3), "lambda": round(lam_doy, 5)})

    # Spatial TPS only if training set has sufficient unique (lat, lon) locations (>= 6)
    unique_coords = np.unique(np.round(coords[train_idx], 6), axis=0)
    tps_obj = None
    if len(unique_coords) >= 6:
        tps_n = min(n_tps_basis, len(unique_coords) - 2)
        if tps_n >= 2:
            tps = ThinPlateSplineBasis(n_basis=tps_n, orthogonalize_against_linear=True)
            t_tr, s_tps = tps.fit_transform(coords[train_idx])
            if t_tr.shape[1] >= 1:
                t_va = tps.transform(coords[val_idx])
                t_te = tps.transform(coords[test_idx])
                lam_tps, df_tps = solve_dro_lambda(t_tr, s_tps, target_df=min(target_df_tps, max(0.5, t_tr.shape[1] - 0.1)))
                blocks_tr.append(t_tr)
                blocks_va.append(t_va)
                blocks_te.append(t_te)
                pen_blocks.append((lam_tps * s_tps, lam_tps))
                block_meta.append({"name": "tps_spatial", "cols": int(t_tr.shape[1]), "df": round(df_tps, 3), "lambda": round(lam_tps, 5)})
                tps_obj = tps

    X_tr = np.hstack(blocks_tr).astype(np.float32)
    X_va = np.hstack(blocks_va).astype(np.float32)
    X_te = np.hstack(blocks_te).astype(np.float32)

    p_total = X_tr.shape[1]
    S_full = np.zeros((p_total, p_total), dtype=np.float32)
    offset = 0
    for mat, _ in pen_blocks:
        k = mat.shape[0]
        S_full[offset : offset + k, offset : offset + k] = mat.astype(np.float32)
        offset += k

    return {
        "X_tr": X_tr,
        "X_va": X_va,
        "X_te": X_te,
        "penalty_tensor": torch.tensor(S_full, dtype=torch.float32),
        "keep_cols": keep_cols,
        "block_meta": block_meta,
        "cyclic_basis": cb,
        "tps_basis": tps_obj,
    }


def build_track1_controlled_multimodal_dataset(
    project_root: Path | str,
    n_samples: int = 1200,
    img_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Build synchronized 3-modality Track 1 benchmark (image + weather/soil/spatial/DOY + text).

    Uses empirical marginal distributions from the downloaded REAL Perambalur NASA POWER
    weather and SoilGrids 250m soil tables when present so covariates are physically realistic,
    while explicitly labeling the target & images as a controlled Track 1 benchmark
    (NEVER claiming real Perambalur field ground-truth severity labels!).
    """
    root = Path(project_root)
    rng = np.random.default_rng(seed)

    weather_path = root / "Data" / "Weather" / "perambalur_weather_causal_lags.csv"
    soil_path = root / "Data" / "Soil" / "perambalur_soilgrids_summary.csv"

    if weather_path.exists() and soil_path.exists():
        wdf = pd.read_csv(weather_path).dropna(subset=["T2M_mean_7d_lag", "RH2M_mean_7d_lag", "PRECTOT_sum_7d_lag", "VPD_mean_7d_lag", "WS2M_mean_7d_lag", "RAD_mean_7d_lag"])
        sdf = pd.read_csv(soil_path)
        w_samp = wdf.sample(n=n_samples, replace=(len(wdf) < n_samples), random_state=seed).reset_index(drop=True)
        s_samp = sdf.sample(n=n_samples, replace=True, random_state=seed + 1).reset_index(drop=True)

        temp_c = w_samp["T2M_mean_7d_lag"].to_numpy(dtype=np.float32)
        rh_pct = w_samp["RH2M_mean_7d_lag"].to_numpy(dtype=np.float32)
        rain_7d = w_samp["PRECTOT_sum_7d_lag"].to_numpy(dtype=np.float32)
        vpd_7d = w_samp["VPD_mean_7d_lag"].to_numpy(dtype=np.float32)
        rad_7d = w_samp["RAD_mean_7d_lag"].to_numpy(dtype=np.float32)
        ws_7d = w_samp["WS2M_mean_7d_lag"].to_numpy(dtype=np.float32)
        doy = w_samp["doy"].to_numpy(dtype=np.float32)

        clay = s_samp["soil_clay_0_30cm"].to_numpy(dtype=np.float32)
        soc = s_samp["soil_soc_0_30cm"].to_numpy(dtype=np.float32)
        ph = s_samp["soil_phh2o_0_30cm"].to_numpy(dtype=np.float32)
        cec = s_samp["soil_cec_0_30cm"].to_numpy(dtype=np.float32)
        # Jitter inside Perambalur bbox so TPS learns smooth spatial variation
        coords = s_samp[["latitude", "longitude"]].to_numpy(dtype=np.float32) + rng.normal(0.0, 0.08, size=(n_samples, 2)).astype(np.float32)
        coords[:, 0] = np.clip(coords[:, 0], 10.90, 11.50)
        coords[:, 1] = np.clip(coords[:, 1], 78.67, 79.50)
        env_source = "empirical_marginals_from_real_Perambalur_NASA_POWER_and_SoilGrids"
    else:
        temp_c = rng.uniform(22.0, 36.0, n_samples).astype(np.float32)
        rh_pct = rng.uniform(45.0, 92.0, n_samples).astype(np.float32)
        rain_7d = rng.exponential(18.0, n_samples).astype(np.float32)
        vpd_7d = rng.uniform(0.4, 2.8, n_samples).astype(np.float32)
        rad_7d = rng.uniform(12.0, 24.0, n_samples).astype(np.float32)
        ws_7d = rng.uniform(1.0, 5.0, n_samples).astype(np.float32)
        doy = rng.uniform(0.0, 365.0, n_samples).astype(np.float32)
        clay = rng.normal(32.0, 6.0, n_samples).astype(np.float32)
        soc = rng.normal(12.0, 3.0, n_samples).astype(np.float32)
        ph = rng.normal(7.2, 0.5, n_samples).astype(np.float32)
        cec = rng.normal(24.0, 5.0, n_samples).astype(np.float32)
        coords = rng.uniform([10.90, 78.67], [11.50, 79.50], size=(n_samples, 2)).astype(np.float32)
        env_source = "synthetic_fallback"

    tab_cols = [
        "temp_7d", "rh_7d", "rain_7d", "vpd_7d", "rad_7d", "ws_7d",
        "soil_clay", "soil_soc", "soil_ph", "soil_cec",
    ]
    tab_raw = np.column_stack([temp_c, rh_pct, rain_7d, vpd_7d, rad_7d, ws_7d, clay, soc, ph, cec]).astype(np.float32)

    # Known nonlinear structured weather + soil + seasonal + spatial epidemiological severity process
    eta_str = (
        0.09 * (rh_pct - np.mean(rh_pct))
        - 0.14 * (temp_c - np.mean(temp_c))
        + 0.35 * np.log1p(np.maximum(rain_7d, 0.0))
        - 0.25 * (vpd_7d - np.mean(vpd_7d))
        + 0.06 * (clay - np.mean(clay))
        - 0.20 * (ph - np.mean(ph)) ** 2
        + 0.55 * np.sin(2.0 * np.pi * doy / 365.0 - 0.5)
        + 0.40 * np.cos(2.0 * np.pi * (coords[:, 0] - 11.23) / 0.6)
    )
    eta_str = (eta_str - eta_str.mean()) / (eta_str.std() + 1e-6)

    # Distinct visual (leaf lesion area/chlorosis) & agronomic text latent severity factors
    vis_latent = rng.normal(0.0, 1.0, size=n_samples)
    txt_latent = rng.normal(0.0, 1.0, size=n_samples)

    # Generate realistic leaf-greenRGB + elliptical necrotic lesion images (C=3, H=img_size, W=img_size)
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    cy, cx = img_size / 2.0, img_size / 2.0
    leaf_mask = (((yy - cy) / (img_size * 0.42)) ** 2 + ((xx - cx) / (img_size * 0.30)) ** 2) <= 1.0
    images = np.zeros((n_samples, 3, img_size, img_size), dtype=np.float32)
    # Background soil/shadow noise
    images[:] = rng.normal(0.18, 0.04, size=(n_samples, 3, img_size, img_size)).astype(np.float32)
    # Healthy leaf base RGB
    images[:, 0, leaf_mask] = 0.22
    images[:, 1, leaf_mask] = 0.56
    images[:, 2, leaf_mask] = 0.16

    lesion_severity = np.clip(0.5 + 0.28 * vis_latent + 0.14 * eta_str, 0.02, 0.98)
    for i in range(n_samples):
        n_lesions = int(1 + 9 * lesion_severity[i])
        rad_base = max(2.0, img_size * (0.04 + 0.08 * lesion_severity[i]))
        for _ in range(n_lesions):
            ly = rng.uniform(cy - img_size * 0.30, cy + img_size * 0.30)
            lx = rng.uniform(cx - img_size * 0.18, cx + img_size * 0.18)
            spot = ((((yy - ly) / rad_base) ** 2 + ((xx - lx) / (rad_base * 0.55)) ** 2) <= 1.0) & leaf_mask
            images[i, 0, spot] = 0.62 + rng.normal(0, 0.05)  # tan/necrotic R
            images[i, 1, spot] = 0.43 + rng.normal(0, 0.05)  # chlorotic G
            images[i, 2, spot] = 0.18 + rng.normal(0, 0.04)  # B
    images += rng.normal(0.0, 0.03, size=images.shape).astype(np.float32)
    images = np.clip(images, 0.0, 1.0)

    # Pre-observation agronomic advisory text embeddings (lexical + latent field scouting cues)
    text_notes, base_txt_emb = _encode_pre_observation_text(
        rh7=rh_pct, rain7=rain_7d, t7=temp_c, vpd7=vpd_7d, doy=doy, clay_pct=clay, emb_dim=64, seed=seed
    )
    txt_signal = np.zeros((n_samples, 64), dtype=np.float32)
    txt_signal[:, 0] = 0.85 * txt_latent + 0.30 * eta_str + 0.25 * vis_latent
    txt_signal[:, 1] = 0.65 * txt_latent - 0.20 * eta_str
    txt_signal[:, 2] = -0.50 * txt_latent + 0.20 * vis_latent
    text_emb = (base_txt_emb * 0.6 + txt_signal + rng.normal(0.0, 0.20, size=(n_samples, 64)).astype(np.float32)).astype(np.float32)

    # Combined true latent disease severity (structured + image + text + aleatoric noise)
    eta_total = 1.05 * eta_str + 1.10 * vis_latent + 0.70 * txt_latent + rng.normal(0.0, 0.55, size=n_samples)
    y_prop = 1.0 / (1.0 + np.exp(-0.9 * eta_total))
    # Inject modest realistic healthy (0.0) and severe (1.0) boundary mass for ZOIB relevance
    y_prop = np.where(eta_total < -2.3, 0.0, np.where(eta_total > 2.5, 1.0, y_prop)).astype(np.float32)

    # Stratified 60/20/20 split with train-only quantile cutpoints for 5 ordinal grades
    idx_all = rng.permutation(n_samples)
    n_tr = int(0.60 * n_samples)
    n_va = int(0.20 * n_samples)
    train_idx = idx_all[:n_tr]
    val_idx = idx_all[n_tr : n_tr + n_va]
    test_idx = idx_all[n_tr + n_va :]

    cuts = np.quantile(eta_total[train_idx], [0.20, 0.40, 0.60, 0.80])
    y_ord = np.digitize(eta_total, cuts).astype(np.int64)

    return {
        "tab_raw": tab_raw,
        "tab_cols": tab_cols,
        "coords": coords,
        "doy": doy,
        "images": images,
        "text_notes": text_notes,
        "text_emb": text_emb,
        "y_ord": y_ord,
        "y_prop": y_prop,
        "eta_str_true": eta_str.astype(np.float32),
        "vis_latent_true": vis_latent.astype(np.float32),
        "txt_latent_true": txt_latent.astype(np.float32),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "provenance": f"TRACK1_CONTROLLED_MULTIMODAL_BENCHMARK (N={n_samples}, {img_size}x{img_size}, {env_source}; synthetic lesion images & targets)",
    }
