"""Track 3 (MaizeGeo3M): Real co-located 3-modality SSDR + real Purdue CD&S ZOIBHead benchmark.

Part A — MaizeGeo3M Co-Located 3-Modality Occurrence Benchmark (year-balanced!):
  - Target: foliar_fungal (1) vs. host_zea_mays (0) with real matched (lat, lon, observed_on)
    (and auxiliary corn_smut vs. host_zea_mays multi-class evaluation reported separately).
  - Note: auxiliary pest_faw_india is excluded from foliar disease models because citizen-science
    FAW photos include larvae/adults on non-maize hosts (verified visually on inat_318605453.jpg).
  - Modalities (all real, exact point-date alignment, zero leakage):
      1. Structured: NASA POWER + ERA5-Land causal lags + SoilGrids 5-15 cm + S2 60d cloud stats
         + thin-plate spatial spline (lat, lon) + cyclic DOY spline (period=365)
      2. Image: frozen-BN timm ViT-Tiny + ResNet-18 embeddings (PCA fit on tr only)
      3. Text: sentence-transformers/all-MiniLM-L6-v2 (384-d) over causal_text_scrubbed
         (0 leaked pathogen/disease/crop tokens verified by regex)
  - Validation: 5-fold StratifiedGroupKFold grouped by 2-deg spatial blocks (prevents farm/county
    leakage!) + year-only shortcut audit + paired cluster bootstrap 95% CIs (B=5,000).
  - MultiModalityPHO (parallel & hierarchical) enforces exact training-split orthogonality
    across structured -> image -> text and attributes variance share per real modality.

Part B — Real ZOIBHead Evaluation on Purdue CD&S (n=1,074 unique EXIF-GPS field photos):
  - Evaluates ZOIBHead on green-masked spectral leaf-damage proportion y in [0, 1]
    (explicitly labeled as an automated spectral proxy, validated via Spearman rho vs. human 1-5 grades).

Saves metrics/JSON/predictions and 4-panel figure copied to Overleaf/figures/.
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
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "Code"
sys.path.insert(0, str(CODE_DIR / "src"))
sys.path.insert(0, str(CODE_DIR))

from baselines.models import evaluate_ordinal_probs, run_tabular_ordinal_baselines
from scripts.run_real_cds_1077_nested import cluster_near_duplicates, extract_timm_features
from ssdr import (
    BSplineBasis,
    CumulativeLinkHead,
    CyclicBSplineBasis,
    MultiModalityPHO,
    ThinPlateSplineBasis,
    ZOIBHead,
    compute_crps_zoib,
    compute_ece,
)

MASTER_CSV = ROOT / "Data" / "MaizeGeo3M" / "maizegeo3m_master.csv"
METRICS = ROOT / "Experiments" / "metrics"
PREDS = ROOT / "Experiments" / "predictions"
FIGS = ROOT / "Experiments" / "figures"
OV_FIGS = ROOT / "Overleaf" / "figures"
for d in [METRICS, PREDS, FIGS, OV_FIGS]:
    d.mkdir(parents=True, exist_ok=True)

ENV_COLS = [
    "p_t2m_7d", "p_t2m_14d", "p_t2m_30d",
    "p_rh_7d", "p_rh_14d", "p_rh_30d",
    "p_rain_7d", "p_rain_14d", "p_rain_30d",
    "p_ws2m_7d", "p_rad_7d", "p_vpd_7d",
    "p_gwettop_7d", "p_gwetroot_30d", "p_cloud_7d", "p_fungal_days_14d",
    "e_dpd_7d", "e_dpd_14d", "e_rain_hrs_7d", "e_et0_sum_7d",
    "e_cloud_7d", "e_sm0_7_7d", "e_sm0_7_30d", "e_vpdmax_7d", "e_leaf_wet_days_14d",
    "soil_clay_5_15cm", "soil_silt_5_15cm", "soil_sand_5_15cm",
    "soil_soc_5_15cm", "soil_phh2o_5_15cm", "soil_bdod_5_15cm", "soil_cec_5_15cm",
    "s2_scenes_60d", "s2_clear_lt20_60d", "s2_cloud_mean_60d",
]


def _encode_texts_minilm(texts: list[str]) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id)
    mdl.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt")
            out = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            embs.append(pooled.numpy())
    return np.vstack(embs).astype(np.float32)


def _impute_and_build_struct(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray):
    raw = df[ENV_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    # Train-only median imputation and z-scoring
    med = np.nanmedian(raw[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    raw_imp = np.where(np.isfinite(raw), raw, med[None, :])
    sc = StandardScaler()
    z_tr = sc.fit_transform(raw_imp[tr])
    z_te = sc.transform(raw_imp[te])

    blocks_tr = [z_tr]
    blocks_te = [z_te]
    pen_blocks = [np.zeros((z_tr.shape[1], z_tr.shape[1]), dtype=np.float64)]

    # Cubic B-splines on key physical drivers
    spline_names = ["p_rh_14d", "e_dpd_14d", "p_rain_14d", "e_sm0_7_7d"]
    for nm in spline_names:
        ci = ENV_COLS.index(nm)
        bs = BSplineBasis(n_basis=6, degree=3, orthogonalize_against_linear=True)
        bt, s_mat = bs.fit_transform(raw_imp[tr, ci])
        blocks_tr.append(bt)
        blocks_te.append(bs.transform(raw_imp[te, ci]))
        pen_blocks.append(s_mat * 3.0)

    # Cyclic DOY spline
    doy = df["doy"].to_numpy(dtype=np.float64)
    cb = CyclicBSplineBasis(n_basis=6, degree=3, period=365.0)
    dt_tr, s_doy = cb.fit_transform(doy[tr])
    blocks_tr.append(dt_tr)
    blocks_te.append(cb.transform(doy[te]))
    pen_blocks.append(s_doy * 3.0)

    # Spatial thin-plate regression spline over (lat, lon)
    coords = df[["lat", "lon"]].to_numpy(dtype=np.float64)
    tps = ThinPlateSplineBasis(n_basis=8, orthogonalize_against_linear=True)
    tp_tr, s_tps = tps.fit_transform(coords[tr])
    if tp_tr.shape[1] >= 1:
        blocks_tr.append(tp_tr)
        blocks_te.append(tps.transform(coords[te]))
        pen_blocks.append(s_tps * 3.0)

    X_tr = np.hstack(blocks_tr).astype(np.float32)
    X_te = np.hstack(blocks_te).astype(np.float32)
    d = X_tr.shape[1]
    S = np.zeros((d, d), dtype=np.float64)
    off = 0
    for pb in pen_blocks:
        k = pb.shape[0]
        S[off : off + k, off : off + k] = pb
        off += k
    return X_tr, X_te, torch.tensor(S, dtype=torch.float32), raw_imp


def _fit_mm_binary_pho(X_tr, X_te, S_pen, Zi_tr, Zi_te, Zt_tr, Zt_te, y_tr, mode: str = "hierarchical", use_penalized_pho: bool = False, seed: int = 42):
    torch.manual_seed(seed)
    n = len(X_tr)
    b_str = nn.Parameter(torch.zeros(X_tr.shape[1], 1))
    bias = nn.Parameter(torch.zeros(1))
    w_img = nn.Linear(Zi_tr.shape[1], 1, bias=False) if Zi_tr is not None else None
    w_txt = nn.Linear(Zt_tr.shape[1], 1, bias=False) if Zt_tr is not None else None
    params = [{"params": [b_str, bias], "lr": 0.035}]
    if w_img is not None:
        nn.init.normal_(w_img.weight, std=0.02)
        params.append({"params": w_img.parameters(), "lr": 0.03})
    if w_txt is not None:
        nn.init.normal_(w_txt.weight, std=0.02)
        params.append({"params": w_txt.parameters(), "lr": 0.03})

    xt, xe = torch.tensor(X_tr), torch.tensor(X_te)
    it = torch.tensor(Zi_tr) if Zi_tr is not None else None
    ie = torch.tensor(Zi_te) if Zi_te is not None else None
    tt = torch.tensor(Zt_tr) if Zt_tr is not None else None
    te = torch.tensor(Zt_te) if Zt_te is not None else None
    yt = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(params, weight_decay=0.0)

    for _ in range(280):
        opt.zero_grad()
        eta = xt @ b_str + bias
        reg = 0.5 * ((b_str.T @ S_pen @ b_str).squeeze() / n) + 0.04 * b_str.pow(2).sum()
        if w_img is not None:
            eta = eta + w_img(it)
            reg = reg + 0.12 * w_img.weight.pow(2).sum()
        if w_txt is not None:
            eta = eta + w_txt(tt)
            reg = reg + 0.15 * w_txt.weight.pow(2).sum()
        loss = bce(eta, yt) + reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        Xa_tr = torch.cat([torch.ones(len(xt), 1), xt], dim=1)
        Xa_te = torch.cat([torch.ones(len(xe), 1), xe], dim=1)
        beta_aug = torch.cat([bias.detach(), b_str.detach().squeeze(-1)], dim=0)
        raw_tr_dict, raw_te_dict = {}, {}
        if w_img is not None:
            raw_tr_dict["image"] = w_img(it)
            raw_te_dict["image"] = w_img(ie)
        if w_txt is not None:
            raw_tr_dict["text"] = w_txt(tt)
            raw_te_dict["text"] = w_txt(te)

        raw_te_tot = (xe @ b_str + bias).squeeze(-1)
        for v in raw_te_dict.values():
            raw_te_tot = raw_te_tot + v.squeeze(-1)

        if not raw_tr_dict:
            p_te = torch.sigmoid(raw_te_tot).numpy()
            return p_te, {"pho_res": 0.0, "inv_err": 0.0, "shares_pct": {"structured": 100.0}}

        order = [m for m in ["image", "text"] if m in raw_tr_dict]
        eta_str_tr = (xt @ b_str + bias).detach()
        eta_str_te = (xe @ b_str + bias).detach()
        mm = MultiModalityPHO(n_struct=Xa_tr.shape[1], modality_names=order, n_params=1, mode=mode, ridge_eps=1e-7)
        mm.update(Xa_tr, raw_tr_dict)
        if use_penalized_pho:
            K_aug = torch.zeros((Xa_tr.shape[1], Xa_tr.shape[1]), dtype=torch.float64)
            K_aug[1:, 1:] = S_pen.double() + 0.08 * n * torch.eye(X_tr.shape[1], dtype=torch.float64)
            mm.solve(penalty_matrix=K_aug)
        else:
            mm.solve()
        dec_tr = mm.decompose(Xa_tr, eta_str_tr, raw_tr_dict)
        dec_te = mm.decompose(Xa_te, eta_str_te, raw_te_dict)
        tot_te = dec_te["eta"].squeeze(-1)
        str_tr = dec_tr["eta_str"].squeeze(-1)
        orth_tr = {m: dec_tr[f"eta_{m}"].squeeze(-1) for m in order}

        max_res = max(float((Xa_tr.T @ v.unsqueeze(-1)).abs().max().item()) for v in orth_tr.values())
        inv_err = float((tot_te - raw_te_tot).abs().max().item())
        vars_map = {"structured": float(str_tr.var().item())}
        for k, v in orth_tr.items():
            vars_map[k] = float(v.var().item())
        vsum = sum(vars_map.values()) + 1e-12
        shares = {k: round(100.0 * v / vsum, 2) for k, v in vars_map.items()}
        p_te = torch.sigmoid(tot_te).numpy()
        return p_te, {"pho_res": max_res, "inv_err": inv_err, "shares_pct": shares}


def _eval_binary(p1: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p1c = np.clip(p1, 1e-6, 1.0 - 1e-6)
    P = np.column_stack([1.0 - p1c, p1c])
    nll = float(-np.mean(y * np.log(p1c) + (1 - y) * np.log(1.0 - p1c)))
    brier = float(np.mean((p1c - y) ** 2))
    ece, _ = compute_ece(P, y, n_bins=10)
    auc = float(roc_auc_score(y, p1c))
    ap = float(average_precision_score(y, p1c))
    acc = float(np.mean((p1c >= 0.5) == y))
    return {"nll": round(nll, 4), "brier": round(brier, 4), "ece": round(ece, 4), "roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "acc": round(acc, 4)}


def _cluster_boot_auc_diff(y, groups, p_ref, p_oth, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    buckets = [np.where(inv == g)[0] for g in range(len(ug))]
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ug), size=len(ug))
        idx = np.concatenate([buckets[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_ref[idx]) - roc_auc_score(y[idx], p_oth[idx]))
    obs = float(roc_auc_score(y, p_ref) - roc_auc_score(y, p_oth))
    return {"diff": round(obs, 4), "ci95_lo": round(float(np.quantile(diffs, 0.025)), 4), "ci95_hi": round(float(np.quantile(diffs, 0.975)), 4)}


def run_maizegeo3m_part_a() -> dict:
    print("=== [Part A] MaizeGeo3M: Co-Located Real 3-Modality Benchmark (Spatial-Block 2-deg CV) ===")
    df = pd.read_csv(MASTER_CSV)
    # Year-balance core binary cohort (foliar_fungal=1 vs host_zea_mays=0)
    core = df[df["cohort"].isin(["foliar_fungal", "host_zea_mays"])].copy().reset_index(drop=True)
    rng = np.random.default_rng(42)
    balanced_idx = []
    ff = core[core["cohort"] == "foliar_fungal"]
    zm = core[core["cohort"] == "host_zea_mays"]
    for yr, grp in ff.groupby("year"):
        balanced_idx.extend(grp.index.tolist())
        zm_y = zm[zm["year"] == yr]
        if len(zm_y) == 0:
            continue
        take = min(len(zm_y), max(len(grp), 15))
        pick = rng.choice(zm_y.index.to_numpy(), size=take, replace=False)
        balanced_idx.extend(pick.tolist())
    # Also retain all full core rows for reporting, evaluate year-balanced primary
    sub = core.loc[sorted(set(balanced_idx))].reset_index(drop=True)
    y = (sub["cohort"] == "foliar_fungal").astype(np.int64).to_numpy()
    groups = sub["spatial_block_2deg"].to_numpy()
    print(f"  Full core: n={len(core)} | Year-balanced primary: n={len(sub)} (pos={int(y.sum())}, neg={int((1-y).sum())}, blocks={len(np.unique(groups))})")
    print("  Year x Cohort (balanced):\n", pd.crosstab(sub["year"], sub["cohort"]).to_string())

    # Shortcut audits (year & latitude reporting-bias diagnostics!)
    yr_auc = float(roc_auc_score(y, sub["year"].to_numpy()))
    yr_auc = max(yr_auc, 1.0 - yr_auc)
    lat_auc = float(roc_auc_score(y, sub["lat"].to_numpy()))
    lat_auc = max(lat_auc, 1.0 - lat_auc)
    print(f"  Shortcut audits -> year AUC={yr_auc:.3f} | latitude AUC={lat_auc:.3f} (reporting bias caveat)")

    # Extract frozen real embeddings
    img_paths = [ROOT / p for p in sub["image_path"].tolist()]
    img_r18 = extract_timm_features("resnet18", img_paths, batch_size=32)
    img_vit = extract_timm_features("vit_tiny_patch16_224", img_paths, batch_size=32)
    img_raw = np.hstack([img_r18, img_vit]).astype(np.float32)
    txt_raw = _encode_texts_minilm(sub["causal_text_scrubbed"].tolist())
    print(f"  Extracted real embeddings: img={img_raw.shape}, txt={txt_raw.shape}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    base_names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
    oof: dict[str, np.ndarray] = {f"{nm} (EnvOnly)": np.zeros(len(sub)) for nm in base_names}
    for k in [
        "LogisticRegression (All3)", "CatBoost (All3)", "XGBoost (All3)",
        "SSDR_Env_GAM_Only", "SSDR_ImageOnly", "SSDR_TextOnly",
        "SSDR_MM_PHO_Parallel", "SSDR_MM_PHO_Hierarchical_5Seed",
        "SSDR_MM_PHO_Penalized_Hier_5Seed",
    ]:
        oof[k] = np.zeros(len(sub))

    pho_res_h, inv_h, shares_h = [], [], []
    pho_res_p, inv_p, shares_p = [], [], []
    pho_res_pen, inv_pen, shares_pen = [], [], []
    seeds = [42, 101, 202, 303, 404]

    for fi, (tr, te) in enumerate(cv.split(np.zeros(len(sub)), y, groups)):
        X_tr, X_te, S_pen, raw_imp = _impute_and_build_struct(sub, tr, te)
        # PCA strictly on tr
        pi = PCA(n_components=min(24, len(tr) - 2), random_state=42)
        pi_tr = pi.fit_transform(img_raw[tr])
        sc_i = StandardScaler().fit(pi_tr)
        Zi_tr = sc_i.transform(pi_tr).astype(np.float32)
        Zi_te = sc_i.transform(pi.transform(img_raw[te])).astype(np.float32)

        pt = PCA(n_components=min(16, len(tr) - 2), random_state=42)
        pt_tr = pt.fit_transform(txt_raw[tr])
        sc_t = StandardScaler().fit(pt_tr)
        Zt_tr = sc_t.transform(pt_tr).astype(np.float32)
        Zt_te = sc_t.transform(pt.transform(txt_raw[te])).astype(np.float32)

        # Tabular baselines (Env only)
        env_raw_tr = raw_imp[tr]
        env_raw_te = raw_imp[te]
        rt_e = run_tabular_ordinal_baselines(env_raw_tr, y[tr], env_raw_te, y[te], num_classes=2, seed=42 + fi)
        for nm, (_, pr) in rt_e.items():
            oof[f"{nm} (EnvOnly)"][te] = pr[:, 1]

        # Tabular baselines (All 3 concatenated)
        all_tr = np.hstack([env_raw_tr, Zi_tr, Zt_tr]).astype(np.float32)
        all_te = np.hstack([env_raw_te, Zi_te, Zt_te]).astype(np.float32)
        rt_a = run_tabular_ordinal_baselines(all_tr, y[tr], all_te, y[te], num_classes=2, seed=42 + fi)
        oof["LogisticRegression (All3)"][te] = rt_a["LogisticRegression"][1][:, 1]
        oof["CatBoost (All3)"][te] = rt_a["CatBoost"][1][:, 1]
        oof["XGBoost (All3)"][te] = rt_a["XGBoost"][1][:, 1]

        # SSDR ablations
        oof["SSDR_Env_GAM_Only"][te], _ = _fit_mm_binary_pho(X_tr, X_te, S_pen, None, None, None, None, y[tr], seed=42 + fi)
        oof["SSDR_ImageOnly"][te], _ = _fit_mm_binary_pho(np.zeros((len(tr), 1), np.float32), np.zeros((len(te), 1), np.float32), torch.zeros((1, 1)), Zi_tr, Zi_te, None, None, y[tr], seed=42 + fi)
        oof["SSDR_TextOnly"][te], _ = _fit_mm_binary_pho(np.zeros((len(tr), 1), np.float32), np.zeros((len(te), 1), np.float32), torch.zeros((1, 1)), None, None, Zt_tr, Zt_te, y[tr], seed=42 + fi)

        p_par, info_p = _fit_mm_binary_pho(X_tr, X_te, S_pen, Zi_tr, Zi_te, Zt_tr, Zt_te, y[tr], mode="parallel", seed=42 + fi)
        oof["SSDR_MM_PHO_Parallel"][te] = p_par
        pho_res_p.append(info_p["pho_res"]); inv_p.append(info_p["inv_err"]); shares_p.append(info_p["shares_pct"])

        h_preds = []
        for s in seeds:
            ph, info_h = _fit_mm_binary_pho(X_tr, X_te, S_pen, Zi_tr, Zi_te, Zt_tr, Zt_te, y[tr], mode="hierarchical", seed=s + fi * 17)
            h_preds.append(ph)
            pho_res_h.append(info_h["pho_res"]); inv_h.append(info_h["inv_err"]); shares_h.append(info_h["shares_pct"])
        oof["SSDR_MM_PHO_Hierarchical_5Seed"][te] = np.mean(h_preds, axis=0)

        pen_preds = []
        for s in seeds:
            ppen, info_pen = _fit_mm_binary_pho(X_tr, X_te, S_pen, Zi_tr, Zi_te, Zt_tr, Zt_te, y[tr], mode="hierarchical", use_penalized_pho=True, seed=s + fi * 17)
            pen_preds.append(ppen)
            pho_res_pen.append(info_pen["pho_res"]); inv_pen.append(info_pen["inv_err"]); shares_pen.append(info_pen["shares_pct"])
        oof["SSDR_MM_PHO_Penalized_Hier_5Seed"][te] = np.mean(pen_preds, axis=0)

    # Also evaluate exact unorthogonalized 3-modality check (note: PHO preserves total eta verbatim!)
    rows = [{"model": k, **_eval_binary(v, y)} for k, v in oof.items()]
    comp = pd.DataFrame(rows)
    comp.to_csv(METRICS / "track3_maizegeo3m_all_models.csv", index=False)
    print("\n  MaizeGeo3M Spatial-Block 5-Fold OOF Results (foliar_fungal vs host_zea_mays):")
    print(comp.to_string(index=False))

    mean_shares_h = {k: round(float(np.mean([s[k] for s in shares_h])), 2) for k in shares_h[0]}
    mean_shares_p = {k: round(float(np.mean([s[k] for s in shares_p])), 2) for k in shares_p[0]}
    mean_shares_pen = {k: round(float(np.mean([s[k] for s in shares_pen])), 2) for k in shares_pen[0]}
    print(f"  Unpenalized Hier PHO shares: {mean_shares_h} | max_res={max(pho_res_h):.2e} | inv_err={max(inv_h):.2e}")
    print(f"  Penalized   Hier PHO shares: {mean_shares_pen} | max_res={max(pho_res_pen):.2e} | inv_err={max(inv_pen):.2e}")
    print(f"  Parallel         PHO shares: {mean_shares_p} | max_res={max(pho_res_p):.2e}")

    boot = {
        "vs_EnvGAM": _cluster_boot_auc_diff(y, groups, oof["SSDR_MM_PHO_Hierarchical_5Seed"], oof["SSDR_Env_GAM_Only"]),
        "vs_TextOnly": _cluster_boot_auc_diff(y, groups, oof["SSDR_MM_PHO_Hierarchical_5Seed"], oof["SSDR_TextOnly"]),
        "vs_ImageOnly": _cluster_boot_auc_diff(y, groups, oof["SSDR_MM_PHO_Hierarchical_5Seed"], oof["SSDR_ImageOnly"]),
        "vs_CatBoost_All3": _cluster_boot_auc_diff(y, groups, oof["SSDR_MM_PHO_Hierarchical_5Seed"], oof["CatBoost (All3)"]),
        "vs_XGBoost_All3": _cluster_boot_auc_diff(y, groups, oof["SSDR_MM_PHO_Hierarchical_5Seed"], oof["XGBoost (All3)"]),
    }

    pred_out = sub[["sample_id", "cohort", "taxon_label", "lat", "lon", "observed_on", "spatial_block_2deg", "image_path"]].copy()
    pred_out["y_true"] = y
    pred_out["p_ssdr_hier_5seed"] = np.round(oof["SSDR_MM_PHO_Hierarchical_5Seed"], 4)
    pred_out["p_env_only"] = np.round(oof["SSDR_Env_GAM_Only"], 4)
    pred_out["p_catboost_all3"] = np.round(oof["CatBoost (All3)"], 4)
    pred_out.to_csv(PREDS / "track3_maizegeo3m_oof_predictions.csv", index=False)

    return {
        "n_master_total": int(len(df)),
        "n_core_full": int(len(core)),
        "n_balanced_eval": int(len(sub)),
        "n_pos_foliar_fungal": int(y.sum()),
        "n_neg_host_zea_mays": int((1 - y).sum()),
        "n_spatial_blocks_2deg": int(len(np.unique(groups))),
        "year_only_shortcut_auc": round(yr_auc, 4),
        "lat_only_shortcut_auc": round(lat_auc, 4),
        "max_pho_res_hier": float(max(pho_res_h)),
        "max_inv_err_hier": float(max(inv_h)),
        "max_inv_err_pen": float(max(inv_pen)),
        "variance_shares_hierarchical_pct": mean_shares_h,
        "variance_shares_penalized_hier_pct": mean_shares_pen,
        "variance_shares_parallel_pct": mean_shares_p,
        "cluster_bootstrap_auc_diff": boot,
        "all_models": rows,
        "comp_df": comp,
        "sub_df": sub,
    }


def run_cds_zoib_part_b() -> dict:
    print("\n=== [Part B] Real ZOIBHead Benchmark on Purdue CD&S (n=1,074 green-masked damage proportion) ===")
    df = pd.read_csv(ROOT / "Data" / "Metadata" / "cds_all_1077_manifest.csv").drop_duplicates("sha256_orig").reset_index(drop=True)
    groups = cluster_near_duplicates(df["dhash64_hex"].tolist(), max_hamming=4)
    paths = [ROOT / p for p in df["local_224_path"].tolist()]
    grades = df["grade_1_5"].to_numpy(dtype=np.int64)

    # Green-masked chlorotic + necrotic fraction inside detected leaf pixels -> proxy y in [0, 1]
    y_prop = np.empty(len(paths), dtype=np.float32)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
        h, s, v = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
        exg = 2.0 * g - r - b
        leaf_mask = ((exg > 0.05) | ((h >= 42) & (h <= 165) & (s > 0.16))) & (v > 0.12)
        dmg = ((h >= 12) & (h <= 56) & (s > 0.22) & (v > 0.14))
        denom = float(leaf_mask.sum() + dmg.sum())
        frac = float(dmg.sum() / denom) if denom > 20 else 0.0
        # Exact zero boundary if < 0.5% damaged leaf pixels (tests ZOIB zero-inflation atom)
        y_prop[i] = 0.0 if frac < 0.005 else min(frac, 1.0)

    rho, pval = spearmanr(y_prop, grades)
    zero_pct = 100.0 * float((y_prop == 0.0).mean())
    print(f"  Spectral damage proxy: Spearman rho vs human G1-5 = {rho:.4f} (p={pval:.2e}) | exact zeros = {zero_pct:.1f}% | mean={y_prop.mean():.4f} max={y_prop.max():.4f}")

    feats = extract_timm_features("vit_tiny_patch16_224", paths, batch_size=32)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_mean = np.zeros(len(df))
    oof_mu, oof_phi, oof_alpha, oof_gamma = [np.zeros(len(df)) for _ in range(4)]

    for fi, (tr, te) in enumerate(cv.split(np.zeros(len(df)), grades - 1, groups)):
        pca = PCA(n_components=32, random_state=42)
        sc = StandardScaler()
        Z_tr = sc.fit_transform(pca.fit_transform(feats[tr])).astype(np.float32)
        Z_te = sc.transform(pca.transform(feats[te])).astype(np.float32)

        torch.manual_seed(42 + fi)
        lin = nn.Linear(Z_tr.shape[1], 4)
        nn.init.zeros_(lin.weight)
        with torch.no_grad():
            lin.bias.copy_(torch.tensor([-1.5, 2.0, -2.0, -3.0]))
        head = ZOIBHead()
        opt = torch.optim.AdamW(lin.parameters(), lr=0.04, weight_decay=0.01)
        zt, ze = torch.tensor(Z_tr), torch.tensor(Z_te)
        yt = torch.tensor(y_prop[tr], dtype=torch.float32)
        for _ in range(260):
            opt.zero_grad()
            loss = head.nll(lin(zt), yt) + 0.02 * lin.weight.pow(2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            etas_te = lin(ze)
            ps = head.params(etas_te)
            st = head.summary_stats(etas_te)
            oof_mean[te] = st["mean"].numpy()
            oof_mu[te] = ps["mu"].numpy()
            oof_phi[te] = ps["phi"].numpy()
            oof_alpha[te] = ps["alpha"].numpy()
            oof_gamma[te] = ps["gamma"].numpy()

    mae = float(np.mean(np.abs(oof_mean - y_prop)))
    rmse = float(np.sqrt(np.mean((oof_mean - y_prop) ** 2)))
    crps = compute_crps_zoib(oof_mu, oof_phi, oof_alpha, oof_gamma, y_prop)
    # Note: remove unused placeholder and compute empirical point-mass baseline MAE (= Dirac CRPS)
    crps_const = float(np.mean(np.abs(y_prop - y_prop.mean())))
    print(f"  ZOIBHead 5-fold OOF: MAE={mae:.4f} | RMSE={rmse:.4f} | CRPS={crps:.4f} (vs constant MAE={crps_const:.4f})")
    return {
        "proxy_definition": "Green-masked chlorotic+necrotic fraction (<0.005 mapped to exact 0.0); automated spectral proxy, NOT hand-traced lesion mask",
        "n_unique": int(len(df)),
        "spearman_rho_vs_human_g1_5": round(float(rho), 4),
        "spearman_p": float(pval),
        "exact_zero_pct": round(zero_pct, 2),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "crps_zoib": round(crps, 4),
        "const_mean_mae": round(crps_const, 4),
        "y_prop": y_prop,
        "oof_mean": oof_mean,
        "grades": grades,
    }


def make_figure(pa: dict, pb: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=200)

    # A: Global map of MaizeGeo3M real observations
    master = pd.read_csv(MASTER_CSV)
    palette = {"foliar_fungal": "#cb181d", "corn_smut": "#6a51a3", "host_zea_mays": "#238b45", "pest_faw_india": "#fd8d3c"}
    for coh, clr in palette.items():
        sub = master[master["cohort"] == coh]
        axes[0, 0].scatter(sub["lon"], sub["lat"], s=18, alpha=0.72, c=clr, label=f"{coh} (n={len(sub)})")
    axes[0, 0].axhline(0, color="#aaaaaa", lw=0.7, ls="--")
    axes[0, 0].set_xlim(-135, 155); axes[0, 0].set_ylim(-50, 68)
    axes[0, 0].set_xlabel("Longitude"); axes[0, 0].set_ylabel("Latitude")
    axes[0, 0].set_title(f"A. MaizeGeo3M Real Co-Located Observations (n={len(master)})")
    axes[0, 0].legend(fontsize=7.5, loc="lower left"); axes[0, 0].grid(alpha=0.2)

    # B: ROC-AUC comparison across modalities and baselines
    comp = pa["comp_df"]
    yp = np.arange(len(comp))
    clrs = ["#1b7837" if "Hierarchical" in m else ("#2c7fb8" if "SSDR" in m else "#969696") for m in comp["model"]]
    axes[0, 1].barh(yp, comp["roc_auc"], color=clrs)
    axes[0, 1].set_yticks(yp); axes[0, 1].set_yticklabels(comp["model"], fontsize=7.2)
    axes[0, 1].invert_yaxis(); axes[0, 1].set_xlim(0.45, 1.0)
    axes[0, 1].set_xlabel("Spatial-Block 5-Fold OOF ROC-AUC")
    axes[0, 1].set_title(f"B. Ablation & Baselines (Year AUC={pa['year_only_shortcut_auc']:.2f}, Lat AUC={pa['lat_only_shortcut_auc']:.2f})")
    axes[0, 1].grid(axis="x", alpha=0.25)

    # C: MultiModalityPHO variance decomposition (Unpenalized vs Ridge-Penalized PHO!)
    mods = ["structured", "image", "text"]
    x = np.arange(len(mods))
    pv = [pa["variance_shares_hierarchical_pct"].get(m, 0.0) for m in mods]
    hv = [pa["variance_shares_penalized_hier_pct"].get(m, 0.0) for m in mods]
    axes[1, 0].bar(x - 0.18, pv, width=0.35, color="#969696", label="Unpenalized Hier PHO (p/n~0.4)")
    axes[1, 0].bar(x + 0.18, hv, width=0.35, color="#1b7837", label="Ridge-Penalized Hier PHO")
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(["Env/Soil/Spatial/DOY", "Field Image", "Causal Text"])
    axes[1, 0].set_ylabel("Latent Variance Share (%)")
    axes[1, 0].set_title(f"C. Real 3-Modality PHO Attribution (inv err={pa['max_inv_err_pen']:.1e})")
    axes[1, 0].legend(fontsize=7.5); axes[1, 0].grid(axis="y", alpha=0.25)

    # D: Real Purdue CD&S ZOIBHead predicted vs observed spectral damage proportion
    axes[1, 1].scatter(pb["y_prop"], pb["oof_mean"], c=pb["grades"], cmap="YlOrRd", s=14, alpha=0.6)
    lim = max(0.35, float(max(pb["y_prop"].max(), pb["oof_mean"].max())))
    axes[1, 1].plot([0, lim], [0, lim], "k--", lw=1)
    axes[1, 1].set_xlabel("Observed Spectral Damage Proportion [0,1]")
    axes[1, 1].set_ylabel("ZOIBHead OOF Predicted Mean")
    axes[1, 1].set_title(f"D. Real CD&S ZOIBHead (rho={pb['spearman_rho_vs_human_g1_5']:.3f}, CRPS={pb['crps_zoib']:.4f})")
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("Track 3: MaizeGeo3M Co-Located 3-Modality SSDR & Real CD&S ZOIBHead", y=1.01, fontsize=12)
    fig.tight_layout()
    out = FIGS / "fig_track3_maizegeo3m_and_zoib.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    shutil.copy2(out, OV_FIGS / out.name)
    plt.close(fig)
    print(f"\nSaved {out}")


def main() -> None:
    t0 = time.time()
    pa = run_maizegeo3m_part_a()
    pb = run_cds_zoib_part_b()
    make_figure(pa, pb)
    pa_clean = {k: v for k, v in pa.items() if k not in ("comp_df", "sub_df")}
    pb_clean = {k: v for k, v in pb.items() if k not in ("y_prop", "oof_mean", "grades")}
    out_json = METRICS / "track3_maizegeo3m_summary.json"
    out_json.write_text(json.dumps({"part_a_maizegeo3m": pa_clean, "part_b_cds_zoib": pb_clean, "elapsed_sec": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
