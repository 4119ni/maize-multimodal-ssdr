"""Application 1 (Scaled to ALL 1,077 Real CD&S Photos + True Nested Temperature Scaling).

100% REAL DATA from OSF s6ru5 (Ahmad et al. 2021, arXiv:2110.12084; Purdue ACRE, USA):
- Scales from 100-photo sample -> ALL ~1,077 real Dataset_Severity/{one..five} field photos!
- Runs on Apple Silicon MPS (or CUDA T4 / CPU automatically).
- Eliminates even 1-df optimism via STRICT NESTED TEMPERATURE SCALING:
  Inside every outer fold of 5-fold StratifiedGroupKFold (grouped by dHash64 Hamming <= 4),
  an inner validation split fits the scalar T*_fold strictly without touching outer test folds.
- Saves:
    * Experiments/metrics/app1_real_cds_1077_all_models.csv
    * Experiments/metrics/app1_real_cds_1077_summary.json
    * Experiments/predictions/app1_real_cds_1077_oof_predictions.csv
    * Experiments/figures/fig_app1_real_cds_1077_nested.png (+ copied to Overleaf/figures/)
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
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "Code"
sys.path.insert(0, str(CODE_DIR / "src"))
sys.path.insert(0, str(CODE_DIR))

from baselines.models import evaluate_ordinal_probs, run_tabular_ordinal_baselines
from ssdr import BSplineBasis, CumulativeLinkHead, PostHocOrthogonalizer, compute_ece
from ssdr.model import _FrozenBackbone

MANIFEST = ROOT / "Data" / "Metadata" / "cds_all_1077_manifest.csv"
METRICS = ROOT / "Experiments" / "metrics"
PREDS = ROOT / "Experiments" / "predictions"
FIGS = ROOT / "Experiments" / "figures"
OV_FIGS = ROOT / "Overleaf" / "figures"
for d in [METRICS, PREDS, FIGS, OV_FIGS]:
    d.mkdir(parents=True, exist_ok=True)


def cluster_near_duplicates(hex_hashes: list[str], max_hamming: int = 4) -> np.ndarray:
    n = len(hex_hashes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ints = [int(h, 16) for h in hex_hashes]
    # Fast vectorized Hamming check using numpy uint8 popcount
    mat = np.array(ints, dtype=np.uint64)
    for i in range(n):
        if i + 1 >= n:
            break
        xor = mat[i] ^ mat[i + 1 :]
        # bit_count in pure numpy via unpackbits of bytes
        bc = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        hits = np.where(bc <= max_hamming)[0]
        if len(hits):
            ri = find(i)
            for h in hits:
                rj = find(i + 1 + int(h))
                if ri != rj:
                    parent[rj] = ri
    return np.array([find(i) for i in range(n)], dtype=int)


def extract_leaf_color_traits(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
        h, s, v = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
        exg = 2.0 * g - r - b
        veg = (exg > 0.08) | ((h >= 55) & (h <= 165) & (s > 0.18))
        chl = (h >= 32) & (h <= 62) & (s > 0.22) & (v > 0.25)
        nec = (h >= 10) & (h < 38) & (s > 0.18) & (v > 0.15) & (v < 0.78)
        rows.append({
            "exg_mean": float(exg.mean()),
            "exg_std": float(exg.std()),
            "green_frac": float(veg.mean()),
            "chlorotic_frac": float(chl.mean()),
            "necrotic_frac": float(nec.mean()),
            "green_to_red": float((g.mean() + 1e-4) / (r.mean() + 1e-4)),
            "sat_mean": float(s.mean()),
            "val_mean": float(v.mean()),
        })
    return pd.DataFrame(rows)


def extract_timm_features(model_name: str, paths: list[Path], batch_size: int = 32) -> np.ndarray:
    import timm

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    raw = timm.create_model(model_name, pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(raw)
    tf = timm.data.create_transform(**cfg, is_training=False)
    bb = _FrozenBackbone(raw).to(device)
    feats = []
    with torch.no_grad():
        for s in range(0, len(paths), batch_size):
            batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s : s + batch_size]], dim=0).to(device)
            feats.append(bb(batch).cpu().numpy())
    del bb, raw
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.vstack(feats).astype(np.float32)


def _init_wide_clm(num_classes: int = 5) -> CumulativeLinkHead:
    head = CumulativeLinkHead(num_classes=num_classes)
    with torch.no_grad():
        head.cutpoint_0.fill_(-1.8)
        head.raw_deltas.fill_(0.75)
    return head


def probs_from_eta_and_cuts(eta: np.ndarray, cuts: np.ndarray, temp: float = 1.0) -> np.ndarray:
    e = (eta / temp)[:, None]
    t = cuts[None, :]
    cdf = 1.0 / (1.0 + np.exp(-np.clip(t - e, -30.0, 30.0)))
    cdf_f = np.concatenate([np.zeros((len(e), 1)), cdf, np.ones((len(e), 1))], axis=1)
    p = np.clip(cdf_f[:, 1:] - cdf_f[:, :-1], 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def fit_temp_on_inner_val(eta_va: np.ndarray, cuts: np.ndarray, y_va: np.ndarray) -> float:
    taus = torch.tensor(cuts, dtype=torch.float32).unsqueeze(0)
    et = torch.tensor(eta_va, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y_va, dtype=torch.long)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=40)

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(0.15, 8.0)
        cdf = torch.sigmoid(taus - et / t)
        cdf_f = torch.cat([torch.zeros(len(et), 1), cdf, torch.ones(len(et), 1)], dim=1)
        p = (cdf_f[:, 1:] - cdf_f[:, :-1]).clamp_min(1e-6)
        p = p / p.sum(dim=1, keepdim=True)
        loss = -torch.log(p.gather(1, yt.unsqueeze(1)).squeeze(1)).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.15, 8.0).detach().item())


def fit_clm_probe(X_tr, y_tr, X_va, X_te, l2_weight: float = 0.08, epochs: int = 280, lr: float = 0.04, seed: int = 42):
    torch.manual_seed(seed)
    sc = StandardScaler()
    Z_tr = sc.fit_transform(X_tr).astype(np.float32)
    Z_va = sc.transform(X_va).astype(np.float32)
    Z_te = sc.transform(X_te).astype(np.float32)
    lin = nn.Linear(Z_tr.shape[1], 1, bias=False)
    nn.init.normal_(lin.weight, std=0.02)
    head = _init_wide_clm(5)
    opt = torch.optim.AdamW([{"params": lin.parameters(), "lr": lr}, {"params": head.parameters(), "lr": lr * 1.5}], weight_decay=0.0)
    xt = torch.tensor(Z_tr); yt = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = head.nll(lin(xt), yt) + 0.5 * l2_weight * lin.weight.pow(2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        e_va = lin(torch.tensor(Z_va)).squeeze(-1).numpy()
        e_te = lin(torch.tensor(Z_te)).squeeze(-1).numpy()
        cuts = head.cutpoints().detach().numpy()
    return e_va, e_te, cuts


def build_color_splines(C_tr, C_va, C_te, n_basis: int = 6):
    sc = StandardScaler()
    Z_tr, Z_va, Z_te = sc.fit_transform(C_tr), sc.transform(C_va), sc.transform(C_te)
    b_tr, b_va, b_te, pbs = [Z_tr], [Z_va], [Z_te], [np.zeros((Z_tr.shape[1], Z_tr.shape[1]))]
    for ci in [0, 2, 3, 4]:  # exg_mean, green_frac, chlorotic_frac, necrotic_frac
        bs = BSplineBasis(n_basis=n_basis, degree=3)
        bt, S_raw = bs.fit_transform(Z_tr[:, ci])
        b_tr.append(bt); b_va.append(bs.transform(Z_va[:, ci])); b_te.append(bs.transform(Z_te[:, ci]))
        pbs.append(S_raw * 2.0)
    X_tr, X_va, X_te = np.hstack(b_tr).astype(np.float32), np.hstack(b_va).astype(np.float32), np.hstack(b_te).astype(np.float32)
    d = X_tr.shape[1]; S = np.zeros((d, d), dtype=np.float64); off = 0
    for pb in pbs:
        k = pb.shape[0]; S[off:off+k, off:off+k] = pb; off += k
    return X_tr, X_va, X_te, torch.tensor(S, dtype=torch.float32)


def fit_mm_pho_fold(X_tr, X_va, X_te, S_pen, Z_tr, Z_va, Z_te, y_tr, l2_img: float = 0.04, seed: int = 42):
    torch.manual_seed(seed)
    sc = StandardScaler()
    Zi_tr, Zi_va, Zi_te = sc.fit_transform(Z_tr).astype(np.float32), sc.transform(Z_va).astype(np.float32), sc.transform(Z_te).astype(np.float32)
    beta = nn.Parameter(torch.zeros(X_tr.shape[1], 1))
    lin = nn.Linear(Zi_tr.shape[1], 1, bias=False)
    nn.init.normal_(lin.weight, std=0.02)
    head = _init_wide_clm(5)
    xt, xv, xe = torch.tensor(X_tr), torch.tensor(X_va), torch.tensor(X_te)
    zt, zv, ze = torch.tensor(Zi_tr), torch.tensor(Zi_va), torch.tensor(Zi_te)
    yt = torch.tensor(y_tr, dtype=torch.long)
    opt = torch.optim.AdamW([{"params": [beta], "lr": 0.04}, {"params": lin.parameters(), "lr": 0.03}, {"params": head.parameters(), "lr": 0.05}], weight_decay=0.0)
    for _ in range(300):
        opt.zero_grad()
        loss = head.nll(xt @ beta + lin(zt), yt) + 0.5 * ((beta.T @ S_pen @ beta).squeeze() / len(X_tr)) + l2_img * lin.weight.pow(2).sum() + 0.015 * beta.pow(2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Xa_tr = torch.cat([torch.ones(len(xt), 1), xt], dim=1)
        Xa_va = torch.cat([torch.ones(len(xv), 1), xv], dim=1)
        Xa_te = torch.cat([torch.ones(len(xe), 1), xe], dim=1)
        beta_aug = torch.cat([torch.zeros(1), beta.detach().squeeze(-1)], dim=0)
        ei_tr, ei_va, ei_te = lin(zt), lin(zv), lin(ze)
        pho = PostHocOrthogonalizer(n_struct=Xa_tr.shape[1], n_params=1, ridge_eps=1e-8)
        pho.update(Xa_tr, ei_tr)
        pho.solve()
        _, es_tr, eu_tr = pho.decompose(Xa_tr, beta_aug, ei_tr)
        ev_tot, _, _ = pho.decompose(Xa_va, beta_aug, ei_va)
        et_tot, _, _ = pho.decompose(Xa_te, beta_aug, ei_te)
        before_te = (xe @ beta + ei_te).squeeze(-1).numpy()
        res = float((Xa_tr.T @ eu_tr.unsqueeze(-1)).abs().max().item())
        inv = float(np.max(np.abs(et_tot.numpy() - before_te)))
        return ev_tot.numpy(), et_tot.numpy(), head.cutpoints().detach().numpy(), res, inv, float(es_tr.var().item()), float(eu_tr.var().item())


def main() -> None:
    t0 = time.time()
    assert MANIFEST.exists(), f"Missing {MANIFEST}; run download_all_cds_osf.py first."
    df = pd.read_csv(MANIFEST)
    n_raw = len(df)
    df = df.drop_duplicates(subset=["sha256_orig"]).reset_index(drop=True)
    groups = cluster_near_duplicates(df["dhash64_hex"].tolist(), max_hamming=4)
    n_groups = int(len(np.unique(groups)))
    y = df["grade_0_4"].to_numpy(dtype=np.int64)
    paths = [ROOT / p for p in df["local_224_path"].tolist()]
    print(f"REAL CD&S FULL ARCHIVE: raw={n_raw} -> sha256_unique={len(df)} -> dHash_groups={n_groups}")
    if "exif_lat" in df.columns and df["exif_lat"].notna().any():
        print(f"  EXIF GPS ({int(df['has_exif_gps'].sum())}/{len(df)}): lat=[{df['exif_lat'].min():.4f}, {df['exif_lat'].max():.4f}], lon=[{df['exif_lon'].min():.4f}, {df['exif_lon'].max():.4f}]")

    color_df = extract_leaf_color_traits(paths)
    X_color = color_df.to_numpy(dtype=np.float32)

    backbones = {"ResNet18": "resnet18", "EfficientNetB0": "efficientnet_b0", "ViT_Tiny": "vit_tiny_patch16_224"}
    feats = {}
    for label, tid in backbones.items():
        print(f"Extracting {label} ({tid}) for {len(paths)} real photos...")
        feats[label] = extract_timm_features(tid, paths, batch_size=32)
        print(f"  {label}: {feats[label].shape}")

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tree_names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
    oof_p: dict[str, np.ndarray] = {f"{nm} (R18+Color)": np.zeros((len(df), 5)) for nm in tree_names}
    for k in [
        "SSDR_StructColor_GAM_CLM",
        "SSDR_CLM_ResNet18_5Seed_Raw", "SSDR_CLM_ResNet18_5Seed_NestedTS",
        "SSDR_CLM_EfficientNetB0_5Seed_Raw", "SSDR_CLM_EfficientNetB0_5Seed_NestedTS",
        "SSDR_CLM_ViT_Tiny_5Seed_Raw", "SSDR_CLM_ViT_Tiny_5Seed_NestedTS",
        "SSDR_CLM_Fused_R18+Eff+ViT_5Seed_Raw", "SSDR_CLM_Fused_R18+Eff+ViT_5Seed_NestedTS",
        "SSDR_MM_LeafColor+ViT_PHO_Raw", "SSDR_MM_LeafColor+ViT_PHO_NestedTS",
        "SSDR_MM_LeafColor+Fused3_PHO_Raw", "SSDR_MM_LeafColor+Fused3_PHO_NestedTS",
    ]:
        oof_p[k] = np.zeros((len(df), 5))

    ens_members_te = np.zeros((15, len(df), 5), dtype=np.float32)  # 3 backbones x 5 seeds
    pho_res_v, inv_v, sv_v, iv_v = [], [], [], []
    pho_res_f, inv_f, sv_f, iv_f = [], [], [], []
    nested_temps: dict[str, list[float]] = {k: [] for k in ["ResNet18", "EfficientNetB0", "ViT_Tiny", "Fused", "MM_ViT", "MM_Fused3"]}
    seeds = [42, 101, 202, 303, 404]

    for fi, (tr_full, te) in enumerate(outer_cv.split(np.zeros(len(df)), y, groups)):
        # STRICT NESTED inner split inside tr_full (never touches outer te!)
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + fi)
        itr_rel, iva_rel = next(inner_cv.split(np.zeros(len(tr_full)), y[tr_full], groups[tr_full]))
        tr, va = tr_full[itr_rel], tr_full[iva_rel]
        print(f"  Outer Fold {fi+1}/5: tr={len(tr)}, inner_val={len(va)}, te={len(te)}")

        # 1. Tree + Logistic baselines trained on FULL outer tr_full (fair comparison!)
        pca_t = PCA(n_components=32, random_state=42)
        Xt_tr = np.hstack([pca_t.fit_transform(feats["ResNet18"][tr_full]), X_color[tr_full]]).astype(np.float32)
        Xt_te = np.hstack([pca_t.transform(feats["ResNet18"][te]), X_color[te]]).astype(np.float32)
        rt = run_tabular_ordinal_baselines(Xt_tr, y[tr_full], Xt_te, y[te], num_classes=5, seed=42 + fi)
        for nm, (_, pr) in rt.items():
            oof_p[f"{nm} (R18+Color)"][te] = pr

        # 2. Color B-Splines (fit strictly on tr)
        Xc_tr, Xc_va, Xc_te, S_pen = build_color_splines(X_color[tr], X_color[va], X_color[te], n_basis=6)
        _, ec_te, hc = fit_clm_probe(Xc_tr, y[tr], Xc_va, Xc_te, l2_weight=0.05, seed=42 + fi)
        oof_p["SSDR_StructColor_GAM_CLM"][te] = probs_from_eta_and_cuts(ec_te, hc, 1.0)

        # 3. Single backbones (PCA-48 fit strictly on tr) + 5-seed CLM + STRICT inner-val nested TS
        pcs_tr, pcs_va, pcs_te = {}, {}, {}
        for bi, bl in enumerate(["ResNet18", "EfficientNetB0", "ViT_Tiny"]):
            pca = PCA(n_components=48, random_state=42)
            p_tr = pca.fit_transform(feats[bl][tr])
            p_va = pca.transform(feats[bl][va])
            p_te = pca.transform(feats[bl][te])
            pcs_tr[bl], pcs_va[bl], pcs_te[bl] = p_tr, p_va, p_te
            ev_s, et_s, cs = [], [], []
            for si, s in enumerate(seeds):
                ev_i, et_i, c_i = fit_clm_probe(p_tr, y[tr], p_va, p_te, l2_weight=0.06, seed=s + fi * 19)
                ev_s.append(ev_i); et_s.append(et_i); cs.append(c_i)
            cm = np.mean(cs, axis=0)
            t_fold = fit_temp_on_inner_val(np.mean(ev_s, axis=0), cm, y[va])
            nested_temps[bl].append(t_fold)
            oof_p[f"SSDR_CLM_{bl}_5Seed_Raw"][te] = np.mean([probs_from_eta_and_cuts(et_s[si], cm, 1.0) for si in range(5)], axis=0)
            p_ts_members = [probs_from_eta_and_cuts(et_s[si], cm, t_fold) for si in range(5)]
            oof_p[f"SSDR_CLM_{bl}_5Seed_NestedTS"][te] = np.mean(p_ts_members, axis=0)
            for si in range(5):
                ens_members_te[bi * 5 + si, te, :] = p_ts_members[si]

        # 4. Fused 3-Backbone (32+32+32 = 96-d) + Nested TS
        Zf_tr = np.hstack([pcs_tr["ResNet18"][:, :32], pcs_tr["EfficientNetB0"][:, :32], pcs_tr["ViT_Tiny"][:, :32]])
        Zf_va = np.hstack([pcs_va["ResNet18"][:, :32], pcs_va["EfficientNetB0"][:, :32], pcs_va["ViT_Tiny"][:, :32]])
        Zf_te = np.hstack([pcs_te["ResNet18"][:, :32], pcs_te["EfficientNetB0"][:, :32], pcs_te["ViT_Tiny"][:, :32]])
        ev_s, et_s, cs = [], [], []
        for s in seeds:
            ev_i, et_i, c_i = fit_clm_probe(Zf_tr, y[tr], Zf_va, Zf_te, l2_weight=0.14, seed=s + fi * 19)
            ev_s.append(ev_i); et_s.append(et_i); cs.append(c_i)
        cm = np.mean(cs, axis=0)
        t_fold = fit_temp_on_inner_val(np.mean(ev_s, axis=0), cm, y[va])
        nested_temps["Fused"].append(t_fold)
        oof_p["SSDR_CLM_Fused_R18+Eff+ViT_5Seed_Raw"][te] = np.mean([probs_from_eta_and_cuts(et_s[si], cm, 1.0) for si in range(5)], axis=0)
        oof_p["SSDR_CLM_Fused_R18+Eff+ViT_5Seed_NestedTS"][te] = np.mean([probs_from_eta_and_cuts(et_s[si], cm, t_fold) for si in range(5)], axis=0)

        # 5. TRUE Multimodal PHO: Leaf-Color B-Splines + ViT-Tiny (strict nested TS)
        ev_m, et_m, cm_m = [], [], []
        for s in seeds:
            ev_i, et_i, c_i, r_i, inv_i, sv_i, iv_i = fit_mm_pho_fold(Xc_tr, Xc_va, Xc_te, S_pen, pcs_tr["ViT_Tiny"], pcs_va["ViT_Tiny"], pcs_te["ViT_Tiny"], y[tr], l2_img=0.04, seed=s + fi * 19)
            ev_m.append(ev_i); et_m.append(et_i); cm_m.append(c_i)
            pho_res_v.append(r_i); inv_v.append(inv_i); sv_v.append(sv_i); iv_v.append(iv_i)
        cm = np.mean(cm_m, axis=0)
        t_fold = fit_temp_on_inner_val(np.mean(ev_m, axis=0), cm, y[va])
        nested_temps["MM_ViT"].append(t_fold)
        oof_p["SSDR_MM_LeafColor+ViT_PHO_Raw"][te] = np.mean([probs_from_eta_and_cuts(et_m[si], cm, 1.0) for si in range(5)], axis=0)
        oof_p["SSDR_MM_LeafColor+ViT_PHO_NestedTS"][te] = np.mean([probs_from_eta_and_cuts(et_m[si], cm, t_fold) for si in range(5)], axis=0)

        # 6. TRUE Multimodal PHO: Leaf-Color B-Splines + Fused 3-Backbone (ResNet18+EffNetB0+ViT)
        ev_m, et_m, cm_m = [], [], []
        for s in seeds:
            ev_i, et_i, c_i, r_i, inv_i, sv_i, iv_i = fit_mm_pho_fold(Xc_tr, Xc_va, Xc_te, S_pen, Zf_tr, Zf_va, Zf_te, y[tr], l2_img=0.10, seed=s + fi * 19)
            ev_m.append(ev_i); et_m.append(et_i); cm_m.append(c_i)
            pho_res_f.append(r_i); inv_f.append(inv_i); sv_f.append(sv_i); iv_f.append(iv_i)
        cm = np.mean(cm_m, axis=0)
        t_fold = fit_temp_on_inner_val(np.mean(ev_m, axis=0), cm, y[va])
        nested_temps["MM_Fused3"].append(t_fold)
        oof_p["SSDR_MM_LeafColor+Fused3_PHO_Raw"][te] = np.mean([probs_from_eta_and_cuts(et_m[si], cm, 1.0) for si in range(5)], axis=0)
        oof_p["SSDR_MM_LeafColor+Fused3_PHO_NestedTS"][te] = np.mean([probs_from_eta_and_cuts(et_m[si], cm, t_fold) for si in range(5)], axis=0)

    rows = [{"model": k, **evaluate_ordinal_probs(pr, y)} for k, pr in oof_p.items()]
    comp = pd.DataFrame(rows)
    comp.to_csv(METRICS / "app1_real_cds_1077_all_models.csv", index=False)
    print(f"\n=== APPLICATION 1 (FULL {len(df)} REAL CD&S PHOTOS, STRICT NESTED TS) ===")
    print(comp.to_string(index=False))

    p_best = oof_p["SSDR_MM_LeafColor+Fused3_PHO_NestedTS"]
    best_m = evaluate_ordinal_probs(p_best, y)
    cm_mat = np.zeros((5, 5), dtype=int)
    for yt_i, yp_i in zip(y, p_best.argmax(axis=1)):
        cm_mat[yt_i, yp_i] += 1
    print("\nMM_LeafColor+Fused3_PHO_NestedTS Confusion Matrix:\n", cm_mat)

    grades = np.arange(5, dtype=np.float64)
    mm_means = (ens_members_te * grades[None, None, :]).sum(axis=2)
    mm_vars = (ens_members_te * ((grades[None, None, :] - mm_means[:, :, None]) ** 2)).sum(axis=2)
    aleat, epist = mm_vars.mean(axis=0), mm_means.var(axis=0)

    sv_f_pct = 100.0 * np.mean(sv_f) / (np.mean(sv_f) + np.mean(iv_f) + 1e-12)
    sv_v_pct = 100.0 * np.mean(sv_v) / (np.mean(sv_v) + np.mean(iv_v) + 1e-12)

    pred_df = pd.concat([
        df[["orig_filename", "class_name", "grade_1_5", "grade_0_4", "exif_lat", "exif_lon", "exif_datetime", "local_224_path"]],
        color_df[["exg_mean", "chlorotic_frac", "necrotic_frac"]].round(4),
    ], axis=1)
    pred_df["pred_grade_1_5"] = p_best.argmax(axis=1) + 1
    pred_df["pred_mean_grade_1_5"] = np.round((p_best * grades[None, :]).sum(axis=1) + 1.0, 3)
    pred_df["aleatoric_var"] = np.round(aleat, 4)
    pred_df["epistemic_var"] = np.round(epist, 4)
    pred_df["abs_err"] = np.abs(pred_df["pred_grade_1_5"] - pred_df["grade_1_5"])
    pred_df.to_csv(PREDS / "app1_real_cds_1077_oof_predictions.csv", index=False)

    summary = {
        "provenance": "OSF_s6ru5_CDS_FULL_ARCHIVE (Ahmad et al. 2021, arXiv:2110.12084; Purdue ACRE USA; ZERO synthetic data; ZERO Perambalur join)",
        "cv_scheme": "Nested 5-Fold StratifiedGroupKFold (dHash64 Hamming<=4 grouped; inner val fold fits T*_fold strictly without touching outer test fold)",
        "n_raw": int(n_raw),
        "n_sha256_unique": int(len(df)),
        "n_dhash_groups": n_groups,
        "exif_gps_present": int(df["has_exif_gps"].sum()) if "has_exif_gps" in df.columns else 0,
        "exif_lat_range": [round(float(df["exif_lat"].min()), 5), round(float(df["exif_lat"].max()), 5)] if df["exif_lat"].notna().any() else None,
        "exif_lon_range": [round(float(df["exif_lon"].min()), 5), round(float(df["exif_lon"].max()), 5)] if df["exif_lon"].notna().any() else None,
        "nested_temperatures_mean": {k: round(float(np.mean(v)), 4) for k, v in nested_temps.items()},
        "max_pho_residual_mm_fused3": float(max(pho_res_f)),
        "max_pho_inv_err_mm_fused3": float(max(inv_f)),
        "max_pho_residual_mm_vit": float(max(pho_res_v)),
        "variance_attribution_pct": {
            "mm_fused3_color_bsplines": round(float(sv_f_pct), 2),
            "mm_fused3_vision_orthogonal": round(float(100.0 - sv_f_pct), 2),
            "mm_vit_color_bsplines": round(float(sv_v_pct), 2),
            "mm_vit_orthogonal": round(float(100.0 - sv_v_pct), 2),
        },
        "mean_aleatoric_var": round(float(aleat.mean()), 4),
        "mean_epistemic_var": round(float(epist.mean()), 4),
        "mm_fused3_metrics": best_m,
        "all_models": rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (METRICS / "app1_real_cds_1077_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4-panel Publication Figure
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.6), dpi=200)
    montage = np.ones((224, 224 * 5, 3), dtype=np.uint8) * 255
    for g in range(5):
        sub = df[df["grade_0_4"] == g]
        if not sub.empty:
            montage[:, g * 224 : (g + 1) * 224, :] = np.asarray(Image.open(ROOT / sub.iloc[0]["local_224_path"]).convert("RGB").resize((224, 224)))
    axes[0, 0].imshow(montage)
    axes[0, 0].set_xticks([112 + 224 * g for g in range(5)]); axes[0, 0].set_xticklabels([f"G{g+1} (n={(y==g).sum()})" for g in range(5)], fontsize=8)
    axes[0, 0].set_yticks([]); axes[0, 0].set_title(f"A. Full Real CD&S Archive (n={len(df)} Unique, {n_groups} dHash Groups)")

    yp = np.arange(len(comp))
    clrs = ["#1b7837" if "Fused3_PHO_NestedTS" in m else ("#2c7fb8" if "SSDR" in m else "#969696") for m in comp["model"]]
    axes[0, 1].barh(yp, comp["qwk"], color=clrs)
    axes[0, 1].set_yticks(yp); axes[0, 1].set_yticklabels(comp["model"], fontsize=6.8)
    axes[0, 1].invert_yaxis(); axes[0, 1].set_xlabel("OOF QWK (Strict Nested 5-Fold Group CV)")
    axes[0, 1].set_title("B. Trees vs CNN vs ViT vs Multimodal PHO (All 1,077 Photos)")
    axes[0, 1].grid(axis="x", alpha=0.25)

    axes[1, 0].imshow(cm_mat, cmap="Blues")
    for r in range(5):
        for c in range(5):
            axes[1, 0].text(c, r, str(cm_mat[r, c]), ha="center", va="center", color="white" if cm_mat[r, c] > cm_mat.max() * 0.5 else "black", fontsize=9.5)
    axes[1, 0].set_xticks(range(5)); axes[1, 0].set_xticklabels([f"G{i+1}" for i in range(5)])
    axes[1, 0].set_yticks(range(5)); axes[1, 0].set_yticklabels([f"G{i+1}" for i in range(5)])
    axes[1, 0].set_xlabel("Predicted Grade"); axes[1, 0].set_ylabel("True Grade")
    axes[1, 0].set_title(f"C. MM PHO (Color+R18+Eff+ViT) Matrix (QWK={best_m['qwk']:.3f})")

    ece_val, bins = compute_ece(p_best, y, n_bins=10)
    axes[1, 1].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    if bins:
        axes[1, 1].plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker="s", lw=2, color="#1b7837", label=f"Nested TS (ECE={ece_val:.3f}, 10 bins)")
    axes[1, 1].set_xlabel("Mean Predicted Confidence"); axes[1, 1].set_ylabel("Empirical Accuracy")
    axes[1, 1].set_title(f"D. Unbiased Nested Calibration (Color {sv_f_pct:.1f}% | Vision⊥ {100-sv_f_pct:.1f}%, Res={max(pho_res_f):.1e})")
    axes[1, 1].grid(alpha=0.25); axes[1, 1].legend(fontsize=8)

    fig.suptitle(f"Application 1 (Full Archive): Real CD&S {len(df)} Field Photos, Nested 5-Fold Group CV & Exact PHO", y=1.01, fontsize=11.8)
    fig.tight_layout()
    out_fig = FIGS / "fig_app1_real_cds_1077_nested.png"
    fig.savefig(out_fig, dpi=220, bbox_inches="tight")
    shutil.copy2(out_fig, OV_FIGS / out_fig.name)
    plt.close(fig)
    print(f"Saved {out_fig} in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
