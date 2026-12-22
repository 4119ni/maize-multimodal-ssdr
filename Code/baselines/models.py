"""Baseline tabular ML (RF, XGBoost, LightGBM, CatBoost), standalone CNN/NLP, and SSDR runners."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ssdr import (
    MultimodalSSDR,
    SSDRDeepEnsemble,
    TemperatureScaler,
    build_tabular_mlp,
    compute_brier,
    compute_crps_beta_binomial,
    compute_ece,
    compute_nll_ordinal,
    compute_qwk,
    compute_rps,
)


def _align_proba(model, X: np.ndarray, num_classes: int = 5) -> np.ndarray:
    """Ensure predict_proba always returns shape (N, num_classes) even if a class is absent."""
    raw = model.predict_proba(X)
    out = np.full((len(X), num_classes), 1e-6, dtype=np.float64)
    for col_idx, cls in enumerate(model.classes_):
        out[:, int(cls)] = np.clip(raw[:, col_idx], 1e-6, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def evaluate_ordinal_probs(probs: np.ndarray, y_true: np.ndarray, num_classes: int = 5) -> dict[str, float]:
    """Compute strictly proper ordinal scoring rules plus point metrics."""
    P = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    yt = np.asarray(y_true, dtype=int)
    yp = P.argmax(axis=1)
    ece, _ = compute_ece(P, yt, n_bins=10)
    return {
        "nll": round(compute_nll_ordinal(P, yt), 4),
        "rps": round(compute_rps(P, yt), 4),
        "brier": round(compute_brier(P, yt), 4),
        "ece": round(ece, 4),
        "qwk": round(compute_qwk(yt, yp, num_classes=num_classes), 4),
        "acc": round(float(np.mean(yp == yt)), 4),
        "mae": round(float(np.mean(np.abs(yp - yt))), 4),
    }


def run_tabular_ordinal_baselines(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    num_classes: int = 5,
    seed: int = 42,
) -> dict[str, tuple[dict[str, float], np.ndarray]]:
    """Train Logistic, Random Forest, XGBoost, LightGBM, and CatBoost baselines in a torch-free worker."""
    import json
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    worker = Path(__file__).parent / "_tree_worker.py"
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "in.npz"
        out_npz = Path(td) / "out.npz"
        meta_json = Path(td) / "meta.json"
        np.savez(in_npz, X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, num_classes=num_classes, seed=seed)
        subprocess.run([sys.executable, str(worker), "ordinal", str(in_npz), str(out_npz), str(meta_json)], check=True)
        probs_data = np.load(out_npz)
        names = json.loads(meta_json.read_text(encoding="utf-8"))["models"]
        results: dict[str, tuple[dict[str, float], np.ndarray]] = {}
        for name in names:
            probs = probs_data[name]
            results[name] = (evaluate_ordinal_probs(probs, y_te, num_classes=num_classes), probs)
    return results


def run_tabular_count_baselines(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    m_trials: int = 7,
    seed: int = 42,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    return_per_sample: bool = False,
) -> dict[str, dict[str, float]] | tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Train RF, XGBoost, LightGBM, and CatBoost regressors in a torch-free worker for count target 0..m.

    When X_va and y_va are supplied, Beta-Binomial dispersion phi is fit on the held-out
    validation split via exact NLL minimization rather than in-sample training residuals.
    """
    import json
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    worker = Path(__file__).parent / "_tree_worker.py"
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "in.npz"
        out_npz = Path(td) / "out.npz"
        meta_json = Path(td) / "meta.json"
        payload = dict(X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, m_trials=m_trials, seed=seed)
        if X_va is not None and y_va is not None:
            payload["X_va"] = X_va
            payload["y_va"] = y_va
        np.savez(in_npz, **payload)
        subprocess.run([sys.executable, str(worker), "count", str(in_npz), str(out_npz), str(meta_json)], check=True)
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if return_per_sample:
            arrs = dict(np.load(out_npz))
            return meta, arrs
        return meta


class CompactLeafCNN(nn.Module):
    """Compact ResNet-style 2D ConvNet for fast CPU leaf-lesion encoding (drop-in for timm on GPU)."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Linear(64, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x.float()))


class StandaloneOrdinalNet(nn.Module):
    """Single-modality baseline (image-only CNN or text-only MLP) with CumulativeLinkHead."""

    def __init__(self, encoder: nn.Module, latent_dim: int, num_classes: int = 5):
        super().__init__()
        from ssdr import CumulativeLinkHead

        self.encoder = encoder
        self.linear = nn.Linear(latent_dim, 1)
        self.head = CumulativeLinkHead(num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.encoder(x))


def train_single_modality_baseline(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    modality: str,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[dict[str, float], np.ndarray]:
    """Train image-only CNN or text-only NLP encoder baseline."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if modality == "image":
        enc = CompactLeafCNN(latent_dim=48)
        net = StandaloneOrdinalNet(enc, latent_dim=48, num_classes=5).to(device)
    elif modality == "text":
        enc = build_tabular_mlp(in_dim=x_tr.shape[1], hidden_dims=(64, 32), latent_dim=32, dropout=0.1)
        net = StandaloneOrdinalNet(enc, latent_dim=32, num_classes=5).to(device)
    else:
        raise ValueError(f"Unsupported modality: {modality}")

    tr_loader = DataLoader(TensorDataset(torch.tensor(x_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    best_val = float("inf")
    best_state = None
    xv = torch.tensor(x_va, dtype=torch.float32, device=device)
    yv = torch.tensor(y_va, dtype=torch.long, device=device)

    for _ in range(epochs):
        net.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = net.head.nll(net(xb), yb)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(net.head.nll(net(xv), yv).item())
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        probs = net.head.predict_probs(net(torch.tensor(x_te, dtype=torch.float32, device=device))).cpu().numpy()
    return evaluate_ordinal_probs(probs, y_te), probs


def train_structured_gam_ssdr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    penalty_tensor: torch.Tensor,
    dist_family: str = "cumulative_link",
    total_trials_tr: np.ndarray | None = None,
    total_trials_va: np.ndarray | None = None,
    total_trials_te: np.ndarray | None = None,
    epochs: int = 80,
    lr: float = 0.04,
    seed: int = 42,
) -> dict[str, Any]:
    """Train structured-only GAM/SSDR (linear + B-splines + Cyclic DOY + TPS, no deep branch)."""
    from ssdr import BetaBinomialHead, CumulativeLinkHead, StructuredAdditivePredictor

    torch.manual_seed(seed)
    np.random.seed(seed)
    head = CumulativeLinkHead(num_classes=5) if dist_family == "cumulative_link" else BetaBinomialHead()
    pred = StructuredAdditivePredictor(X_tr.shape[1], head.num_params, penalty_matrix=penalty_tensor, lambda_scale=1.0)
    opt = torch.optim.AdamW(list(pred.parameters()) + list(head.parameters()), lr=lr, weight_decay=0.0)

    xt = torch.tensor(X_tr, dtype=torch.float32)
    xv = torch.tensor(X_va, dtype=torch.float32)
    xe = torch.tensor(X_te, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    yv = torch.tensor(y_va, dtype=torch.long)
    mt = torch.tensor(total_trials_tr, dtype=torch.float32) if total_trials_tr is not None else None
    mv = torch.tensor(total_trials_va, dtype=torch.float32) if total_trials_va is not None else None
    me = torch.tensor(total_trials_te, dtype=torch.float32) if total_trials_te is not None else None

    best_vl, best_state = float("inf"), None
    for _ in range(epochs):
        opt.zero_grad()
        eta = pred(xt)
        nll = head.nll(eta, yt, mt) if dist_family == "beta_binomial" else head.nll(eta, yt)
        loss = nll + pred.penalty_loss(n_train=len(X_tr))
        loss.backward()
        opt.step()

        with torch.no_grad():
            ev = pred(xv)
            vl = float((head.nll(ev, yv, mv) if dist_family == "beta_binomial" else head.nll(ev, yv)).item())
        if vl < best_vl:
            best_vl = vl
            best_state = {
                "pred": {k: v.clone() for k, v in pred.state_dict().items()},
                "head": {k: v.clone() for k, v in head.state_dict().items()},
            }

    pred.load_state_dict(best_state["pred"])
    head.load_state_dict(best_state["head"])
    with torch.no_grad():
        va_eta = pred(xv)
        te_eta = pred(xe)

    if dist_family == "cumulative_link":
        raw_probs = head.predict_probs(te_eta).detach().numpy()
        raw_metrics = evaluate_ordinal_probs(raw_probs, y_te)
        scaler = TemperatureScaler(1.0)
        t_opt = scaler.fit(head, va_eta, yv)
        cal_probs = head.predict_probs(scaler(te_eta)).detach().numpy()
        cal_metrics = evaluate_ordinal_probs(cal_probs, y_te)
        return {
            "model": pred,
            "head": head,
            "raw_metrics": raw_metrics,
            "cal_metrics": cal_metrics,
            "temperature": round(t_opt, 4),
            "probs": cal_probs,
            "probs_raw": raw_probs,
            "te_eta": te_eta.detach().numpy(),
        }
    else:
        stats = head.summary_stats(te_eta, total_trials=me)
        mu = stats["mu"].detach().numpy()
        phi = stats["phi"].detach().numpy()
        mean_cnt = stats["mean"].detach().numpy()
        nll = float(head.nll(te_eta, torch.tensor(y_te, dtype=torch.float32), me).item())
        crps = compute_crps_beta_binomial(mu, phi, total_trials_te, y_te)
        return {
            "model": pred,
            "head": head,
            "metrics": {
                "nll": round(nll, 4),
                "crps": round(crps, 4),
                "mae": round(float(np.mean(np.abs(mean_cnt - y_te))), 4),
                "rmse": round(float(np.sqrt(np.mean((mean_cnt - y_te) ** 2))), 4),
            },
            "mean": mean_cnt,
            "variance": stats["variance"].detach().numpy(),
            "mu": mu,
            "phi": phi,
        }


def train_multimodal_ssdr_member(
    X_tr: np.ndarray,
    img_tr: np.ndarray | None,
    txt_tr: np.ndarray | None,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    img_va: np.ndarray | None,
    txt_va: np.ndarray | None,
    y_va: np.ndarray,
    penalty_tensor: torch.Tensor,
    ortho_mode: str = "pho",
    mm_pho_mode: str | None = None,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[MultimodalSSDR, dict[str, Any]]:
    """Train one MultimodalSSDR member using any combination of (image, text) + structured splines."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    img_enc = CompactLeafCNN(latent_dim=48) if img_tr is not None else None
    txt_enc = build_tabular_mlp(in_dim=txt_tr.shape[1], hidden_dims=(64, 32), latent_dim=32, dropout=0.1) if txt_tr is not None else None
    latent_dim = (48 if img_tr is not None else 0) + (32 if txt_tr is not None else 0)

    model = MultimodalSSDR(
        n_struct_features=X_tr.shape[1],
        unstruct_latent_dim=latent_dim,
        dist_family="cumulative_link",
        num_ordinal_classes=5,
        ortho_mode=ortho_mode,
        penalty_matrix=penalty_tensor,
        lambda_scale=1.0,
        image_encoder=img_enc,
        text_encoder=txt_enc,
    ).to(device)

    tensors_tr = [torch.tensor(X_tr, dtype=torch.float32)]
    if img_tr is not None:
        tensors_tr.append(torch.tensor(img_tr, dtype=torch.float32))
    if txt_tr is not None:
        tensors_tr.append(torch.tensor(txt_tr, dtype=torch.float32))
    tensors_tr.append(torch.tensor(y_tr, dtype=torch.long))

    ds_tr = TensorDataset(*tensors_tr)
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    tr_eval_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def unpack(batch_tup):
        i = 0
        xb = batch_tup[i].to(device); i += 1
        ib = batch_tup[i].to(device) if img_tr is not None else None; i += (1 if img_tr is not None else 0)
        tb = batch_tup[i].to(device) if txt_tr is not None else None; i += (1 if txt_tr is not None else 0)
        yb = batch_tup[i].to(device)
        return xb, ib, tb, yb

    xv = torch.tensor(X_va, dtype=torch.float32, device=device)
    iv = torch.tensor(img_va, dtype=torch.float32, device=device) if img_va is not None else None
    tv = torch.tensor(txt_va, dtype=torch.float32, device=device) if txt_va is not None else None
    yv = torch.tensor(y_va, dtype=torch.long, device=device)

    best_vl, best_state = float("inf"), None
    hist = {"train_loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        tl = []
        for bt in tr_loader:
            xb, ib, tb, yb = unpack(bt)
            opt.zero_grad()
            out = model(xb, image=ib, text_emb=tb)
            loss = model.compute_loss(out, yb, n_train=len(X_tr))
            loss.backward()
            opt.step()
            tl.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            vo = model(xv, image=iv, text_emb=tv)
            vl = float(model.compute_loss(vo, yv, n_train=len(X_tr)).item())
        hist["train_loss"].append(float(np.mean(tl)))
        hist["val_loss"].append(vl)
        if vl < best_vl:
            best_vl = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    ortho_res = None
    if ortho_mode in ("pho", "pho_phogam"):
        pho_batches = []
        for bt in tr_eval_loader:
            xb, ib, tb, _ = unpack(bt)
            d = {"x_struct": xb}
            if ib is not None:
                d["image"] = ib
            if tb is not None:
                d["text_emb"] = tb
            pho_batches.append(d)

        if mm_pho_mode in ("parallel", "hierarchical"):
            model.fit_multimodal_pho(pho_batches, mode=mm_pho_mode)
        else:
            model.fit_pho(pho_batches)

        # Measure exact training orthogonality residual max |X_aug^T eta_unstr|
        x_list, u_list = [], []
        with torch.no_grad():
            for bt in tr_eval_loader:
                xb, ib, tb, _ = unpack(bt)
                x_list.append(model._augment_design(xb).cpu())
                u_list.append(model(xb, image=ib, text_emb=tb)["eta_unstr"].cpu())
        ortho_res = float((torch.cat(x_list).T @ torch.cat(u_list)).abs().max().item())

    return model, {"history": hist, "best_val_loss": round(best_vl, 4), "pho_residual": ortho_res}
