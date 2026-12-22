"""Clean torch-free worker executing sklearn/XGBoost/LightGBM/CatBoost baselines (avoids macOS libomp clash)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor


def _align_proba(model, X: np.ndarray, num_classes: int = 5) -> np.ndarray:
    raw = model.predict_proba(X)
    out = np.full((len(X), num_classes), 1e-6, dtype=np.float64)
    for col_idx, cls in enumerate(model.classes_):
        out[:, int(cls)] = np.clip(raw[:, col_idx], 1e-6, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def _fit_bb_phi_mle(mu_hat: np.ndarray, y_true: np.ndarray, m_trials: int) -> float:
    """Fit global Beta-Binomial precision phi on held-out validation predictions via exact NLL."""
    mu_a = np.clip(np.asarray(mu_hat, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    y_a = np.asarray(y_true, dtype=np.float64)
    m_f = float(m_trials)
    log_comb = gammaln(m_f + 1.0) - gammaln(y_a + 1.0) - gammaln(m_f - y_a + 1.0)

    def nll(log_phi: float) -> float:
        phi = float(np.exp(log_phi))
        a = np.maximum(mu_a * phi, 1e-3)
        b = np.maximum((1.0 - mu_a) * phi, 1e-3)
        log_num = gammaln(y_a + a) + gammaln(m_f - y_a + b) - gammaln(m_f + a + b)
        log_den = gammaln(a) + gammaln(b) - gammaln(a + b)
        return float(-np.mean(log_comb + log_num - log_den))

    res = minimize_scalar(nll, bounds=(-2.5, 6.0), method="bounded")
    return float(np.exp(res.x))


def _bb_nll_and_crps_per_sample(mu: np.ndarray, phi: float, m_trials: int, y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ks = np.arange(int(m_trials) + 1, dtype=np.float64)
    m_f = float(m_trials)
    log_comb = gammaln(m_f + 1.0) - gammaln(ks + 1.0) - gammaln(m_f - ks + 1.0)
    crps_list = np.empty(len(y_arr), dtype=np.float64)
    nll_list = np.empty(len(y_arr), dtype=np.float64)
    for idx, (mu_i, y_i) in enumerate(zip(mu, y_arr)):
        a = max(float(mu_i) * phi, 1e-3)
        b = max((1.0 - float(mu_i)) * phi, 1e-3)
        log_num = gammaln(ks + a) + gammaln(m_f - ks + b) - gammaln(m_f + a + b)
        log_den = gammaln(a) + gammaln(b) - gammaln(a + b)
        log_pmf = log_comb + log_num - log_den
        pmf = np.exp(log_pmf)
        pmf /= pmf.sum()
        cdf = np.cumsum(pmf)
        crps_list[idx] = np.sum((cdf - (ks >= y_i).astype(np.float64)) ** 2)
        nll_list[idx] = -np.log(max(pmf[int(y_i)], 1e-12))
    return nll_list, crps_list


def _crps_bb(mu, phi, m_arr, y_arr) -> float:
    scores = []
    for mu_i, phi_i, m_i, y_i in zip(mu, phi, m_arr, y_arr):
        ks = np.arange(int(m_i) + 1, dtype=np.float64)
        a = max(float(mu_i) * float(phi_i), 1e-3)
        b = max((1.0 - float(mu_i)) * float(phi_i), 1e-3)
        log_comb = gammaln(m_i + 1.0) - gammaln(ks + 1.0) - gammaln(m_i - ks + 1.0)
        log_num = gammaln(ks + a) + gammaln(m_i - ks + b) - gammaln(m_i + a + b)
        log_den = gammaln(a) + gammaln(b) - gammaln(a + b)
        pmf = np.exp(log_comb + log_num - log_den)
        pmf /= pmf.sum()
        cdf = np.cumsum(pmf)
        scores.append(np.sum((cdf - (ks >= y_i).astype(np.float64)) ** 2))
    return float(np.mean(scores))


def main() -> None:
    mode = sys.argv[1]
    in_npz = Path(sys.argv[2])
    out_npz = Path(sys.argv[3])
    meta_json = Path(sys.argv[4])

    d = np.load(in_npz)
    X_tr, y_tr, X_te, y_te = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]
    seed = int(d["seed"])

    if mode == "ordinal":
        num_classes = int(d["num_classes"])
        models = {
            "LogisticRegression": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, C=1.0, random_state=seed),
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=250, max_depth=12, min_samples_leaf=3, random_state=seed, n_jobs=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.85, objective="multi:softprob", num_class=num_classes,
                eval_metric="mlogloss", random_state=seed, n_jobs=4, verbosity=0,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=250, max_depth=6, num_leaves=31, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, objective="multiclass",
                num_class=num_classes, random_state=seed, n_jobs=4, verbose=-1,
            ),
            "CatBoost": CatBoostClassifier(
                iterations=250, depth=6, learning_rate=0.06, loss_function="MultiClass",
                random_seed=seed, verbose=0, thread_count=4,
            ),
        }
        probs_dict = {}
        for name, clf in models.items():
            clf.fit(X_tr, y_tr)
            probs_dict[name] = _align_proba(clf, X_te, num_classes=num_classes)
        np.savez(out_npz, **probs_dict)
        meta_json.write_text(json.dumps({"models": list(probs_dict.keys())}), encoding="utf-8")
    elif mode == "count":
        m_trials = int(d["m_trials"])
        models = {
            "RandomForest": RandomForestRegressor(
                n_estimators=250, max_depth=12, min_samples_leaf=3, random_state=seed, n_jobs=-1
            ),
            "XGBoost": XGBRegressor(
                n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.85, random_state=seed, n_jobs=4, verbosity=0,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=250, max_depth=6, num_leaves=31, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, random_state=seed, n_jobs=4, verbose=-1,
            ),
            "CatBoost": CatBoostRegressor(
                iterations=250, depth=6, learning_rate=0.06,
                random_seed=seed, verbose=0, thread_count=4,
            ),
        }
        has_val = "X_va" in d and "y_va" in d
        X_va = d["X_va"] if has_val else None
        y_va = d["y_va"] if has_val else None
        out = {}
        preds_dict = {}
        for name, reg in models.items():
            reg.fit(X_tr, y_tr)
            pred = np.clip(reg.predict(X_te), 0.0, float(m_trials))
            mae = float(np.mean(np.abs(pred - y_te)))
            rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
            mu_hat = np.clip(pred / float(m_trials), 1e-4, 1.0 - 1e-4)
            if has_val and X_va is not None and y_va is not None:
                pred_va = np.clip(reg.predict(X_va), 0.0, float(m_trials))
                mu_va = np.clip(pred_va / float(m_trials), 1e-4, 1.0 - 1e-4)
                phi_opt = _fit_bb_phi_mle(mu_va, y_va, m_trials)
                nll_arr, crps_arr = _bb_nll_and_crps_per_sample(mu_hat, phi_opt, m_trials, y_te)
                out[name] = {
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "crps_bb_approx": round(float(np.mean(crps_arr)), 4),
                    "nll": round(float(np.mean(nll_arr)), 4),
                    "phi_val_mle": round(phi_opt, 4),
                }
                preds_dict[f"{name}_pred"] = pred
                preds_dict[f"{name}_crps"] = crps_arr
                preds_dict[f"{name}_nll"] = nll_arr
            else:
                resid = y_tr - np.clip(reg.predict(X_tr), 0.0, float(m_trials))
                mu_tr = np.clip(reg.predict(X_tr) / float(m_trials), 1e-4, 1.0 - 1e-4)
                p_var = float(np.mean(mu_tr * (1.0 - mu_tr)))
                emp_var = float(np.var(resid) + 1e-3)
                phi_opt = max(1.0, (m_trials * p_var / emp_var) - 1.0)
                nll_arr, crps_arr = _bb_nll_and_crps_per_sample(mu_hat, phi_opt, m_trials, y_te)
                out[name] = {
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "crps_bb_approx": round(float(np.mean(crps_arr)), 4),
                    "nll": round(float(np.mean(nll_arr)), 4),
                    "phi_train_mom": round(phi_opt, 4),
                }
                preds_dict[f"{name}_pred"] = pred
                preds_dict[f"{name}_crps"] = crps_arr
                preds_dict[f"{name}_nll"] = nll_arr
        np.savez(out_npz, **preds_dict)
        meta_json.write_text(json.dumps(out), encoding="utf-8")
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
