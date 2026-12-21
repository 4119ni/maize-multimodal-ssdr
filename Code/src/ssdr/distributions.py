"""Distributional output heads and proper scoring rules for maize disease severity (forced float32)."""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, gammaln
import torch
import torch.nn as nn
import torch.nn.functional as F


def _disable_autocast_ctx(device_type: str):
    if device_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return torch.amp.autocast(device_type="cuda", enabled=False)


class CumulativeLinkHead(nn.Module):
    """Proportional-odds cumulative link head for ordinal severity grades 0..C-1."""

    def __init__(self, num_classes: int = 5, eps: float = 1e-6):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        self.num_classes = num_classes
        self.eps = eps
        self.cutpoint_0 = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.raw_deltas = nn.Parameter(torch.zeros(num_classes - 2, dtype=torch.float32))

    @property
    def num_params(self) -> int:
        return 1  # single location predictor eta

    def cutpoints(self) -> torch.Tensor:
        if self.num_classes == 2:
            return self.cutpoint_0.unsqueeze(0)
        deltas = F.softplus(self.raw_deltas.float()) + 1e-4
        return torch.cat(
            [self.cutpoint_0.float().unsqueeze(0), self.cutpoint_0.float() + torch.cumsum(deltas, dim=0)]
        )

    def predict_probs(self, eta: torch.Tensor) -> torch.Tensor:
        with _disable_autocast_ctx(eta.device.type):
            eta32 = eta.float().reshape(-1, 1)
            taus = self.cutpoints().to(eta32.device).unsqueeze(0)  # (1, C-1)
            cdf = torch.sigmoid(taus - eta32)  # (B, C-1)
            zeros = torch.zeros((eta32.shape[0], 1), device=eta32.device, dtype=torch.float32)
            ones = torch.ones((eta32.shape[0], 1), device=eta32.device, dtype=torch.float32)
            cdf_full = torch.cat([zeros, cdf, ones], dim=1)
            probs = (cdf_full[:, 1:] - cdf_full[:, :-1]).clamp_min(self.eps)
            return probs / probs.sum(dim=1, keepdim=True)

    def log_probs(self, eta: torch.Tensor) -> torch.Tensor:
        probs = self.predict_probs(eta)
        return torch.log(probs.clamp_min(self.eps))

    def nll(self, eta: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with _disable_autocast_ctx(eta.device.type):
            log_p = self.log_probs(eta)
            idx = target.long().reshape(-1, 1)
            return -log_p.gather(1, idx).squeeze(1).mean()

    def summary_stats(self, eta: torch.Tensor) -> dict[str, torch.Tensor]:
        with _disable_autocast_ctx(eta.device.type):
            probs = self.predict_probs(eta)
            grades = torch.arange(self.num_classes, device=probs.device, dtype=torch.float32)
            mean = (probs * grades).sum(dim=1)
            var = (probs * (grades.unsqueeze(0) - mean.unsqueeze(1)).pow(2)).sum(dim=1)
            entropy = -(probs * torch.log(probs.clamp_min(self.eps))).sum(dim=1)
            return {"probs": probs, "mean": mean, "variance": var, "entropy": entropy}

    @torch.no_grad()
    def sample(self, eta: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        probs = self.predict_probs(eta)
        return torch.multinomial(probs, num_samples=n_samples, replacement=True)


class ZOIBHead(nn.Module):
    """Zero-One-Inflated Beta head for continuous proportions y in [0, 1].

    Predicts 4 unconstrained predictors [eta_mu, eta_phi, eta_alpha, eta_gamma]:
      mu    = sigmoid(eta_mu)          in (0, 1)  (Beta mean)
      phi   = softplus(eta_phi) + 1e-3 > 0        (Beta precision, clipped safely)
      alpha = sigmoid(eta_alpha)       in (0, 1)  P(Y in {0, 1})
      gamma = sigmoid(eta_gamma)       in (0, 1)  P(Y = 1 | Y in {0, 1})
    """

    def __init__(self, eps: float = 1e-6, phi_clip: tuple[float, float] = (-6.0, 500.0)):
        super().__init__()
        self.eps = eps
        self.phi_clip = phi_clip

    @property
    def num_params(self) -> int:
        return 4

    def params(self, etas: torch.Tensor) -> dict[str, torch.Tensor]:
        with _disable_autocast_ctx(etas.device.type):
            e = etas.float()
            mu = torch.sigmoid(e[:, 0]).clamp(self.eps, 1.0 - self.eps)
            phi = F.softplus(e[:, 1].clamp(self.phi_clip[0], self.phi_clip[1])) + 1e-3
            alpha = torch.sigmoid(e[:, 2]).clamp(self.eps, 1.0 - self.eps)
            gamma = torch.sigmoid(e[:, 3]).clamp(self.eps, 1.0 - self.eps)
            return {"mu": mu, "phi": phi, "alpha": alpha, "gamma": gamma}

    def nll(self, etas: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with _disable_autocast_ctx(etas.device.type):
            p = self.params(etas)
            y = target.float().reshape(-1)
            mu, phi, alpha, gamma = p["mu"], p["phi"], p["alpha"], p["gamma"]

            is_zero = y <= self.eps
            is_one = y >= (1.0 - self.eps)

            y_safe = y.clamp(self.eps, 1.0 - self.eps)
            a = (mu * phi).clamp_min(1e-3)
            b = ((1.0 - mu) * phi).clamp_min(1e-3)

            log_beta_pdf = (
                torch.lgamma(a + b)
                - torch.lgamma(a)
                - torch.lgamma(b)
                + (a - 1.0) * torch.log(y_safe)
                + (b - 1.0) * torch.log(1.0 - y_safe)
            )
            log_p_zero = torch.log(alpha) + torch.log(1.0 - gamma)
            log_p_one = torch.log(alpha) + torch.log(gamma)
            log_p_open = torch.log(1.0 - alpha) + log_beta_pdf

            log_p = torch.where(is_zero, log_p_zero, torch.where(is_one, log_p_one, log_p_open))
            return -log_p.mean()

    def summary_stats(self, etas: torch.Tensor) -> dict[str, torch.Tensor]:
        with _disable_autocast_ctx(etas.device.type):
            p = self.params(etas)
            mu, phi, alpha, gamma = p["mu"], p["phi"], p["alpha"], p["gamma"]
            mean = alpha * gamma + (1.0 - alpha) * mu
            var_beta = mu * (1.0 - mu) / (phi + 1.0)
            second_moment = alpha * gamma + (1.0 - alpha) * (var_beta + mu.pow(2))
            var = (second_moment - mean.pow(2)).clamp_min(0.0)
            return {"mean": mean, "variance": var, **p}

    @torch.no_grad()
    def sample(self, etas: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        p = self.params(etas)
        B = etas.shape[0]
        device = etas.device
        mu = p["mu"].unsqueeze(1).expand(B, n_samples)
        phi = p["phi"].unsqueeze(1).expand(B, n_samples)
        alpha = p["alpha"].unsqueeze(1).expand(B, n_samples)
        gamma = p["gamma"].unsqueeze(1).expand(B, n_samples)

        is_boundary = torch.rand((B, n_samples), device=device) < alpha
        is_one = torch.rand((B, n_samples), device=device) < gamma
        a = (mu * phi).clamp_min(1e-3)
        b = ((1.0 - mu) * phi).clamp_min(1e-3)
        beta_draws = torch.distributions.Beta(a, b).sample()
        boundary_draws = is_one.float()
        return torch.where(is_boundary, boundary_draws, beta_draws)


class BetaBinomialHead(nn.Module):
    """Beta-Binomial head for overdispersed infected leaf/lesion counts y in {0..m}."""

    def __init__(self, eps: float = 1e-6, phi_clip: tuple[float, float] = (-6.0, 500.0)):
        super().__init__()
        self.eps = eps
        self.phi_clip = phi_clip

    @property
    def num_params(self) -> int:
        return 2

    def params(self, etas: torch.Tensor) -> dict[str, torch.Tensor]:
        with _disable_autocast_ctx(etas.device.type):
            e = etas.float()
            mu = torch.sigmoid(e[:, 0]).clamp(self.eps, 1.0 - self.eps)
            phi = F.softplus(e[:, 1].clamp(self.phi_clip[0], self.phi_clip[1])) + 1e-3
            return {"mu": mu, "phi": phi}

    def nll(
        self,
        etas: torch.Tensor,
        target: torch.Tensor,
        total_trials: torch.Tensor,
    ) -> torch.Tensor:
        with _disable_autocast_ctx(etas.device.type):
            p = self.params(etas)
            y = target.float().reshape(-1)
            m = total_trials.float().reshape(-1)
            a = (p["mu"] * p["phi"]).clamp_min(1e-3)
            b = ((1.0 - p["mu"]) * p["phi"]).clamp_min(1e-3)

            log_comb = torch.lgamma(m + 1.0) - torch.lgamma(y + 1.0) - torch.lgamma(m - y + 1.0)
            log_b_num = torch.lgamma(y + a) + torch.lgamma(m - y + b) - torch.lgamma(m + a + b)
            log_b_den = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            return -(log_comb + log_b_num - log_b_den).mean()

    def summary_stats(
        self,
        etas: torch.Tensor,
        total_trials: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with _disable_autocast_ctx(etas.device.type):
            p = self.params(etas)
            mu, phi = p["mu"], p["phi"]
            if total_trials is None:
                # Return per-trial proportion mean/variance when m is omitted
                var_prop = mu * (1.0 - mu) / (phi + 1.0)
                return {"mean": mu, "variance": var_prop, **p}
            m = total_trials.float().reshape(-1).to(mu.device)
            mean = m * mu
            var = m * mu * (1.0 - mu) * (m + phi) / (1.0 + phi)
            return {"mean": mean, "variance": var.clamp_min(0.0), **p}

    @torch.no_grad()
    def sample(
        self,
        etas: torch.Tensor,
        total_trials: torch.Tensor,
        n_samples: int = 1,
    ) -> torch.Tensor:
        p = self.params(etas)
        B = etas.shape[0]
        m = total_trials.float().reshape(B, 1).to(etas.device).expand(B, n_samples)
        a = (p["mu"].unsqueeze(1) * p["phi"].unsqueeze(1)).clamp_min(1e-3).expand(B, n_samples)
        b = ((1.0 - p["mu"].unsqueeze(1)) * p["phi"].unsqueeze(1)).clamp_min(1e-3).expand(B, n_samples)
        probs = torch.distributions.Beta(a, b).sample().clamp(self.eps, 1.0 - self.eps)
        return torch.distributions.Binomial(total_count=m, probs=probs).sample()


# --- Proper Scoring Rules & Evaluation Metrics (NumPy) ---


def compute_nll_ordinal(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    """Mean Negative Log-Likelihood for categorical/ordinal probability predictions."""
    P = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=int)
    p_y = np.clip(P[np.arange(len(yt)), yt], eps, 1.0)
    return float(-np.mean(np.log(p_y)))


def compute_rps(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Ranked Probability Score (strictly proper scoring rule for ordinal targets)."""
    P = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=int)
    n_classes = P.shape[1]
    cdf_pred = np.cumsum(P[:, :-1], axis=1)
    grades = np.arange(n_classes - 1)[None, :]
    cdf_true = (yt[:, None] <= grades).astype(np.float64)
    return float(np.mean(np.sum((cdf_pred - cdf_true) ** 2, axis=1)))


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Multiclass Brier score (strictly proper scoring rule)."""
    P = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=int)
    one_hot = np.zeros_like(P)
    one_hot[np.arange(len(yt)), yt] = 1.0
    return float(np.mean(np.sum((P - one_hot) ** 2, axis=1)))


def compute_crps_empirical(samples: np.ndarray, y_true: np.ndarray) -> float:
    """Exact empirical CRPS from predictive samples of shape (N, S)."""
    S = np.sort(np.asarray(samples, dtype=np.float64), axis=1)
    yt = np.asarray(y_true, dtype=np.float64)[:, None]
    n_s = S.shape[1]
    term1 = np.mean(np.abs(S - yt), axis=1)
    # Exact O(S log S) formula for 0.5 * E|X - X'|
    weights = (2.0 * np.arange(1, n_s + 1, dtype=np.float64) - n_s - 1.0)
    term2 = np.sum(weights[None, :] * S, axis=1) / float(n_s * n_s)
    return float(np.mean(term1 - term2))


def compute_crps_zoib(
    mu: np.ndarray,
    phi: np.ndarray,
    alpha: np.ndarray,
    gamma: np.ndarray,
    y_true: np.ndarray,
    n_grid: int = 256,
) -> float:
    """Numerical CRPS for ZOIB predictions via trapezoidal quadrature over [0, 1]."""
    mu_a = np.asarray(mu, dtype=np.float64)[:, None]
    phi_a = np.asarray(phi, dtype=np.float64)[:, None]
    alpha_a = np.asarray(alpha, dtype=np.float64)[:, None]
    gamma_a = np.asarray(gamma, dtype=np.float64)[:, None]
    yt = np.asarray(y_true, dtype=np.float64)[:, None]

    grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)[None, :]
    a = np.maximum(mu_a * phi_a, 1e-3)
    b = np.maximum((1.0 - mu_a) * phi_a, 1e-3)

    # Interior CDF on (0, 1); atoms at 0 and 1 yield exact step boundaries F(0)=alpha*(1-gamma), F(1)=1
    beta_cdf = betainc(a, b, np.clip(grid, 0.0, 1.0))
    cdf = alpha_a * (1.0 - gamma_a) + (1.0 - alpha_a) * beta_cdf
    cdf[:, -1] = 1.0
    indicator = (grid >= yt).astype(np.float64)
    integrand = (cdf - indicator) ** 2
    # np.trapezoid in NumPy 2.x, fallback to np.trapz in NumPy 1.x
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(np.mean(trapz_fn(integrand, grid, axis=1)))


def compute_crps_beta_binomial(
    mu: np.ndarray,
    phi: np.ndarray,
    total_trials: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Exact discrete CRPS for Beta-Binomial predictions over counts 0..m."""
    mu_a = np.asarray(mu, dtype=np.float64)
    phi_a = np.asarray(phi, dtype=np.float64)
    m_a = np.asarray(total_trials, dtype=int)
    yt = np.asarray(y_true, dtype=int)

    scores = []
    for mu_i, phi_i, m_i, y_i in zip(mu_a, phi_a, m_a, yt):
        ks = np.arange(m_i + 1, dtype=np.float64)
        a = max(mu_i * phi_i, 1e-3)
        b = max((1.0 - mu_i) * phi_i, 1e-3)
        log_comb = gammaln(m_i + 1.0) - gammaln(ks + 1.0) - gammaln(m_i - ks + 1.0)
        log_num = gammaln(ks + a) + gammaln(m_i - ks + b) - gammaln(m_i + a + b)
        log_den = gammaln(a) + gammaln(b) - gammaln(a + b)
        pmf = np.exp(log_comb + log_num - log_den)
        pmf /= pmf.sum()
        cdf = np.cumsum(pmf)
        indicator = (ks >= y_i).astype(np.float64)
        scores.append(np.sum((cdf - indicator) ** 2))
    return float(np.mean(scores))


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Top-label Expected Calibration Error (ECE) and reliability bin statistics."""
    P = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=int)
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    acc = (pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = float(len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if np.any(mask):
            b_acc = float(acc[mask].mean())
            b_conf = float(conf[mask].mean())
            b_cnt = int(mask.sum())
            ece += (b_cnt / n) * abs(b_acc - b_conf)
            bins.append({"lo": float(lo), "hi": float(hi), "count": b_cnt, "accuracy": b_acc, "confidence": b_conf})
    return float(ece), bins


def compute_interval_coverage(
    lower: np.ndarray,
    upper: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Empirical prediction interval coverage rate and mean interval width."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    covered = (yt >= lo) & (yt <= hi)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(hi - lo)),
    }


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    """Quadratic Weighted Kappa for ordinal severity evaluation."""
    yt = np.clip(np.asarray(y_true, dtype=int), 0, num_classes - 1)
    yp = np.clip(np.asarray(y_pred, dtype=int), 0, num_classes - 1)
    O = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(yt, yp):
        O[t, p] += 1.0
    n = O.sum()
    if n == 0:
        return 0.0
    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p) / n
    idx = np.arange(num_classes, dtype=np.float64)
    W = ((idx[:, None] - idx[None, :]) ** 2) / ((num_classes - 1) ** 2)
    denom = (W * E).sum()
    return float(1.0 - (W * O).sum() / denom) if denom > 0 else 0.0
