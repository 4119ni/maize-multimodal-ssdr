"""SSDR Orthogonalization Cells: Safe float32 ONO and Post-Hoc PHO / PHOGAM."""

from __future__ import annotations

import warnings
import torch
import torch.nn as nn


def _disable_autocast_ctx(device_type: str):
    if device_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return torch.amp.autocast(device_type="cuda", enabled=False)


class OnlineOrthogonalizationCell(nn.Module):
    """Online Orthogonalization (ONO) cell per Rugamer, Kolb, & Klein (2024).

    Projects penultimate DNN activations U_hat into the orthogonal complement
    of col(X_structured): U_tilde = (I - Q_r Q_r^T) U_hat.

    Key engineering safeguards:
    1. Forced float32 precision even under fp16/bf16 AMP (CUDA and CPU autocast).
    2. Computes orthonormal basis Q_r via truncated SVD inside torch.no_grad(),
       preventing NaN backward gradients on rank-deficient mini-batches.
    3. Disabled automatically at eval() time so out-of-sample predictions never
       leak across test batches or depend on test batch size (Rugamer 2023 ICML).
    """

    def __init__(
        self,
        rtol: float = 1e-6,
        warn_on_collapse: bool = True,
        include_intercept: bool = False,
    ):
        super().__init__()
        self.rtol = rtol
        self.warn_on_collapse = warn_on_collapse
        self.include_intercept = include_intercept

    def forward(
        self,
        X_struct: torch.Tensor,
        U_hat: torch.Tensor,
        force_apply: bool = False,
    ) -> torch.Tensor:
        with _disable_autocast_ctx(X_struct.device.type):
            if (not self.training) and (not force_apply):
                return U_hat.float()

            X32 = X_struct.float()
            U32 = U_hat.float()
            if self.include_intercept:
                ones = torch.ones((X32.shape[0], 1), device=X32.device, dtype=torch.float32)
                X32 = torch.cat([ones, X32], dim=1)

            batch_size, p = X32.shape

            if batch_size <= p and self.warn_on_collapse:
                warnings.warn(
                    f"ONO batch_size ({batch_size}) <= structured basis cols ({p}); "
                    "projection collapses toward zero. Prefer larger batches or PHO.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            with torch.no_grad():
                u_svd, s_vals, _ = torch.linalg.svd(X32, full_matrices=False)
                max_s = s_vals.max().clamp_min(1e-12)
                rank = int((s_vals > (self.rtol * max_s)).sum().item())
                if rank == 0:
                    return U32
                Q_r = u_svd[:, :rank]

            # O(b * r * s) projection without materializing b x b matrix
            return U32 - Q_r @ (Q_r.T @ U32)


class PostHocOrthogonalizer:
    """Exact Mini-Batch Post-Hoc Orthogonalization (PHO / PHOGAM, Rugamer 2023 ICML).

    Accumulates H = sum_m X_m^T X_m and s = sum_m X_m^T zeta_m over the training set,
    then solves alpha = (H + penalty_matrix)^+ s so:
        beta_tilde = beta_hat + alpha
        eta_str(x*) = x* beta_tilde
        eta_unstr(x*, z*) = zeta(z*) - x* alpha
    Total prediction eta* is preserved exactly and is 100% independent of test batch size.
    Supports both single-parameter heads (n_params=1) and multi-parameter distributional heads
    (e.g., n_params=2 for Beta-Binomial, n_params=4 for ZOIB), with optional per-parameter
    3D penalty matrices of shape (K, P, P).
    """

    def __init__(self, n_struct: int, n_params: int = 1, ridge_eps: float = 1e-8):
        if n_struct < 1 or n_params < 1:
            raise ValueError("n_struct and n_params must be >= 1.")
        self.n_struct = n_struct
        self.n_params = n_params
        self.ridge_eps = ridge_eps
        self.H = torch.zeros((n_struct, n_struct), dtype=torch.float64)
        self.s = torch.zeros((n_struct, n_params), dtype=torch.float64)
        self.alpha_: torch.Tensor | None = None

    def reset(self) -> None:
        self.H.zero_()
        self.s.zero_()
        self.alpha_ = None

    @torch.no_grad()
    def update(self, X_batch: torch.Tensor, zeta_batch: torch.Tensor) -> None:
        X64 = X_batch.detach().cpu().to(torch.float64)
        if X64.ndim != 2 or X64.shape[1] != self.n_struct:
            raise ValueError(f"Expected X_batch of shape (B, {self.n_struct}), got {tuple(X64.shape)}.")

        z64 = zeta_batch.detach().cpu().to(torch.float64)
        if self.n_params == 1:
            if z64.ndim == 1:
                z64 = z64.unsqueeze(1)
            elif z64.shape != (X64.shape[0], 1):
                raise ValueError(
                    f"Expected zeta_batch of shape ({X64.shape[0]},) or ({X64.shape[0]}, 1), got {tuple(z64.shape)}."
                )
        else:
            if z64.shape != (X64.shape[0], self.n_params):
                raise ValueError(
                    f"Expected zeta_batch of shape ({X64.shape[0]}, {self.n_params}), got {tuple(z64.shape)}."
                )

        self.H += X64.T @ X64
        self.s += X64.T @ z64

    @torch.no_grad()
    def solve(self, penalty_matrix: torch.Tensor | None = None) -> torch.Tensor:
        if penalty_matrix is None:
            A_pinv = torch.linalg.pinv(self.H, rcond=self.ridge_eps)
            alpha64 = A_pinv @ self.s
        else:
            K = penalty_matrix.detach().cpu().to(torch.float64)
            if K.ndim == 2:
                if K.shape != (self.n_struct, self.n_struct):
                    raise ValueError(
                        f"Expected penalty_matrix ({self.n_struct}, {self.n_struct}), got {tuple(K.shape)}."
                    )
                A_pinv = torch.linalg.pinv(self.H + K, rcond=self.ridge_eps)
                alpha64 = A_pinv @ self.s
            elif K.ndim == 3:
                if K.shape != (self.n_params, self.n_struct, self.n_struct):
                    raise ValueError(
                        f"Expected 3D penalty_matrix ({self.n_params}, {self.n_struct}, {self.n_struct}), got {tuple(K.shape)}."
                    )
                cols = []
                for k in range(self.n_params):
                    A_pinv_k = torch.linalg.pinv(self.H + K[k], rcond=self.ridge_eps)
                    cols.append(A_pinv_k @ self.s[:, k : k + 1])
                alpha64 = torch.cat(cols, dim=1)
            else:
                raise ValueError(f"penalty_matrix must be 2D or 3D, got {K.ndim}D.")

        if self.n_params == 1:
            self.alpha_ = alpha64.to(torch.float32).reshape(-1)
        else:
            self.alpha_ = alpha64.to(torch.float32)
        return self.alpha_

    def decompose(
        self,
        X_new: torch.Tensor,
        beta_hat: torch.Tensor,
        zeta_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.alpha_ is None:
            raise RuntimeError("Call solve() before decompose().")
        alpha = self.alpha_.to(device=X_new.device, dtype=torch.float32)
        X32 = X_new.float()

        if self.n_params == 1:
            beta32 = beta_hat.float().reshape(-1)
            zeta32 = zeta_new.float().reshape(-1)
            shift = X32 @ alpha
            eta_str = X32 @ (beta32 + alpha)
            eta_unstr = zeta32 - shift
        else:
            beta32 = beta_hat.float().reshape(self.n_struct, self.n_params)
            zeta32 = zeta_new.float().reshape(X32.shape[0], self.n_params)
            shift = X32 @ alpha
            eta_str = X32 @ (beta32 + alpha)
            eta_unstr = zeta32 - shift

        eta_total = eta_str + eta_unstr
        return eta_total, eta_str, eta_unstr


class MultiModalityPHO:
    """Multi-Modality Post-Hoc Orthogonalization (Airbnb-to-Maize SSDR Replica).

    Extends PostHocOrthogonalizer (Rugamer 2023 ICML; Rugamer, Kolb, & Klein 2024)
    to decompose multiple unstructured modalities (e.g., 'image', 'text', 'tab_dnn'):
      - mode='parallel': orthogonalizes each modality predictor zeta_m independently
        against X_struct so every eta_m_perp is orthogonal to col(X_struct), while
        shifting sum_m (X_struct @ alpha_m) into eta_str (exact eta_total preserved).
      - mode='hierarchical': sequentially orthogonalizes modality m against X_struct
        AND all higher-priority orthogonalized modalities (e.g., image before text),
        isolating each modality's unique incremental signal without double-counting.
    """

    def __init__(
        self,
        n_struct: int,
        modality_names: tuple[str, ...] | list[str],
        n_params: int = 1,
        mode: str = "parallel",
        ridge_eps: float = 1e-8,
    ):
        if n_struct < 1 or n_params < 1:
            raise ValueError("n_struct and n_params must be >= 1.")
        if not modality_names:
            raise ValueError("modality_names must be non-empty.")
        if mode not in ("parallel", "hierarchical"):
            raise ValueError(f"mode must be 'parallel' or 'hierarchical', got '{mode}'.")
        self.n_struct = n_struct
        self.modality_names = tuple(modality_names)
        self.n_params = n_params
        self.mode = mode
        self.ridge_eps = ridge_eps

        self.H_struct = torch.zeros((n_struct, n_struct), dtype=torch.float64)
        self.s_mod: dict[str, torch.Tensor] = {
            m: torch.zeros((n_struct, n_params), dtype=torch.float64) for m in self.modality_names
        }
        # For hierarchical cross-modality orthogonalization (accumulated in float64)
        self._X_buf: list[torch.Tensor] = []
        self._Z_buf: dict[str, list[torch.Tensor]] = {m: [] for m in self.modality_names}

        self.alphas_: dict[str, torch.Tensor] = {}
        self.cross_gammas_: dict[tuple[str, str], torch.Tensor] = {}
        self.solved_: bool = False

    def reset(self) -> None:
        self.H_struct.zero_()
        for m in self.modality_names:
            self.s_mod[m].zero_()
            self._Z_buf[m].clear()
        self._X_buf.clear()
        self.alphas_.clear()
        self.cross_gammas_.clear()
        self.solved_ = False

    @torch.no_grad()
    def update(self, X_batch: torch.Tensor, zetas_by_modality: dict[str, torch.Tensor]) -> None:
        X64 = X_batch.detach().cpu().to(torch.float64)
        if X64.ndim != 2 or X64.shape[1] != self.n_struct:
            raise ValueError(f"Expected X_batch of shape (B, {self.n_struct}), got {tuple(X64.shape)}.")
        self.H_struct += X64.T @ X64
        if self.mode == "hierarchical":
            self._X_buf.append(X64)

        for m in self.modality_names:
            if m not in zetas_by_modality:
                raise KeyError(f"Missing modality '{m}' in zetas_by_modality.")
            z64 = zetas_by_modality[m].detach().cpu().to(torch.float64)
            if self.n_params == 1 and z64.ndim == 1:
                z64 = z64.unsqueeze(1)
            if z64.shape != (X64.shape[0], self.n_params):
                raise ValueError(
                    f"Modality '{m}' expected shape ({X64.shape[0]}, {self.n_params}), got {tuple(z64.shape)}."
                )
            self.s_mod[m] += X64.T @ z64
            if self.mode == "hierarchical":
                self._Z_buf[m].append(z64)

    @torch.no_grad()
    def solve(self, penalty_matrix: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if penalty_matrix is None:
            A_pinv = torch.linalg.pinv(self.H_struct, rcond=self.ridge_eps)
            for m in self.modality_names:
                a64 = A_pinv @ self.s_mod[m]
                self.alphas_[m] = a64.to(torch.float32)
        else:
            K = penalty_matrix.detach().cpu().to(torch.float64)
            if K.ndim == 2:
                A_pinv = torch.linalg.pinv(self.H_struct + K, rcond=self.ridge_eps)
                for m in self.modality_names:
                    self.alphas_[m] = (A_pinv @ self.s_mod[m]).to(torch.float32)
            elif K.ndim == 3:
                for m in self.modality_names:
                    cols = []
                    for k in range(self.n_params):
                        A_pinv_k = torch.linalg.pinv(self.H_struct + K[k], rcond=self.ridge_eps)
                        cols.append(A_pinv_k @ self.s_mod[m][:, k : k + 1])
                    self.alphas_[m] = torch.cat(cols, dim=1).to(torch.float32)
            else:
                raise ValueError(f"penalty_matrix must be 2D or 3D, got {K.ndim}D.")

        self.cross_gammas_.clear()
        if self.mode == "hierarchical" and len(self.modality_names) > 1:
            X_all = torch.cat(self._X_buf, dim=0)
            orth_prev: list[tuple[str, torch.Tensor]] = []
            for m in self.modality_names:
                z_all = torch.cat(self._Z_buf[m], dim=0)
                r_m = z_all - X_all @ self.alphas_[m].to(torch.float64)
                for prev_name, r_prev in orth_prev:
                    # Per-parameter scalar projection coefficient gamma_{prev -> m}
                    denom = (r_prev * r_prev).sum(dim=0).clamp_min(self.ridge_eps)
                    gamma = (r_prev * r_m).sum(dim=0) / denom  # (n_params,)
                    self.cross_gammas_[(prev_name, m)] = gamma.to(torch.float32)
                    r_m = r_m - r_prev * gamma.unsqueeze(0)
                orth_prev.append((m, r_m))

        self.solved_ = True
        return self.alphas_

    def decompose(
        self,
        X_new: torch.Tensor,
        eta_str_raw: torch.Tensor,
        zetas_new: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if not self.solved_:
            raise RuntimeError("Call solve() before decompose().")
        X32 = X_new.float()
        eta_str = eta_str_raw.float()
        if self.n_params == 1 and eta_str.ndim == 1:
            eta_str = eta_str.unsqueeze(1)

        total_struct_shift = torch.zeros_like(eta_str)
        mod_orth: dict[str, torch.Tensor] = {}

        for m in self.modality_names:
            alpha_m = self.alphas_[m].to(device=X32.device, dtype=torch.float32)
            z_m = zetas_new[m].float()
            if self.n_params == 1 and z_m.ndim == 1:
                z_m = z_m.unsqueeze(1)
            shift_m = X32 @ alpha_m
            total_struct_shift = total_struct_shift + shift_m
            mod_orth[m] = z_m - shift_m

        if self.mode == "hierarchical" and len(self.modality_names) > 1:
            # Transfer shared cross-modality variance cleanly from lower to higher priority
            # so sum of all components still equals exact eta_total.
            for idx, m in enumerate(self.modality_names):
                for prev_name in self.modality_names[:idx]:
                    gamma = self.cross_gammas_[(prev_name, m)].to(device=X32.device, dtype=torch.float32)
                    proj = mod_orth[prev_name] * gamma.unsqueeze(0)
                    mod_orth[prev_name] = mod_orth[prev_name] + proj
                    mod_orth[m] = mod_orth[m] - proj

        eta_str_tilde = eta_str + total_struct_shift
        eta_unstr_total = sum(mod_orth.values())
        eta_total = eta_str_tilde + eta_unstr_total

        out: dict[str, torch.Tensor] = {
            "eta": eta_total,
            "eta_str": eta_str_tilde,
            "eta_unstr": eta_unstr_total,
        }
        for m, val in mod_orth.items():
            out[f"eta_{m}"] = val
        return out


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling for ordinal CumulativeLinkHead calibration.

    Scales latent predictor eta by 1 / T (T > 0) fitted via validation NLL minimization,
    reducing Expected Calibration Error (ECE) while preserving exact ordinal rank order.
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(init_temp)).log())

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(0.05, 20.0)

    def forward(self, eta: torch.Tensor) -> torch.Tensor:
        return eta.float() / self.temperature

    def fit(self, head: nn.Module, val_eta: torch.Tensor, val_y: torch.Tensor, max_iter: int = 50) -> float:
        eta_det = val_eta.detach().float()
        y_det = val_y.detach().long()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.25, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled = self.forward(eta_det)
            loss = head.nll(scaled, y_det)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.detach().item())

