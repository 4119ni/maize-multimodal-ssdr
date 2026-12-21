"""Structured spline basis functions and Demmler-Reinsch Orthogonalization (DRO)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq


def second_difference_penalty(n_basis: int, order: int = 2) -> np.ndarray:
    """Build standard P-spline difference penalty matrix S = D_order^T D_order."""
    if n_basis <= order:
        return np.zeros((n_basis, n_basis), dtype=np.float64)
    d = np.diff(np.eye(n_basis, dtype=np.float64), n=order, axis=0)
    return d.T @ d


def cyclic_second_difference_penalty(n_basis: int) -> np.ndarray:
    """Build cyclic second-order difference penalty for periodic splines."""
    if n_basis < 3:
        return np.zeros((n_basis, n_basis), dtype=np.float64)
    d = np.zeros((n_basis, n_basis), dtype=np.float64)
    for i in range(n_basis):
        d[i, (i - 1) % n_basis] = 1.0
        d[i, i] = -2.0
        d[i, (i + 1) % n_basis] = 1.0
    return d.T @ d


def solve_dro_lambda(
    B: np.ndarray,
    S: np.ndarray,
    target_df: float,
    eps: float = 1e-10,
) -> tuple[float, float]:
    """Solve for smoothing parameter lambda matching target effective degrees of freedom.

    Uses Demmler-Reinsch Orthogonalization (Ruppert, Wand, & Carroll 2003;
    Rugamer, Kolb, & Klein 2024 Sec. 4.1):
        df(lambda) = trace((B^T B + lambda S)^{-1} B^T B) = sum_i 1 / (1 + lambda * d_i)
    """
    B64 = np.asarray(B, dtype=np.float64)
    S64 = np.asarray(S, dtype=np.float64)
    if B64.ndim != 2:
        raise ValueError(f"Expected 2D design matrix B, got shape {B64.shape}.")
    k = B64.shape[1]
    if S64.shape != (k, k):
        raise ValueError(f"Expected penalty matrix S of shape ({k}, {k}), got {S64.shape}.")

    btb = B64.T @ B64 + eps * np.eye(k)

    # Symmetric inverse square root of B^T B
    eigvals_b, eigvecs_b = np.linalg.eigh(btb)
    eigvals_b = np.clip(eigvals_b, eps, None)
    inv_sqrt = eigvecs_b @ np.diag(1.0 / np.sqrt(eigvals_b)) @ eigvecs_b.T

    # Generalized eigenvalues d_i of S w.r.t. B^T B
    transformed_s = inv_sqrt @ S64 @ inv_sqrt
    transformed_s = 0.5 * (transformed_s + transformed_s.T)
    d = np.clip(np.linalg.eigvalsh(transformed_s), 0.0, None)

    min_df = float(np.sum(d <= 1e-12))
    max_df = float(k)

    if target_df >= max_df - 1e-6:
        return 0.0, max_df
    if target_df <= min_df + 1e-6:
        return 1e12, min_df

    def df_fn(lam: float) -> float:
        return float(np.sum(1.0 / (1.0 + lam * d)))

    # Bracket root on log scale
    lo, hi = 1e-12, 1.0
    while df_fn(hi) > target_df and hi < 1e14:
        hi *= 10.0

    if df_fn(hi) > target_df:
        return hi, df_fn(hi)

    lam_opt = brentq(lambda l: df_fn(l) - target_df, lo, hi, xtol=1e-10, maxiter=200)
    return float(lam_opt), df_fn(lam_opt)


def _linear_nullspace(B_raw: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
    """Compute right nullspace projecting smooth basis orthogonal to [1, z] on training data."""
    if z_arr.ndim == 1:
        z_mat = z_arr[:, None]
    else:
        z_mat = z_arr
    std = np.std(z_mat, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    z_std = (z_mat - np.mean(z_mat, axis=0)) / std
    lin = np.column_stack([np.ones(len(z_std), dtype=np.float64), z_std])
    constraint = lin.T @ B_raw
    n_constraints = constraint.shape[0]
    if B_raw.shape[1] <= n_constraints:
        raise ValueError(
            f"Basis width ({B_raw.shape[1]}) must exceed linear constraint rank ({n_constraints})."
        )
    _, _, vt = np.linalg.svd(constraint, full_matrices=True)
    return vt[n_constraints:, :].T


class BSplineBasis:
    """Cubic B-spline basis with optional linear-deviation orthogonalization (Remark 3.4)."""

    def __init__(
        self,
        n_basis: int = 10,
        degree: int = 3,
        orthogonalize_against_linear: bool = True,
    ):
        if n_basis <= degree:
            raise ValueError(f"n_basis ({n_basis}) must be greater than degree ({degree}).")
        self.n_basis = n_basis
        self.degree = degree
        self.orthogonalize_against_linear = orthogonalize_against_linear
        self.knots_: np.ndarray | None = None
        self.z_min_: float = 0.0
        self.z_max_: float = 1.0
        self.proj_null_: np.ndarray | None = None
        self.penalty_matrix_: np.ndarray | None = None

    def _raw_eval(self, z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(np.asarray(z, dtype=np.float64).reshape(-1), self.z_min_, self.z_max_)
        return BSpline.design_matrix(z_clipped, self.knots_, self.degree).toarray()

    def fit_transform(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
        self.z_min_ = float(np.min(z_arr))
        self.z_max_ = float(np.max(z_arr))
        if np.isclose(self.z_min_, self.z_max_):
            self.z_max_ = self.z_min_ + 1.0

        n_internal = self.n_basis - self.degree - 1
        internal = np.linspace(self.z_min_, self.z_max_, n_internal + 2)[1:-1]
        self.knots_ = np.concatenate(
            [
                np.repeat(self.z_min_, self.degree + 1),
                internal,
                np.repeat(self.z_max_, self.degree + 1),
            ]
        )

        B_raw = self._raw_eval(z_arr)
        S_raw = second_difference_penalty(self.n_basis)

        if self.orthogonalize_against_linear:
            null_space = _linear_nullspace(B_raw, z_arr)
            self.proj_null_ = null_space
            B_out = B_raw @ null_space
            S_out = null_space.T @ S_raw @ null_space
        else:
            self.proj_null_ = None
            B_out = B_raw
            S_out = S_raw

        S_out = 0.5 * (S_out + S_out.T)
        self.penalty_matrix_ = S_out.astype(np.float32)
        return B_out.astype(np.float32), self.penalty_matrix_

    def transform(self, z: np.ndarray) -> np.ndarray:
        if self.knots_ is None:
            raise RuntimeError("Call fit_transform before transform.")
        B_raw = self._raw_eval(z)
        if self.proj_null_ is not None:
            B_raw = B_raw @ self.proj_null_
        return B_raw.astype(np.float32)


class CyclicBSplineBasis:
    """Periodic B-spline basis (e.g., for Day-of-Year seasonality)."""

    def __init__(
        self,
        n_basis: int = 10,
        degree: int = 3,
        period: float = 365.0,
        origin: float = 0.0,
        orthogonalize_against_intercept: bool = True,
    ):
        if n_basis <= degree:
            raise ValueError(f"n_basis ({n_basis}) must be greater than degree ({degree}).")
        if period <= 0.0:
            raise ValueError("period must be strictly positive.")
        self.n_basis = n_basis
        self.degree = degree
        self.period = float(period)
        self.origin = float(origin)
        self.orthogonalize_against_intercept = orthogonalize_against_intercept
        self.knots_: np.ndarray | None = None
        self.proj_null_: np.ndarray | None = None
        self.penalty_matrix_: np.ndarray | None = None

    def _raw_eval(self, z: np.ndarray) -> np.ndarray:
        z_wrap = np.mod(np.asarray(z, dtype=np.float64).reshape(-1) - self.origin, self.period)
        B_ext = BSpline.design_matrix(z_wrap, self.knots_, self.degree).toarray()
        # Wrap trailing degree basis columns onto leading degree columns for exact periodicity
        B_cyc = B_ext[:, : self.n_basis].copy()
        B_cyc[:, : self.degree] += B_ext[:, self.n_basis :]
        return B_cyc

    def fit_transform(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
        h = self.period / float(self.n_basis)
        self.knots_ = np.arange(-self.degree, self.n_basis + self.degree + 1, dtype=np.float64) * h

        B_raw = self._raw_eval(z_arr)
        S_raw = cyclic_second_difference_penalty(self.n_basis)

        if self.orthogonalize_against_intercept:
            ones = np.ones((1, len(z_arr)), dtype=np.float64)
            constraint = ones @ B_raw
            _, _, vt = np.linalg.svd(constraint, full_matrices=True)
            null_space = vt[1:, :].T
            self.proj_null_ = null_space
            B_out = B_raw @ null_space
            S_out = null_space.T @ S_raw @ null_space
        else:
            self.proj_null_ = None
            B_out = B_raw
            S_out = S_raw

        S_out = 0.5 * (S_out + S_out.T)
        self.penalty_matrix_ = S_out.astype(np.float32)
        return B_out.astype(np.float32), self.penalty_matrix_

    def transform(self, z: np.ndarray) -> np.ndarray:
        if self.knots_ is None:
            raise RuntimeError("Call fit_transform before transform.")
        B_raw = self._raw_eval(z)
        if self.proj_null_ is not None:
            B_raw = B_raw @ self.proj_null_
        return B_raw.astype(np.float32)


class ThinPlateSplineBasis:
    """Low-rank Thin-Plate Regression Spline basis (Wood 2003, order m=2, d in {1, 2, 3})."""

    def __init__(
        self,
        n_basis: int = 12,
        max_knots: int = 200,
        orthogonalize_against_linear: bool = True,
    ):
        if n_basis < 2:
            raise ValueError("n_basis must be >= 2.")
        self.n_basis = n_basis
        self.max_knots = max_knots
        self.orthogonalize_against_linear = orthogonalize_against_linear

        self.dim_: int | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None
        self.u_k_: np.ndarray | None = None
        self.d_k_: np.ndarray | None = None
        self.z_null_: np.ndarray | None = None
        self.lin_null_: np.ndarray | None = None
        self.penalty_matrix_: np.ndarray | None = None

    @staticmethod
    def _kernel(dists: np.ndarray, dim: int) -> np.ndarray:
        """Radial basis function eta_{2, d}(r) for thin-plate splines (order m=2)."""
        if dim == 1:
            return (dists ** 3) / 12.0
        if dim == 2:
            safe = np.where(dists > 1e-15, dists, 1.0)
            return np.where(dists > 1e-15, (dists ** 2) * np.log(safe) / (8.0 * np.pi), 0.0)
        if dim == 3:
            return -dists / (8.0 * np.pi)
        raise ValueError(f"ThinPlateSplineBasis (m=2) supports input dim 1, 2, or 3; got {dim}.")

    def _standardize(self, z: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim == 1:
            z_arr = z_arr[:, None]
        if z_arr.shape[1] != self.dim_:
            raise ValueError(f"Expected {self.dim_} columns, got {z_arr.shape[1]}.")
        return (z_arr - self.mean_) / self.scale_

    def _eval_unconstrained(self, z_std: np.ndarray) -> np.ndarray:
        diff = z_std[:, None, :] - self.centers_[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        E_eval = self._kernel(dists, self.dim_)
        return E_eval @ self.u_k_ @ self.z_null_

    def fit_transform(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim == 1:
            z_arr = z_arr[:, None]
        n, d = z_arr.shape
        if d not in (1, 2, 3):
            raise ValueError(f"ThinPlateSplineBasis (m=2) supports dim 1, 2, or 3; got {d}.")

        self.dim_ = d
        self.mean_ = z_arr.mean(axis=0)
        std = z_arr.std(axis=0)
        self.scale_ = np.where(std < 1e-12, 1.0, std)
        z_std = (z_arr - self.mean_) / self.scale_

        # Deduplicate exact points or deterministically subsample up to max_knots
        unique_pts = np.unique(np.round(z_std, 12), axis=0)
        if len(unique_pts) > self.max_knots:
            idx = np.linspace(0, len(unique_pts) - 1, self.max_knots, dtype=int)
            self.centers_ = unique_pts[idx]
        else:
            self.centers_ = unique_pts

        n_c = len(self.centers_)
        poly_dim = d + 1
        if n_c <= poly_dim + 1:
            raise ValueError(
                f"Need at least {poly_dim + 2} unique points for TPS with dim={d}; got {n_c}."
            )

        diff = self.centers_[:, None, :] - self.centers_[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        E = self._kernel(dists, d)
        E = 0.5 * (E + E.T)

        eigvals, eigvecs = np.linalg.eigh(E)
        order = np.argsort(np.abs(eigvals))[::-1]
        k_trunc = min(n_c, self.n_basis + poly_dim)
        top_idx = order[:k_trunc]
        self.d_k_ = eigvals[top_idx]
        self.u_k_ = eigvecs[:, top_idx]

        # Enforce T^T U_k c = 0 (unpenalized linear space nullspace)
        T = np.column_stack([np.ones(n_c, dtype=np.float64), self.centers_])
        constraint = T.T @ self.u_k_  # (poly_dim, k_trunc)
        _, _, vt = np.linalg.svd(constraint, full_matrices=True)
        self.z_null_ = vt[poly_dim:, :].T  # (k_trunc, k_trunc - poly_dim)

        B_raw = self._eval_unconstrained(z_std)
        S_raw = self.z_null_.T @ np.diag(self.d_k_) @ self.z_null_
        S_raw = 0.5 * (S_raw + S_raw.T)

        # Ensure PSD bending energy numerically (conditionally positive definite kernel)
        s_vals, s_vecs = np.linalg.eigh(S_raw)
        if np.min(s_vals) < -1e-6 * np.max(np.abs(s_vals)):
            # Sign flip check for conditionally negative-definite kernel variants
            if np.max(s_vals) <= 1e-6 * np.max(np.abs(s_vals)):
                s_vals = -s_vals
        s_vals = np.clip(s_vals, 0.0, None)
        S_psd = s_vecs @ np.diag(s_vals) @ s_vecs.T

        if self.orthogonalize_against_linear and B_raw.shape[1] > poly_dim:
            lin_null = _linear_nullspace(B_raw, z_std)
            self.lin_null_ = lin_null
            B_out = B_raw @ lin_null
            S_out = lin_null.T @ S_psd @ lin_null
        else:
            self.lin_null_ = None
            B_out = B_raw
            S_out = S_psd

        S_out = 0.5 * (S_out + S_out.T)
        self.penalty_matrix_ = S_out.astype(np.float32)
        return B_out.astype(np.float32), self.penalty_matrix_

    def transform(self, z: np.ndarray) -> np.ndarray:
        if self.centers_ is None:
            raise RuntimeError("Call fit_transform before transform.")
        z_std = self._standardize(z)
        B_raw = self._eval_unconstrained(z_std)
        if self.lin_null_ is not None:
            B_raw = B_raw @ self.lin_null_
        return B_raw.astype(np.float32)


class TensorProductBasis:
    """Row-wise Kronecker tensor-product spline basis (e.g., spatial lat x lon interaction)."""

    def __init__(self, basis_1, basis_2):
        self.basis_1 = basis_1
        self.basis_2 = basis_2
        self.penalty_1_: np.ndarray | None = None
        self.penalty_2_: np.ndarray | None = None
        self.penalty_matrix_: np.ndarray | None = None

    @staticmethod
    def _row_kron(B1: np.ndarray, B2: np.ndarray) -> np.ndarray:
        if B1.shape[0] != B2.shape[0]:
            raise ValueError(f"Sample count mismatch: {B1.shape[0]} vs {B2.shape[0]}.")
        return (B1[:, :, None] * B2[:, None, :]).reshape(B1.shape[0], -1)

    def fit_transform(self, z1: np.ndarray, z2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        B1, S1 = self.basis_1.fit_transform(z1)
        B2, S2 = self.basis_2.fit_transform(z2)
        p1, p2 = B1.shape[1], B2.shape[1]

        B_out = self._row_kron(B1, B2)
        P1 = np.kron(S1.astype(np.float64), np.eye(p2, dtype=np.float64))
        P2 = np.kron(np.eye(p1, dtype=np.float64), S2.astype(np.float64))
        S_out = 0.5 * ((P1 + P2) + (P1 + P2).T)

        self.penalty_1_ = P1.astype(np.float32)
        self.penalty_2_ = P2.astype(np.float32)
        self.penalty_matrix_ = S_out.astype(np.float32)
        return B_out.astype(np.float32), self.penalty_matrix_

    def transform(self, z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
        B1 = self.basis_1.transform(z1)
        B2 = self.basis_2.transform(z2)
        return self._row_kron(B1, B2).astype(np.float32)
