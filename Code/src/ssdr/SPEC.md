# `ssdr` Package Technical Specification (`Code/src/ssdr/SPEC.md`)

References:
- Rugamer, D., Kolb, C., & Klein, N. (2024). *Semi-Structured Distributional Regression*. The American Statistician, 78(1), 88-99. DOI: `10.1080/00031305.2022.2164054`.
- Rugamer, D. (2023). *Selective Orthogonalization in Semi-Structured Networks* (ICML 2023, `arXiv:2306.00522`).
- Wood, S. N. (2003). *Thin plate regression splines*. JRSS B, 65(1), 95-114.

## Module Architecture

| Module | Responsibilities | Precision |
| :--- | :--- | :--- |
| `splines.py` | `BSplineBasis` (linear-orthogonalized cubic P-spline), `CyclicBSplineBasis` (periodic DOY), `ThinPlateSplineBasis` (low-rank TPRS, `d in {1,2,3}`), `TensorProductBasis` (row-wise Kronecker spatial interactions), `solve_dro_lambda` (DRO root-finding via `brentq`). | `float64` setup, `float32` output |
| `orthogonalization.py` | `OnlineOrthogonalizationCell` (truncated SVD inside `torch.no_grad()`, automatically disabled at `eval()`), `PostHocOrthogonalizer` (exact mini-batch `H`, `s` accumulation, `n_params >= 1`, 2D or 3D `(K, P, P)` PHOGAM penalty). | Forced `float32` (ONO) / `float64` (PHO solve) |
| `distributions.py` | `CumulativeLinkHead` (ordinal monotonic softplus cutpoints), `ZOIBHead` (continuous `[0,1]` with exact `0`/`1` atoms, `phi` clipped at `(-6, 500)`), `BetaBinomialHead` (count PMF via `torch.lgamma`), plus proper scoring rules (`compute_nll_ordinal`, `compute_rps`, `compute_brier`, `compute_crps_empirical`, `compute_crps_zoib`, `compute_crps_beta_binomial`, `compute_ece`, `compute_interval_coverage`, `compute_qwk`). | Forced `float32` (disables CUDA/CPU AMP autocast) |
| `model.py` | `StructuredAdditivePredictor` (supports 2D or 3D `penalty_matrix`, scaled by `1/N_train`), `MultimodalSSDR` (ONO/PHO/none with config aliases `ono_svd_float32` and `pho_phogam`, idempotent `fit_pho()` with intercept augmentation), plus optional lazy builders `build_tabular_mlp`, `build_image_encoder` (`timm`), and `build_text_encoder` (`transformers` or cached-embedding MLP). | Mixed trunk + `float32` ortho/loss |
| `ensemble.py` | `SSDRDeepEnsemble` combining `M` independently seeded members via law of total variance (`total_var = aleatoric_var + epistemic_var`) and ordinal mutual information (`epistemic_mi = predictive_entropy - aleatoric_entropy`). | `float32` |

## Non-Negotiable Safeguards

1. **No QR backward NaNs**: ONO computes orthonormal column basis `Q_r` via truncated SVD (`s > rtol * s_max`) inside `torch.no_grad()`.
2. **No test-batch leakage**: ONO is bypassed whenever `self.training == False`. PHO shifts `eta_str += X_aug @ alpha` and `eta_unstr -= X_aug @ alpha`, leaving `eta_total` identical and batch-independent for `b=1` vs `b=B`.
3. **Intercept protection**: `MultimodalSSDR` augments `x_struct` with a column of ones in both ONO and PHO when `structured.linear.bias` is enabled (unpenalized row/col `0` in PHOGAM).
4. **AMP-safe boundary likelihoods**: All three distributional heads disable autocast in both CUDA and CPU contexts. `ZOIBHead` handles exact `0.0` and `1.0` via `torch.where` without NaN gradients and allows `phi` up to `~500` so sharp proportions fit cleanly.
5. **Strict metric hygiene**: Use strictly proper scoring rules (NLL, RPS, Brier, CRPS) alongside QWK and empirical interval coverage. Never apply Gaussian regression to ordinal grades `1..5` or bounded proportions `[0, 1]`.

## Verification Contract (`Code/tests/test_ssdr.py`)

Run locally on CPU with:
```bash
PYTHONPATH=Code/src /opt/miniconda3/envs/maize_env/bin/pytest -v Code/tests/test_ssdr.py
```
Covers ONO orthogonality (`< 1e-5`), rank-deficient gradients, `b <= p` collapse warning, CPU `bfloat16` autocast float32 enforcement, test-time `b=1` vs `b=B` invariance, PHO/PHOGAM exact decomposition for `K=1` and `K=4`, `MultimodalSSDR.fit_pho` idempotence, all four spline bases + DRO, extreme-logit / boundary stability for all three heads, sharp ZOIB `phi > 100`, proper scoring rules, and 3-family Deep Ensemble uncertainty decomposition.
