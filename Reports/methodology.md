# SSDR Technical Methodology and PyTorch Implementation Specification

Reference: Rugamer, D., Kolb, C., & Klein, N. (2024). Semi-Structured Distributional Regression. The American Statistician, 78(1), 88-99. DOI: 10.1080/00031305.2022.2164054.
Companion Reference: Rugamer, D. (2023). Selective Orthogonalization in Semi-Structured Networks (ICML 2023, arXiv:2306.00522).

## 1. Model Formulation

For a univariate maize disease severity response Y with conditional parametric distribution D(theta_1, ..., theta_K), each distributional parameter theta_k(nu) is linked to an additive predictor eta_k(nu) via a monotonic differentiable response function h_k:

theta_k(nu) = h_k(eta_k(nu)),  k = 1, ..., K

Each semi-structured additive predictor decomposes into structured linear terms, structured nonlinear smooth terms, and unstructured deep neural network (DNN) predictors:

eta_k = f_{k,0}(x) + sum_{j=1}^{r_k} f_{k,j}(z_j) + sum_{j=1}^{g_k} d_{k,j}(u)

where:
- f_{k,0}(x) = b_k + x^T w_k captures linear parametric effects (e.g., cultivar, irrigation, growth stage).
- f_{k,j}(z_j) = sum_{l=1}^{L_{k,j}} B_{k,j,l}(z_j) w_{k,j,l} captures penalized smooth nonlinear effects (B-splines, thin-plate splines, cyclic cubic splines for day-of-year, tensor-product splines for spatial coordinates).
- d_{k,j}(u) = u_hat_{k,j}^T gamma_{k,j} captures unstructured modalities (CNN/ViT leaf image trunk, pre-observation text Transformer trunk, and optional tabular interaction MLP).

## 2. Identifiability and Orthogonalization

When any DNN branch shares input features with the structured predictor (or when explicitly adjusting image/text embeddings for tabular confounders), unconstrained training is non-identifiable.

### 2.1 Online Orthogonalization (ONO) — Direct Paper Replication
- Construct joint structured design matrix X_tilde = [X | Z_orth] (reparameterizing nonlinear spline bases against linear terms first).
- Project penultimate DNN activations U_hat into the orthogonal complement of col(X_tilde):
  P_X = Q_1 Q_1^T,  P_X^perp = I - Q_1 Q_1^T,  U_tilde = (I - Q_1 Q_1^T) U_hat
- Implementation safeguards (PyTorch 2.x):
  1. Compute Q_r inside `torch.no_grad()` in `float32` via truncated SVD (dropping singular values < 1e-6 * sigma_max) so rank-deficient mini-batches never produce NaN gradients in `torch.linalg.qr`.
  2. Never run ONO when physical mini-batch size b <= p (number of structured basis columns), as P_X^perp collapses to 0.
  3. Disable ONO at test time (eval mode) so test predictions do not depend on test batch size or leak across samples.

### 2.2 Post-Hoc Orthogonalization (PHO / PHOGAM) — Small-Batch Multimodal Default
- Train the multimodal network unconstrained (no b <= p collapse on Colab T4/L4 micro-batches).
- After training, accumulate exact Gram matrix H = sum_m X_m^T X_m and s = sum_m X_m^T zeta_m (where zeta_m = U_hat_m gamma_hat) over one pass of the training set.
- Solve alpha = (H + lambda K)^{-1} s (PHOGAM includes the spline penalty lambda K; unpenalized PHO sets lambda = 0).
- Update structured weights beta_tilde = beta_hat + alpha. At test time, total prediction eta* is unchanged and batch-independent, with exact decomposed terms eta_str = X* beta_tilde and eta_unstr = U_hat(Z*) gamma_hat - X* alpha.

## 3. Smoothness Penalization and Demmler-Reinsch Orthogonalization (DRO)

Minimize penalized negative log-likelihood:

L = -log p_D(y | theta_hat(nu)) + sum_{k=1}^K sum_{j=1}^{r_k} lambda_{k,j} w_{k,j}^T S_{k,j} w_{k,j}

- Scale the quadratic penalty consistently with mini-batch mean loss (divide by N_train when loss is averaged over batch size b).
- Pre-compute smoothing parameters lambda_{k,j} via Demmler-Reinsch Orthogonalization (DRO) to match target effective degrees of freedom df_{k,j} = df_k* = min_j max df_{k,j}.
- Warm-start multimodal runs from a fitted structured-only model to stabilize convergence.

## 4. Distributional Heads Matched to Maize Severity Targets

Always run orthogonalization and log-likelihood computations in `float32` (`@torch.amp.autocast('cuda', enabled=False)`).

1. Ordinal Severity Grades (e.g., CD&S 1-5): Cumulative Link / Proportional Odds
   - P(Y <= c) = sigmoid(tau_c - eta), with strictly increasing cutpoints parameterized via tau_0 in R and tau_c = tau_{c-1} + softplus(delta_c) + 1e-4.
2. Continuous Proportion in [0, 1] (Affected Leaf Area %): Zero-One-Inflated Beta (ZOIB)
   - Parameters: mu = sigmoid(eta_mu), precision phi = softplus(eta_phi) + 1e-3 (clipped to avoid lgamma overflow), zoi alpha = sigmoid(eta_alpha) = P(Y in {0,1}), coi gamma = sigmoid(eta_gamma) = P(Y=1 | Y in {0,1}).
   - Handles exact 0.0 (healthy leaves) and 1.0 cleanly without NaN crashes.
3. Overdispersed Counts (Infected Leaves / Lesions out of m): Beta-Binomial
   - Mean probability mu = sigmoid(eta_mu), concentration phi = softplus(eta_phi) + 1e-3, log-PMF computed via `torch.lgamma`.

## 5. Uncertainty Decomposition and Proper Scoring Rules

- Aleatoric uncertainty: captured directly by the predicted conditional distribution parameters (variance / entropy).
- Epistemic uncertainty: captured via a 5-seed Deep Ensemble (seeds 42, 101, 202, 303, 404), combining predictive distributions as an equal-weight mixture and decomposing total variance via Var(Y) = E_m[Var(Y | theta^(m))] + Var_m(E[Y | theta^(m)]).
- Evaluation metrics: NLL (strictly proper), CRPS / Ranked Probability Score (RPS), Brier score, calibration reliability curves, prediction interval coverage/width, and QWK (ordinal point accuracy).
