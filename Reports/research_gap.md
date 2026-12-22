# Research Gap Synthesis & Research Questions (Phase 3)

Last updated: 2026-12-22

## 1. Five Identified Research Gaps

1. **Classification vs. Severity Target Mismatch:** Most crop disease deep learning papers (`hughes2015plantvillage`, `singh2020plantdoc`, `islam2023deepcrop`) predict categorical disease *identity* on detached or uncalibrated images rather than bounded ordinal grades (`1–5`), zero-one-inflated leaf-area proportions (`[0, 1]`), or overdispersed lesion/plant counts (`0..m`).
2. **Lack of Full Conditional Distributions & Uncertainty Decomposition:** Operational spray/scouting decisions depend on tail risk and calibrated predictive probabilities, not deterministic top-1 labels. Existing plant pathology CNN/ViT pipelines omit strictly proper scoring rules (NLL, RPS, Brier, CRPS) and fail to separate *aleatoric* data noise from *epistemic* model uncertainty.
3. **Unidentifiable Multimodal Fusion ("Black-Box Confounding"):** Combining weather/soil tables with deep image and text branches via naive concatenation or attention allows neural layers to absorb interpretable linear and smooth weather/seasonal effects, destroying agronomic explanation and violating statistical identifiability.
4. **Small-Batch & Boundary-Likelihood Instability:** Classical ONO (`rugamer2024ssdr`) breaks under small GPU batches ($b \le p$), throws NaN gradients on rank-deficient mini-batches in `torch.linalg.qr`, and leaks across test batches if left active at inference. Standard Beta likelihoods crash on exact `0.0` (healthy) and `1.0` leaves.
5. **Multimodal Data Alignment Gap in Indian Maize Systems:** No open dataset links field maize leaf photos, verified severity ratings, exact GPS/UTC timestamps, causal weather lags, 250 m soil properties, satellite indices, and pre-observation agromet advisories — and legacy metadata files can silently introduce wrong-region coordinates (e.g., West Godavari AP vs. Perambalur TN).

## 2. Three Justified Research Questions

- **RQ1 (Distributional Accuracy & Calibration):** Does a semi-structured distributional model using support-matched heads (Cumulative Link, ZOIB, Beta-Binomial) with post-hoc `TemperatureScaler` calibration outperform tabular ML baselines (Random Forest, XGBoost, LightGBM, CatBoost) and single-modality neural baselines (CNN, NLP) under strictly proper scoring rules (NLL, RPS, Brier, CRPS, ECE) and ordinal agreement (QWK)?
- **RQ2 (Multimodal Fusion & Exact Identifiability):** Under small-batch GPU training ($b=16\text{--}64$), does hierarchical `MultiModalityPHO` preserve exact identifiability ($\|\mathbf{X}_{\text{aug}}^\top \boldsymbol{\eta}_{\perp}\|_\infty < 10^{-5}$), deterministic test-time batch invariance ($b=1$ vs. $b=B$), and faithful recovery of structured weather/spatial/seasonal partial effects compared with unorthogonalized late fusion (`ortho_mode='none'`) and ONO (`ono_svd_float32`)?
- **RQ3 (Uncertainty & Regional Transferability):** How effectively do 5-seed Deep Ensembles decompose aleatoric vs. epistemic uncertainty across both Track 1 multimodal severity benchmarks and Track 2 real Perambalur environmental baselines (2021–2025 temporal test), and what observation-level data requirements govern trustworthy deployment in Perambalur district (including Fall Armyworm confounding)?
