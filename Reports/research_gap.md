# Research Gaps & Research Questions

Last updated: 2026-12-22

## Gaps

1. **Class labels vs. severity targets:** Most crop-disease vision papers (`hughes2015plantvillage`, `singh2020plantdoc`, `islam2023deepcrop`) predict nominal disease identity rather than ordinal severity grades (1–5), counts ($0\dots m$), or proportions ($[0,1]$).
2. **Missing distributional evaluation:** Point accuracy and MSE ignore calibration and tail risk. Few plant-pathology pipelines report proper scoring rules (NLL, RPS, Brier, CRPS) or separate aleatoric noise from epistemic ensemble variance.
3. **Unidentifiable multimodal fusion:** Direct concatenation of weather/soil tables with deep image or text trunks lets neural layers absorb linear and smooth covariate effects.
4. **Small-batch orthogonalization and boundary likelihoods:** Online SVD/QR (`Ruegamer2024`) loses rank when batch size $b \le p$ and can yield NaN backward gradients on rank-deficient batches; leaving it on at eval time couples predictions across samples. Standard Beta likelihoods fail on exact `0.0` and `1.0` observations.
5. **Public data alignment gap:** Open field-image datasets (Purdue CD&S, Cornell NLB) do not ship with multi-date local weather and pre-observation advisories. Legacy Drive metadata files also contained wrong-state coordinates (Andhra Pradesh instead of Perambalur, Tamil Nadu).

## Research Questions

- **RQ1:** Do support-matched distributional heads (Cumulative Link, Beta-Binomial, ZOIB) with temperature scaling outperform tabular ML (`RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`, `LogisticRegression`) and single-modality neural baselines under NLL, RPS, Brier, CRPS, ECE, and QWK?
- **RQ2:** Under small-batch training, does `MultiModalityPHO` preserve orthogonality ($\|X_{\text{aug}}^\top \eta_{\perp}\|_\infty < 10^{-4}$), batch-size invariance ($b=1$ vs. $b=B$), and structured partial-effect recovery compared to unorthogonalized fusion and online ONO-SVD?
- **RQ3:** How reliably do 5-seed ensembles decompose aleatoric and epistemic variance across Track 1 field imagery and Track 2 Perambalur 2021–2025 weather-risk data, and where do proportional-odds assumptions lose to unconstrained multiclass classifiers?
