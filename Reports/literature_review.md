# Literature Review & Annotated Bibliography (Phases 1 & 3)

Last updated: 2026-12-22
Scope: Maize (*Zea mays* L.) disease severity prediction using Multimodal Semi-Structured Distributional Regression (SSDR), aligned with `Overleaf/references.bib` (22 verified references) and `Literature_Review_PDFs/` (4 standalone PDF reviews).

> **Note:** `Overleaf/sections/02_literature_review.tex` and `Literature_Review_PDFs/*.pdf` remain untouched and authoritative for the IEEE manuscript. This report satisfies the standalone Phase 1/3 Pre-Doctoral deliverables: taxonomy across the five required categories, structured deep summaries, and a comparative synthesis matrix.

## 1. Taxonomy Across Required Categories

| Category | Papers (BibTeX Keys) | Primary Role in Project |
| --- | --- | --- |
| **1. SSDR & Orthogonalization** | `rugamer2024ssdr`, `rugamer2023pho`, `rugamer2023deepregression`, `kook2024deeptrafo`, `rugamer2024functional`, `kopper2021pem` | Core semi-structured architecture, identifiability (ONO/PHO/PHOGAM), additive neural fusion, functional & transformation extensions |
| **2. Distributional Regression & Splines** | `rigby2005gamlss`, `stasinopoulos2018gamlss`, `umlauf2018bayesian`, `wood2003tprs`, `mccullagh1980ordinal` | Parametric conditional distributions, penalized P-splines, low-rank thin-plate splines (TPS), ordinal cumulative link models, future Bayesian SSDR roadmap |
| **3. Uncertainty Quantification & Scoring** | `gneiting2007proper`, `lakshminarayanan2017ensembles` | Strictly proper scoring rules (NLL, RPS, Brier, CRPS), deep ensembles, aleatoric vs. epistemic variance decomposition |
| **4. Multimodal Learning** | `xu2023multimodal` | Vision–language–tabular transformer fusion strategies, alignment bottlenecks, cross-modal missingness |
| **5. Crop Disease Vision & Regional Grounding** | `hughes2015plantvillage`, `singh2020plantdoc`, `islam2023deepcrop`, `ahmad2021cds`, `wiesnerhanks2018nlb`, `dechant2017nlb`, `wiesnerhanks2019aerial`, `tnau2018perambalur` | Lab vs. field benchmarks, classification vs. ordinal/lesion severity targets, Perambalur agro-climatic grounding |

## 2. Structured Comparison Matrix

| Paper | Target Type | Modalities | Distributional Output | Identifiability (ONO/PHO) | Field Conditions | UQ / Calibration |
| --- | --- | --- | --- | --- | --- | --- |
| Rügamer, Kolb, & Klein (2024) | Continuous (e.g., Airbnb price) | Tabular + Image + Text | Parametric (Normal, etc.) | ONO | Real heterogeneous web data | Conditional dist. |
| Rügamer (2023, ICML) | Continuous / general | Tabular + DNN | Parametric | **PHO / PHOGAM** | Benchmark + multimodal | Exact post-hoc |
| Rügamer et al. (2023, JSS) | General | Tabular + CNN/MLP | Parametric (`deepregression`) | ONO | Multi-domain R/TF | Conditional dist. |
| Kook et al. (2024, JSS) | Ordinal / continuous | Tabular + DNN | Transformation (`deeptrafo`) | ONO | Multi-domain R/TF | Full CDF |
| Rigby & Stasinopoulos (2005) | General (LSS) | Tabular only | GAMLSS (100+ families) | Classical additive | Real scientific data | Full conditional dist. |
| Umlauf & Kneib (2018) | General | Tabular / spatial | Bayesian distributional | MCMC / smooth priors | Ecological / spatial | Posterior predictive |
| Lakshminarayanan et al. (2017) | Classification / regression | Unstructured DNN | Gaussian / softmax | N/A | Vision benchmarks | **Deep ensembles** |
| Hughes & Salathé (2015) | Disease **class** (lab) | Image only | Softmax point class | N/A | Lab detached leaves | None |
| Singh et al. (2020) | Disease **class** (field) | Image only | Softmax / detection | N/A | Scraped field web | None |
| Ahmad et al. (2021, CD&S) | **Ordinal 1–5** (NLS 515) | Image only | Softmax / CNN | N/A | US field (Purdue) | None |
| Wiesner-Hanks et al. (2018) | Lesion vectors (NLB) | Image only | Detection / localization | N/A | US field (Cornell) | None |
| **This Project (Maize SSDR)** | **Ordinal 1–5, ZOIB `[0,1]`, Beta-Binomial `0..m`** | **Weather + Soil + Spatial + DOY + Image + Pre-Obs Text** | **Cumulative Link, ZOIB, Beta-Binomial** | **ONO + Exact `MultiModalityPHO` + TempScaler** | **Two-Track (CD&S/NLB + Perambalur baseline)** | **5-Seed Ensemble + NLL/RPS/Brier/CRPS/ECE** |

## 3. Core Paper Deep Summaries (Phases 1 & 3 Annotated Bibliography)

### Category A: Semi-Structured Distributional Regression (SSDR)

1. **Rügamer, D., Kolb, C., & Klein, N. (2024). *Semi-Structured Distributional Regression.* The American Statistician, 78(1), 88–99. DOI: `10.1080/00031305.2022.2164054`.** (`References_PDF/rugamer2024ssdr.pdf`)
   - **Core idea:** Unifies parametric distributional regression (`GAMLSS`) with deep neural networks inside a single end-to-end additive predictor $\eta_k = f_{k,0}(x) + \sum f_{k,j}(z_j) + \sum d_{k,j}(u)$ mapping to each distributional parameter $\theta_k$ via monotonic link $h_k$.
   - **Identifiability mechanism:** Introduces the orthogonalization layer projecting penultimate DNN activations into the orthogonal complement of $\text{col}(\tilde{\mathbf{X}})$ via QR decomposition, alongside Demmler–Reinsch Orthogonalization (DRO) to map target effective degrees of freedom $\text{df}^*$ directly to smoothing penalties $\lambda_{k,j}$.
   - **Relevance & translation:** Our PyTorch 2.x package directly translates the Munich Airbnb heterogeneous pipeline (tabular covariates + spatial lat/lon + photos + text) to maize disease severity — replacing Gaussian price likelihoods with ordinal Cumulative Link, ZOIB (`[0,1]`), and Beta-Binomial (`0..m`) heads.
   - **Limitations motivating our work:** Original online QR orthogonalization can throw NaN backward gradients on rank-deficient mini-batches, collapses when physical GPU batch size $b \le p$, and leaks across test batches if left enabled during inference.

2. **Rügamer, D. (2023). *A New PHO-rmula for Improved Performance of Semi-Structured Networks.* ICML 2023, PMLR 202, 29291–29305.** (`References_PDF/rugamer2023pho.pdf`)
   - **Core idea:** Replaces online mini-batch orthogonalization with **Post-Hoc Orthogonalization (PHO / PHOGAM)**: train the multimodal network unconstrained, accumulate exact training Gram matrix $H = \sum_m X_m^\top X_m$ and cross-product $s = \sum_m X_m^\top \zeta_m$, solve $\alpha = (H + \lambda K)^+ s$, and shift $\tilde{\beta} = \hat{\beta} + \alpha$ while keeping $\eta_{\text{total}}$ exact and invariant to test batch size.
   - **Relevance:** Directly powers our small-batch free Tesla T4 runs (`batch_size=16`) and our `MultiModalityPHO` extension supporting parallel and hierarchical (`structured -> image -> text`) variance attribution.

3. **Rügamer, D. et al. (2023). *deepregression: A Flexible Neural Network Framework for Semi-Structured Deep Distributional Regression.* JSS, 105(2), 1–31. DOI: `10.18637/jss.v105.i02`.**
   - **Core idea:** Reference R/TensorFlow API combining `mgcv` formula syntax with Keras layers.
   - **Relevance & engineering reason we ported to PyTorch:** R `deepregression` / `deeptrafo` were archived from CRAN (Feb 2026); PyTorch 2.x enables native `timm`/`transformers`, AMP mixed precision, safe float32 SVD/PHO, and custom severity heads.

4. **Kook, L., Baumann, P. F. M., Dürr, O., Sick, B., & Rügamer, D. (2024). *Estimating Conditional Distributions with Neural Networks Using R Package deeptrafo.* JSS, 111(10), 1–36. DOI: `10.18637/jss.v111.i10`.**
   - **Core idea:** Extends semi-structured neural predictors to conditional transformation models (including ordinal cumulative link regression via monotonic basis transformations).
   - **Relevance:** Confirms proportional-odds cumulative link parameterization (`softplus`-enforced monotonic cutpoints) is well-suited to ordered disease severity grades `1–5`.

5. **Rügamer, D., Liew, B. X. W., Altai, Z., & Stöcker, A. (2024). *A Functional Extension of Semi-Structured Networks.* NeurIPS 2024 (`arXiv:2410.05430`).** (`References_PDF/rugamer2024functional.pdf` — note: check downloaded arXiv version `2205.01696` vs `2410.05430` before final citation check)
   - **Relevance:** Informs future work modeling continuous daily weather trajectories as functional covariates (scalar-on-function / distribution-on-function SSDR) instead of fixed 7/14/30-day rolling summaries.

6. **Kopper, P. et al. (2021). *Semi-Structured Deep Piecewise Exponential Models.* `arXiv:2011.05824`.** (`References_PDF/kopper2021pem.pdf`)
   - **Relevance:** Demonstrates applying SSDR to non-Gaussian time-to-event outcomes, inspiring future modeling of *time-to-disease-onset* in Perambalur maize plots.

### Category B: Distributional Regression & Penalized Splines

7. **Rigby, R. A., & Stasinopoulos, D. M. (2005). *GAMLSS.* JRSS-C, 54(3), 507–554.** & **Stasinopoulos, M. D., Rigby, R. A., & De Bastiani, F. (2018). *GAMLSS: A Distributional Regression Approach.* Statistical Modelling, 18(3–4), 248–273.**
   - **Summary:** Foundational parametric framework modeling location, scale, skewness, and kurtosis as additive smooth functions of covariates. Supplies the statistical foundation for modeling heteroscedastic severity variance, skewness, and zero/one boundary mass (ZOIB, Beta-Binomial).

8. **Umlauf, N., & Kneib, T. (2018). *A Primer on Bayesian Distributional Regression.* Statistical Modelling, 18(3–4), 219–247.** (`References_PDF/umlauf2018bayesian.pdf`)
   - **Summary:** Establishes structured Bayesian priors and MCMC/posterior-predictive inference for distributional regression — directly laying the groundwork for the follow-on doctoral phase (Bayesian SSDR on the reusable Perambalur dataset).

9. **Wood, S. N. (2003). *Thin Plate Regression Splines.* JRSS-B, 65(1), 95–114.**
   - **Summary:** Low-rank isotropic thin-plate splines (TPRS) avoiding manual knot placement in 2D geographic space — implemented verbatim in `Code/src/ssdr/splines.py` (`ThinPlateSplineBasis`, order `m=2`) for Perambalur `(lat, lon)`.

10. **McCullagh, P. (1980). *Regression Models for Ordinal Data.* JRSS-B, 42(2), 109–127.**
    - **Summary:** Derives the proportional-odds Cumulative Link Model $P(Y \le c \mid \eta) = \sigma(\tau_c - \eta)$ — implemented in `CumulativeLinkHead` with strictly increasing cutpoints.

### Category C: Uncertainty Quantification & Proper Scoring Rules

11. **Gneiting, T., & Raftery, A. E. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA, 102(477), 359–378.**
    - **Summary:** Proves that point metrics (accuracy, MSE) fail to assess full predictive distributions; mandates strictly proper rules (NLL, RPS, Brier, CRPS) — all implemented in `Code/src/ssdr/distributions.py`.

12. **Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). *Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles.* NeurIPS 30.** (`References_PDF/lakshminarayanan2017ensembles.pdf`)
    - **Summary:** Shows that $M$ independently seeded networks optimize predictive calibration and separate *aleatoric* variance from *epistemic* disagreement — implemented in `SSDRDeepEnsemble` (with law of total variance + ordinal mutual information).

### Category D: Multimodal Learning

13. **Xu, P., Zhu, X., & Clifton, D. A. (2023). *Multimodal Learning With Transformers: A Survey.* IEEE TPAMI, 45(10), 12113–12132.** (`References_PDF/xu2023multimodal.pdf`)
    - **Summary:** Reviews early, middle, and late Transformer fusion, cross-modal attention, and missing-modality robustness. Highlights why unconstrained multimodal fusion fails under modality dominance and lacks covariate identifiability — precisely the gap closed by `MultiModalityPHO`.

### Category E: Crop Disease Vision & Regional Grounding

14. **Hughes, D. P., & Salathé, M. (2015). *PlantVillage.* `arXiv:1511.08060`.** (`References_PDF/hughes2015plantvillage.pdf`)
    - **Role:** 3,852 maize images (4 disease/healthy classes) on uniform lab backgrounds. Strictly **classification pretraining only** — NOT severity, NOT field imagery.

15. **Singh, D. et al. (2020). *PlantDoc.* ACM CoDS-COMAD, 249–253.** (`References_PDF/singh2020plantdoc.pdf`)
    - **Role:** Natural-background web field images for domain-shift robustness evaluation (classification only, not severity).

16. **Ahmad, A., Saraswat, D., El Gamal, A., & Johal, G. (2021). *CD&S Dataset.* `arXiv:2110.12084`.** (`References_PDF/ahmad2021cds.pdf`)
    - **Role:** Field handheld maize imagery from Purdue, USA (2,112 raw images; **515 Northern Leaf Spot images with verified ordinal severity grades 1–5**). Primary Track 1 ordinal severity benchmark.

17. **Wiesner-Hanks, T. et al. (2018). *Cornell NLB Field Dataset.* BMC Research Notes, 11:440.**; **DeChant, C. et al. (2017). *Phytopathology*, 107(11), 1426–1432.**; **Wiesner-Hanks, T. et al. (2019). *Frontiers in Plant Science*, 10:1550.**
    - **Role:** 18,222 field maize images with 105,705 lesion annotations (proxy severity), plus UAV/crowdsourced detection scale-up.

18. **Islam, M. M. et al. (2023). *DeepCrop.* Journal of Agriculture and Food Research, 14, 100764.**
    - **Role:** Illustrates typical single-modality point-classification crop web apps lacking severity distributions, weather/soil identifiability, and epistemic UQ.

19. **TNAU (2018). *District Agriculture Plan: Perambalur District.***
    - **Role:** Primary regional agronomic baseline for Perambalur district (Veppanthattai, Perambalur, Alathur blocks), complemented by `Reports/regional_study_profile.md` (TNAU sowing windows, hybrids, diseases, and Fall Armyworm confounder).
