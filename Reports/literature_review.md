# Literature Review & Annotated Bibliography

Last updated: 2026-12-22
Aligned with `Overleaf/references.bib` (24 entries; 22 core papers plus `Wood2017` and `Bishop1994`) and `References_PDF/` (11 verified open-access PDFs).

## 1. Taxonomy

| Category | BibTeX Keys | Role |
| --- | --- | --- |
| SSDR & Orthogonalization | `Ruegamer2024`, `rugamer2023pho`, `rugamer2023deepregression`, `kook2024deeptrafo`, `rugamer2024functional`, `kopper2021pem` | Semi-structured predictors, ONO/PHO, additive fusion, functional and survival extensions |
| Distributional Regression & Splines | `Rigby2005`, `stasinopoulos2018gamlss`, `umlauf2018bayesian`, `wood2003tprs`, `Wood2017`, `mccullagh1980ordinal` | Parametric densities, penalized splines, thin-plate splines, ordinal cumulative link, Bayesian roadmap |
| Uncertainty & Scoring Rules | `gneiting2007proper`, `lakshminarayanan2017ensembles`, `Bishop1994` | Proper scoring rules (NLL, RPS, Brier, CRPS), deep ensembles, variance decomposition |
| Multimodal Learning | `xu2023multimodal` | Vision-language-tabular fusion patterns and missing-modality handling |
| Crop Disease & Regional Context | `hughes2015plantvillage`, `singh2020plantdoc`, `islam2023deepcrop`, `ahmad2021cds`, `wiesnerhanks2018nlb`, `dechant2017nlb`, `wiesnerhanks2019aerial`, `tnau2018perambalur` | Lab vs. field datasets, ordinal/lesion targets, Perambalur baseline |

## 2. Comparison Matrix

| Paper | Target | Modalities | Distribution | Orthogonalization | Field Data | UQ / Calibration |
| --- | --- | --- | --- | --- | --- | --- |
| Rügamer et al. (2024) | Continuous | Tab + Img + Txt | Parametric | ONO | Real (Airbnb) | Conditional dist. |
| Rügamer (2023, ICML) | General | Tab + DNN | Parametric | PHO / PHOGAM | Benchmarks | Post-hoc exact |
| Rügamer et al. (2023, JSS) | General | Tab + CNN/MLP | `deepregression` | ONO | Multi-domain | Conditional dist. |
| Kook et al. (2024, JSS) | Ordinal / cont. | Tab + DNN | Transformation | ONO | Multi-domain | Full CDF |
| Rigby & Stasinopoulos (2005) | General (LSS) | Tabular | GAMLSS | Additive | Real tabular | Full density |
| Umlauf & Kneib (2018) | General | Tab / spatial | Bayesian DR | MCMC priors | Spatial / ecol. | Posterior pred. |
| Lakshminarayanan et al. (2017) | Class / reg. | DNN | Gaussian / softmax | N/A | Vision | Deep ensembles |
| Hughes & Salathé (2015) | Class | Image | Softmax | N/A | Lab | None |
| Singh et al. (2020) | Class | Image | Softmax / det. | N/A | Web field | None |
| Ahmad et al. (2021, CD&S) | Ordinal 1–5 (NLS) | Image | Softmax / CNN | N/A | Purdue field | None |
| Wiesner-Hanks et al. (2018) | Lesion vectors (NLB) | Image | Detection | N/A | Cornell field | None |
| **This repo** | **Ordinal 1–5, count 0–m, ZOIB [0,1]** | **Tab + Spatial + DOY + Img + Txt** | **CLM, Beta-Binomial, ZOIB** | **ONO + `MultiModalityPHO` + TS** | **Two-track (CD&S + Perambalur)** | **5-seed ensemble + proper scores** |

## 3. Paper Notes

### SSDR & Orthogonalization

- **Rügamer, Kolb, & Klein (2024).** *Semi-Structured Distributional Regression.* The American Statistician, 78(1), 88–99 (`10.1080/00031305.2022.2164054`, `References_PDF/rugamer2024ssdr.pdf`).
  Fits each parameter $\theta_k$ of a parametric distribution with an additive sum of linear terms, penalized splines, and neural trunks. Uses an in-network orthogonalization layer (QR projection) and Demmler-Reinsch orthogonalization (DRO) to convert target degrees of freedom to penalties $\lambda$. Relevant here because we swap Gaussian price likelihoods for ordinal Cumulative Link, Beta-Binomial, and ZOIB heads. Online QR breaks on rank-deficient batches, collapses when $b \le p$, and leaks across test batches if left active at eval time.

- **Rügamer (2023).** *A New PHO-rmula for Improved Performance of Semi-Structured Networks.* ICML 2023, PMLR 202, 29291–29305 (`References_PDF/rugamer2023pho.pdf`).
  Trains the multimodal network unconstrained, then accumulates $H = X^\top X$ and $s = X^\top \zeta$ over the training set, solves $\alpha = (H + \lambda K)^+ s$, and shifts $\alpha$ into the structured coefficients. Total predictions stay exact and independent of test batch size. Basis for `PostHocOrthogonalizer` and `MultiModalityPHO`.

- **Rügamer et al. (2023).** *deepregression.* JSS, 105(2), 1–31 (`10.18637/jss.v105.i02`).
  Reference R/TensorFlow package combining `mgcv` syntax and Keras layers. Both `deepregression` and `deeptrafo` were archived on CRAN in Feb 2026; porting to PyTorch 2.x lets us pair `timm`/`transformers` backbones with float32 SVD/PHO and custom severity heads.

- **Kook et al. (2024).** *deeptrafo.* JSS, 111(10), 1–36 (`10.18637/jss.v111.i10`).
  Extends semi-structured neural predictors to conditional transformation models, including ordinal cumulative link heads with monotonic cutpoints.

- **Rügamer, Liew, Altai, & Stöcker (2024).** *A Functional Extension of Semi-Structured Networks.* NeurIPS 2024 (`arXiv:2410.05430`, `References_PDF/rugamer2024functional.pdf`).
  Relevant future direction for modeling continuous daily weather curves directly instead of 7/14/30-day rolling summaries.

- **Kopper et al. (2021).** *Semi-Structured Deep Piecewise Exponential Models.* `arXiv:2011.05824` (`References_PDF/kopper2021pem.pdf`).
  Applies SSDR to survival outcomes; transferable to time-to-disease-onset if multi-visit plot data become available.

### Distributional Regression & Splines

- **Rigby & Stasinopoulos (2005)** (`JRSS-C`, 54(3), 507–554) and **Stasinopoulos, Rigby, & De Bastiani (2018)** (`Statistical Modelling`, 18(3–4), 248–273).
  Parameterizes location, scale, skewness, and kurtosis as additive smooth functions. Motivates modeling variance, overdispersion, and zero/one mass alongside the mean.

- **Umlauf & Kneib (2018).** *A Primer on Bayesian Distributional Regression.* `Statistical Modelling`, 18(3–4), 219–247 (`References_PDF/umlauf2018bayesian.pdf`, Univ. of Innsbruck WP 2017-13).
  Covers structured priors and MCMC/posterior predictive inference; baseline reference for future Bayesian SSDR work.

- **Wood (2003).** *Thin Plate Regression Splines.* `JRSS-B`, 65(1), 95–114.
  Low-rank isotropic 2D splines without manual knot placement. Implemented in `Code/src/ssdr/splines.py` (`ThinPlateSplineBasis`, order `m=2`).

- **McCullagh (1980).** *Regression Models for Ordinal Data.* `JRSS-B`, 42(2), 109–127.
  Proportional-odds cumulative link model $P(Y \le c \mid \eta) = \sigma(\tau_c - \eta)$. Implemented in `CumulativeLinkHead`.

### Uncertainty & Scoring

- **Gneiting & Raftery (2007).** *Strictly Proper Scoring Rules, Prediction, and Estimation.* `JASA`, 102(477), 359–378.
  Defines strictly proper rules (NLL, RPS, Brier, CRPS) used across `Code/src/ssdr/distributions.py`.

- **Lakshminarayanan, Pritzel, & Blundell (2017).** *Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles.* NeurIPS 30 (`References_PDF/lakshminarayanan2017ensembles.pdf`).
  Multi-seed ensembles separate aleatoric variance from epistemic disagreement; implemented in `SSDRDeepEnsemble`.

### Multimodal Learning

- **Xu, Zhu, & Clifton (2023).** *Multimodal Learning With Transformers: A Survey.* `IEEE TPAMI`, 45(10), 12113–12132 (`References_PDF/xu2023multimodal.pdf`).
  Reviews early, middle, and late fusion and missing modalities. Notes identifiability and modality-dominance issues that PHO addresses for tabular covariates.

### Crop Disease Datasets & Regional Context

- **Hughes & Salathé (2015).** *PlantVillage.* `arXiv:1511.08060` (`References_PDF/hughes2015plantvillage.pdf`). 3,852 lab-background maize images (classification only, not severity).
- **Singh et al. (2020).** *PlantDoc.* ACM CoDS-COMAD, 249–253 (`References_PDF/singh2020plantdoc.pdf`). Natural-background scraped field images for classification robustness checks.
- **Ahmad et al. (2021).** *CD&S Dataset.* `arXiv:2110.12084` (`References_PDF/ahmad2021cds.pdf`). Handheld Purdue ACRE maize imagery (2,112 original frames). The OSF `Dataset_Severity` subset (`s6ru5`) contains 1,077 Northern Leaf Spot (NLS) photos rated 1–5 (1,074 unique after SHA-256 dedup; 515 in an earlier subset cited in the preprint).
- **Wiesner-Hanks et al. (2018)** (`BMC Res. Notes` 11:440), **DeChant et al. (2017)** (`Phytopathology` 107:1426–1432), **Wiesner-Hanks et al. (2019)** (`Front. Plant Sci.` 10:1550, `References_PDF/wiesnerhanks2019aerial.pdf`). 18,222 Cornell NLB field images with 105,705 lesion annotations, plus aerial detection.
- **Islam et al. (2023).** *DeepCrop.* `J. Agric. Food Res.` 14:100764. Representative lab-image classification app lacking severity distributions and uncertainty estimates.
- **TNAU (2018).** *District Agriculture Plan: Perambalur District.* Baseline cropping, soil, and block reference (`Perambalur`, `Veppanthattai`, `Alathur`).
