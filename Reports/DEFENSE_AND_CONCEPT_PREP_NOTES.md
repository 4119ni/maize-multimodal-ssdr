# Defense & Concept Notes

Concise reference matching commit `5f2370b` (`https://github.com/4119ni/maize-multimodal-ssdr`). Every metric below comes from `Experiments/metrics/`.

## Summary

Most plant-disease vision models predict a single nominal class on lab images. Here we port Semi-Structured Distributional Regression (SSDR; Rügamer, Kolb, & Klein 2024) to PyTorch 2.x for ordinal, count, and proportional targets. Structured additive terms (linear covariates, penalized cubic B-splines, cyclic DOY splines, 2D thin-plate splines) sit alongside pretrained vision and text trunks. Post-Hoc Orthogonalization (PHO; Rügamer 2023) removes overlap between deep predictions and the structured design matrix after training, keeping covariate effects identifiable and inference independent of batch size. Multi-seed ensembles split variance into aleatoric and epistemic components.

## Mapping from Rügamer et al. (2024) Airbnb Example

| Modality | Airbnb Benchmark | Maize SSDR | Implementation |
| --- | --- | --- | --- |
| Tabular | Rooms, beds, amenities | Leaf color traits (App 1); weather, soil (App 2) | Linear + `BSplineBasis` |
| Spatial | City lat/lon | Perambalur grid (`10.90–11.50°N, 78.67–79.50°E`) | `ThinPlateSplineBasis` (Wood 2003) |
| Calendar | Day of year | DOY `0–365` | `CyclicBSplineBasis` (`period=365`) |
| Vision | Listing photos | Field maize leaves | Frozen-BN `timm` backbones + PHO |
| Text | Listing text | IMD GKMS bulletins / abstracts | `all-MiniLM-L6-v2` embeddings |
| Likelihood | Skewed continuous price | Ordinal 1–5, count `0–m`, proportion `[0,1]` | `CumulativeLinkHead`, `BetaBinomialHead`, `ZOIBHead` |

## Core Mechanics

- **Why orthogonalize:** Concatenating weather or leaf-color features with a neural embedding lets the neural trunk absorb the structured signal, leaving linear/spline coefficients unidentifiable.
- **ONO vs. PHO:** Online SVD orthogonalization (`OnlineOrthogonalizationCell`) collapses when mini-batch size `b <= p + 1` (observed in Track 1 stress test at `b=32 <= 41`: `QWK 0.5490 / RPS 0.5887`). `PostHocOrthogonalizer` trains unconstrained, accumulates `H = X^T X` and `s = X^T zeta` in `float64` over the training split, solves `alpha = (H + K)^+ s`, and shifts `X * alpha` into the structured predictor (`QWK 0.7146 / RPS 0.4239`, matching unorthogonalized predictions while keeping inference batch-independent).
- **`MultiModalityPHO`:** Parallel mode orthogonalizes each modality against `X_struct`; hierarchical mode also projects lower-priority modalities (e.g., text) orthogonal to higher-priority residuals (e.g., image) to prevent double-counting.
- **Splines & DRO:** All scalers, knots, and Demmler-Reinsch penalties fit only on the training fold. On `perambalur_grid.csv`: TPS `df=1.50, lambda=0.0160`; cyclic DOY `df=3.50, lambda=3.2106`.
- **Heads & calibration:** `CumulativeLinkHead` enforces ordered cutpoints via `softplus` increments (McCullagh 1980). `BetaBinomialHead` models overdispersed counts `0..m` via `lgamma`. `ZOIBHead` handles exact `0` and `1` proportions. `TemperatureScaler` fits a scalar `T > 0` on validation predictors without changing ordinal rank.
- **Uncertainty:** `M`-seed deep ensembles decompose variance via `Var(Y) = E_m[Var(Y|theta_m)] + Var_m(E[Y|theta_m])`. Metrics follow Gneiting & Raftery (2007): NLL, RPS, Brier, CRPS, ECE, plus QWK.

## Verified Numbers

- **Tests (`Code/tests/test_ssdr.py`):** 15/15 passing.
- **App 1 (`CD&S` NLS, OSF `s6ru5`, 1,077 files -> 1,074 unique SHA-256 / 1,073 dHash64 groups, nested 5-fold Group CV):**
  - EXIF GPS: 1,077/1,077 inside `40.472947–40.473206°N, -86.993142 to -86.993033°W` (Purdue ACRE, IN, USA), dates `2020-07-15` (`n=171`) and `2020-07-19` (`n=906`).
  - `SSDR_MM_LeafColor+Fused3_PHO_NestedTS`: `QWK=0.8692`, `MAE=0.3296`, `RPS=0.2497`, `NLL=0.8134`, `Brier=0.4728`, `ECE=0.1140`, `1,068/1,074` (99.4%) within 1 grade, `max_pho_residual=1.34e-04`, `inv_err=1.48e-05`, color `86.53%` / vision residual `13.47%`.
  - Baselines: `LogisticRegression` `NLL=0.7683, ECE=0.0621, QWK=0.8410`; `CatBoost` `Brier=0.4381, ECE=0.0511, QWK=0.8254`; `XGBoost` `Acc=0.6825, QWK=0.8348`.
- **App 2 (Perambalur 4-API, `N=7,220`, 31 features, 2025 test `n=1,436`, leaf-wetness proxy):**
  - Count `0–7`: `SSDR_MultiAPI_BetaBinomial_1Seed` `CRPS=1.1411`, `RMSE=1.9888` (`5Seed`: `1.1423`, `NLL=2.0168`) vs. trees `1.3058–1.3925`.
  - Ordinal `0–4`: `SSDR_MultiAPI_GAM_CLM_5Seed_TS` `NLL=1.4273`, `RPS=0.5672`, `Brier=0.7409`, `ECE=0.0603`, `MAE=0.8586` (`LogisticRegression` `QWK=0.4037`).
  - Satellites: 894 full-year Sentinel-2 `44PKT` scenes (`58.5%` >40% cloud; Nov: 4 clear <20% cloud) vs. 229 Sentinel-1 RTC scenes (Nov: 18). Orbit-92 SAR ablation: `SSDR` neutral (`CRPS 1.1423 -> 1.1438`), `RandomForest` improved (`1.3337 -> 1.3169`).
- **App 3 (Europe PMC + IMD + iNat/GBIF):**
  - 60 abstracts + IMD Bulletin No. `75/2026` (`18.12.2026`, Rice and Cattle) with `all-MiniLM-L6-v2`: 12/12 top-3 topic match.
  - iNat/GBIF presence-only audit: Perambalur (`32493`) = 0; TN (`6842`) = 15 FAW, 22 *Zea mays*; India = 95+6 FAW, 0 fungal maize pathogens.
- **Earlier smoke/stress runs:**
  - Track 1 synthetic (`N=1,200`): `MultiModalityPHO` 5-seed + TS `NLL=1.1616, RPS=0.3738, QWK=0.7504`, `PHO res=1.44e-04`, `b=1 vs 32 = 1.19e-07`, variance shares `36.02% / 41.93% / 22.05%`.
  - T4 smoke test (NB03, `n=160`, `b=16`): `340.77 MB` peak VRAM, `PHO res=5.68e-06`, batch invariance `3.73e-08`.

## Likely Questions & Concise Answers

- **Why didn't you join CD&S images to Perambalur weather?** EXIF GPS puts all 1,077 CD&S frames in West Lafayette, Indiana (`40.47°N, -86.99°W`). Joining them to Tamil Nadu weather (`11.23°N, 78.88°E`) would be invalid.
- **Why not join CD&S to Indiana weather instead?** All 1,077 frames fall on only 2 dates (`2020-07-15` and `2020-07-19`), so weather collapses to a binary date indicator.
- **Why did `LogisticRegression` beat CLM on NLL (`0.7683` vs. `0.8134`)?** Proportional-odds CLM shares one slope vector across all 4 thresholds, giving stronger ordinal agreement (`QWK 0.8692`, `MAE 0.3296`) at the cost of slight multiclass probability flexibility.
- **Why did Sentinel-1 SAR leave SSDR CRPS unchanged?** Two reasons: the App 2 target is an atmospheric leaf-wetness proxy already captured by ERA5-Land, and Orbit-92 sampling yielded sparse 2024–2025 coverage (`8` and `4` rows).
- **What is new beyond Rügamer et al. (2024)?** PyTorch 2.x port with ordinal CLM, Beta-Binomial, and ZOIB heads; parallel/hierarchical `MultiModalityPHO` with frozen-BN adapters; nested temperature scaling and ensemble variance decomposition; and audited Track 1 / Track 2 real-data evaluations.
