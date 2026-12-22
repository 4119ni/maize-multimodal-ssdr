# Beginner Guide & Viva Cheat Sheet

Project: Multimodal Semi-Structured Distributional Regression (SSDR) for Maize Disease Severity
Repo: https://github.com/4119ni/maize-multimodal-ssdr (metrics verified from `Experiments/metrics/`)
Updated: 2026-12-22

---

## 1. Short Summary (What to Say First)

Most crop-disease models predict a single label ("Grade 3") on clean lab backgrounds. In real scouting, you want calibrated probabilities across ordered grades (`1–5`), honest uncertainty when a leaf is ambiguous, and a way to keep simple agronomic features (color, weather, soil) interpretable alongside deep vision or text networks.

We built a PyTorch 2.x implementation of **SSDR** (following Rügamer, Kolb, & Klein 2024) and ran three separate real-data studies without mixing continents:

1. **App 1 — Purdue CD&S field photos (`n=1,074` unique, US):** Northern Leaf Spot (NLS) grades 1–5 from OSF `s6ru5`. Combines leaf-color B-splines (excess green, chlorosis, necrosis) with frozen `ResNet-18`, `EfficientNet-B0`, and `ViT-Tiny` features via Post-Hoc Orthogonalization (PHO) and an ordinal Cumulative Link head. Nested 5-fold grouped CV: `QWK=0.8692`, `MAE=0.3296`, `99.4%` within 1 grade (`1,068/1,074`).
2. **App 2 — Perambalur weather-risk case study (`N=7,220` rows, India, 2021–2025):** Combines NASA POWER AG, Open-Meteo ERA5-Land, NASA POWER satellite wetness/cloud/PAR, and ISRIC SoilGrids 250 m WCS to forecast next-7-day leaf-wetness days (an atmospheric risk proxy, not field disease). On unseen 2025 data (`n=1,436`), Beta-Binomial SSDR beats tree baselines on CRPS (`1.1411` vs. `1.3058–1.3925`), and ordinal GAM-CLM cuts ECE (`0.0603`, 57–85% lower).
3. **App 3 — Literature indexing & data-gap audit:** `all-MiniLM-L6-v2` indexes 60 maize-disease Europe PMC abstracts (12/12 top-3 topic match) plus live IMD GKMS Bulletin No. `75/2026` (Rice and Cattle). iNaturalist/GBIF return 0 records in Perambalur and 0 fungal maize pathogen photos across India.

---

## 2. Step-by-Step Story (What We Built & Bugs We Fixed)

1. **Coordinate check:** Legacy Drive `locations.csv` and `Data/Weather/NASA_POWER/*` turned out to be in Andhra Pradesh (`15–18°N, 79–83°E`), not Perambalur (`10.90–11.50°N, 78.67–79.50°E`). Those files were quarantined and fresh Perambalur data were pulled for the 3 focus blocks (`Perambalur`, `Veppanthattai`, `Alathur`) plus town center (`PBL_CTR`).
2. **EXIF GPS check on CD&S:** Every one of the 1,077 OSF `CD&S/Dataset_Severity` photos carries GPS inside `40.472947–40.473206°N, -86.993142 to -86.993033°W` (Purdue ACRE, Indiana, USA) on just two dates: `2020-07-15` (`n=171`) and `2020-07-19` (`n=906`). That barred joining them to Tamil Nadu weather (wrong continent) and also warned against treating Purdue weather as a per-photo predictor (only 2 dates).
3. **Duplicate catch inside CD&S:** SHA-256 and perceptual dHash64 (`Hamming <= 4`) found 3 exact byte duplicates (`1,077 -> 1,074`) and 1 near-duplicate (`1,073` groups). Grouping CV folds by dHash keeps duplicates out of opposite train/test folds.
4. **CLM extreme-class collapse fix:** On the 100-photo pilot, an unregularized 64-unit MLP pushed logits past the initial cutpoints so the confusion matrix predicted only Grade 1 and Grade 5. Initializing cutpoints wider (`[-1.8, -0.6, 0.6, 1.8]`), using PCA + L2 proportional-odds regression, and switching to grouped 5-fold CV recovered all 5 grades.
5. **ONO collapse stress test:** On a synthetic 3-modality test (`N=1,200`) with small batches (`b=32 <= p+1=41`), online SVD orthogonalization collapsed to `QWK=0.5490 / RPS=0.5887`. Switching to PHO kept `QWK=0.7146 / RPS=0.4239` (5-seed + TS: `NLL=1.1616, RPS=0.3738, QWK=0.7504`).
6. **SoilGrids zeros & macOS `libomp` crash:** ISRIC WCS encodes urban/water nodata as `0` (not `-32768`); masking `raw_val <= 0` to `bbox_mean` with `is_bbox_mean_fallback` fixed texture sums to `99.93–100.05%`. Importing PyTorch with XGBoost/LightGBM/CatBoost segfaulted on macOS `libomp`, so tree baselines run in a torch-free subprocess (`Code/baselines/_tree_worker.py`).
7. **Satellite cloud cover & SAR:** Full-year Sentinel-2 `44PKT` (`894` scenes, 2021–2025) is `58.5%` >40% cloud (`54–78%` May–Dec; November has only 4 clear <20% scenes vs. 18 Sentinel-1 RTC scenes out of 229). Causal Orbit-92 SAR (`22` dates, `88` rows) stayed neutral for SSDR (`CRPS 1.1423 -> 1.1438`) and slightly helped `RandomForest` (`1.3337 -> 1.3169`).
8. **Text & biodiversity audits:** Tightening Europe PMC queries replaced off-topic reviews with 60 maize-disease abstracts. Live IMD Bulletin `75/2026` covered Rice and Cattle (not maize), showing why crop filtering is required. iNaturalist/GBIF confirmed 0 public Perambalur maize photos and 0 India fungal maize pathogen photos.

---

## 3. Plain-English Term Reference

| Term | Plain Meaning | Example / Analogy | Our Number |
| --- | --- | --- | --- |
| SSDR | Hybrid model adding interpretable curves and neural nets to predict a full distribution | Weather rule + radar image -> "70% chance of rain" | App 1 `QWK=0.8692`; App 2 `CRPS=1.1411` |
| GAMLSS | Classical stats model predicting mean, spread, and shape with smooth curves | Predicting commute average and variance | Basis for our distributional heads |
| Structured / unstructured branches | Tabular features (color, weather) vs. raw images or text | Lab sheet vs. X-ray | App 1 color `86.53%`, vision residual `13.47%` |
| B-spline | Smooth curve built from overlapping local polynomials | Bending a ruler smoothly along data | `SSDR_StructColor_GAM_CLM` `ECE=0.0345` |
| Cyclic B-spline | B-spline wrapped around so Dec 31 matches Jan 1 | Turning a paper strip into a loop | DOY `period=365`, `df=3.50`, `lambda=3.2106` |
| Thin-Plate Spline (TPS) | Smooth 2D surface over latitude and longitude | Gently draping a sheet over a map | Perambalur grid `df=1.50`, `lambda=0.0160` |
| ONO | Orthogonalization layer run per mini-batch during training | Removing duplicate notes one page at a time | Collapses when `b=32 <= 41` (`QWK=0.5490`) |
| PHO | Post-Hoc Orthogonalization run once after training on full `X_train` | Removing duplicate notes after reading the full draft | App 1 `max_pho_residual=1.34e-04`, `inv_err=1.48e-05` |
| `MultiModalityPHO` | Extends PHO to image + text + tabular branches (parallel or hierarchical) | Each extra input only adds what earlier ones missed | Track 1 shares: `36.02% / 41.93% / 22.05%` |
| Variance attribution | Share of total predictor variance from each branch | Splitting credit across inputs | App 1: color `86.53%`, vision `13.47%` |
| Cumulative Link (`CLM`) | Ordinal model with ordered thresholds and one shared slope | Rating severity 1 to 5 respecting order | App 1 `QWK=0.8692`, `99.4%` within 1 grade |
| Beta-Binomial | Distribution for counts `0..m` allowing extra spread (overdispersion) | Counting rainy days in a 7-day week | App 2 `CRPS=1.1411` (`12.5–18.0%` below trees) |
| ZOIB | Zero-One-Inflated Beta for proportions `[0,1]` with exact 0s and 1s | Leaf area infected when healthy leaves = 0.0 exactly | Unit-tested; ready for `Cornell NLB` |
| Temperature scaling | Dividing logits by one positive number `T` to tune confidence | Adjusting thermometer calibration without reordering | App 1 mean nested `T*=0.8551` |
| Nested CV | Fitting calibration `T*` on an inner split inside each outer train fold | Practicing on mock exams before the real test | App 1 5-fold outer / 5-fold inner split |
| `StratifiedGroupKFold` | Balanced folds that keep grouped near-duplicates together | Keeping twins in the same split | 1,073 dHash64 groups in App 1 |
| SHA-256 / dHash64 | Exact file fingerprint / near-duplicate visual fingerprint | Checking identical vs. nearly identical photos | Caught 3 exact + 1 near-duplicate in CD&S |
| ExG, chlorosis, necrosis | Excess green, yellow, and brown pixel fractions on a leaf | Simple biology features from RGB/HSV | Pilot G1->G5 chlorotic `0.0057 -> 0.1122` |
| `ResNet-18` / `EffNet-B0` / `ViT-Tiny` | Two CNNs and a small Vision Transformer extracting visual features | Local texture readers vs. whole-leaf attention | Frozen-BN; fused beats each individually on QWK |
| NLL | Negative log-likelihood; lower means higher probability on the true class | Penalizes confident wrong guesses heavily | App 1 `Logistic 0.7683` vs. `CLM 0.8134` |
| RPS / Brier | Squared probability errors; RPS respects class order | Closer guesses hurt less under RPS | App 1 `CLM RPS=0.2497`; App 2 `0.5672` |
| CRPS | Continuous Ranked Probability Score for full numeric/count forecasts | Generalizes MAE to probability curves | App 2 `1.1411` vs. trees `1.3058–1.3925` |
| ECE | Gap between predicted confidence and actual accuracy | If you say 80% sure, are you right 80% of the time? | App 2 `0.0603`; App 1 `CLM 0.1140` vs. `CatBoost 0.0511` |
| QWK | Quadratic Weighted Kappa for ordinal agreement (`-1` to `1`) | Big misses (1 vs 5) penalized `16x` more than 1 vs 2 | App 1 `0.8692` (top of 18 models) |
| MAE | Average absolute grade/day error | Off by 0.33 grades on average | App 1 `0.3296`; App 2 `0.8586` (ord.) / `1.6484` (cnt.) |
| Aleatoric vs. epistemic | Irreducible noise vs. disagreement across ensemble seeds | Foggy photo vs. model never saw this case | App 1: `0.5340` vs. `0.0653` |
| ERA5-Land | Gridded historical climate reanalysis (dew point, soil moisture, ET0) | Reconstructed daily weather map | `7,304` Perambalur rows, 0 missing |
| SoilGrids WCS | 250 m soil maps (clay, silt, sand, pH, carbon, CEC, bulk density) | Satellite + survey soil profile | Closure `99.93–100.05%` after zero fix |
| Dew-point depression | `T - Tdew`; small values mean dew forms easily on leaves | Warm muggy night -> wet leaves | Core trigger (`<= 4 C`) in App 2 proxy |
| Sentinel-2 / NDVI / EVI | Optical satellite (10 m) measuring greenness; blocked by clouds | Camera in orbit | `894` scenes, `58.5%` >40% cloud |
| Sentinel-1 SAR (`VV`, `VH`, `RVI`) | C-band radar seeing through clouds | Flashlight that ignores rain clouds | `229` scenes; Nov `18` vs. S2 `4` |
| `all-MiniLM-L6-v2` / cosine sim | Small sentence Transformer converting text to 384-d vectors | Measuring topic closeness by angle | `12/12` top-3 topic match |
| Fall Armyworm (`FAW`) | *Spodoptera frugiperda* pest chewing holes that mimic blight | Look-alike damage on leaves | Needs `faw_present` flag in field data |
| Two-Track Protocol | Rule separating US leaf datasets from Indian weather data | Never join apples in Indiana to rain in Tamil Nadu | Verified via EXIF GPS on 1,077/1,077 files |

---

## 4. Tough Questions & Direct Answers

1. **Why are the leaf photos from Indiana instead of Perambalur?** Because public biodiversity APIs (iNaturalist/GBIF) have 0 maize photos in Perambalur and 0 fungal maize pathogen photos in all of India. Keeping Purdue CD&S separate avoids fake cross-continent joins.
2. **Why do all 1,077 CD&S photos only cover 2 dates?** That is how Purdue collected the plot (`2020-07-15` and `2020-07-19`). We checked `exif_datetime` before adding weather so we would not pass off a 2-date flag as weather modeling.
3. **Why did `LogisticRegression` beat SSDR CLM on NLL (`0.7683` vs. `0.8134`)?** CLM enforces one shared slope across all 4 grade boundaries, which improved ordinal ranking (`QWK 0.8692`, `MAE 0.3296`) while giving slightly less per-class flexibility than unconstrained 4-class logistic regression.
4. **Why did `CatBoost` beat CLM on ECE (`0.0511` vs. `0.1140`)?** Same reason plus tree leaf probabilities; note our color-only GAM-CLM actually had the lowest ECE of all (`0.0345`), so the gap comes from the high-dimensional fused vision vector.
5. **Isn't App 2 just weather forecasting, not disease?** Yes — we label it an *environmental leaf-wetness risk proxy*, not measured lesion severity. It tests SSDR's Beta-Binomial and cyclic spline mechanics on real multi-API weather time series.
6. **Why didn't Sentinel-1 SAR improve SSDR CRPS?** The App 2 target is atmospheric (already captured by ERA5-Land), and Orbit-92 only yielded 8 rows in 2024 and 4 in 2025. SAR's clear benefit here is cloud-free coverage (18 Nov scenes vs. 4 clear S2 scenes).
7. **Why not just use XGBoost everywhere?** On App 1, SSDR beat XGBoost on QWK (`0.8692` vs. `0.8348`) and MAE (`0.3296` vs. `0.3464`). On App 2, Beta-Binomial SSDR beat XGBoost by 14.6% on CRPS (`1.1411` vs. `1.3359`) and CLM cut ECE from `0.2993` to `0.0603`.
8. **How do you know there is no data leakage?** Exact SHA-256 + dHash64 grouping on CD&S, nested inner-val temperature scaling, `.shift(1)` lags and strict 2021–23/24/25 year split on App 2, `allow_exact_matches=False` backward `merge_asof` on SAR, and keyword quarantine on treatment-heavy papers.
9. **Why is `CD&S` called NLS here instead of NLB?** `Dataset_Severity` on OSF (`s6ru5`) contains **Northern Leaf Spot** (NLS) severity grades 1–5; **Cornell** hosts Northern Leaf Blight (NLB).
10. **What did fixing the CLM collapse teach you?** Visually inspecting the confusion matrix matters — `QWK` looked okay (`0.667`) even when the model only predicted Grade 1 and Grade 5.
11. **Why freeze vision backbones?** With ~690 training images per inner fold, frozen embeddings avoid overfitting and keep GPU memory small (`340.77 MB` on T4 smoke run). Fine-tuning `ResNet-50`/`ViT-Small` is a clear next test.
12. **What makes this different from Rügamer (2024)?** PyTorch 2.x implementation (since R `deepregression` was archived on CRAN in Feb 2026), ordinal/count/ZOIB heads, frozen-BN adapters, parallel/hierarchical `MultiModalityPHO`, nested calibration, and real-data checks with negative results reported.
13. **What is missing for a top-tier journal paper?** Paired bootstrap CIs / Diebold-Mariano p-values, a second US site (`Cornell NLB` with `ZOIBHead`), and a leave-one-date-out CD&S check (`2020-07-15` vs. `2020-07-19`).

---

## 5. One-Page Quick Reference

- **Repo:** `https://github.com/4119ni/maize-multimodal-ssdr` · **Tests:** `15/15` passing · **Notebook:** `Colab/05_Real_India_Maize_Application/` (`9/9` executed) · **Dashboard:** `Experiments/perambalur_maize_decision_dashboard.html`
- **App 1 (`CD&S` NLS, `n=1,074` unique / `1,073` groups, nested 5-fold Group CV):**
  - GPS: `40.472947–40.473206°N, -86.993142 to -86.993033°W` · Dates: `2020-07-15` (171), `2020-07-19` (906) · Duplicates caught: 3 exact + 1 near
  - Best QWK/MAE: `SSDR_MM_LeafColor+Fused3_PHO_NestedTS` (`QWK=0.8692`, `MAE=0.3296`, `99.4%` within 1 grade, `PHO res=1.34e-04`, `inv_err=1.48e-05`, color `86.53%` / vision `13.47%`)
  - Trade-offs: `LogisticRegression` `NLL=0.7683`, `CatBoost` `Brier=0.4381 / ECE=0.0511`, `SSDR_StructColor` `ECE=0.0345`
- **App 2 (Perambalur 4-API, `N=7,220`, 2025 test `n=1,436`, leaf-wetness proxy):**
  - Count CRPS: `BetaBinomial` **`1.1411`** vs. `CatBoost 1.3058`, `RF 1.3337`, `XGB 1.3359`, `LGBM 1.3925`
  - Ordinal: `GAM_CLM_5Seed_TS` **`NLL=1.4273, RPS=0.5672, ECE=0.0603, MAE=0.8586`** (`Logistic QWK=0.4037`)
  - Satellites: S2 `44PKT` `894` scenes (`58.5%` >40% cloud; Nov `4` clear) vs. S1 `229` scenes (Nov `18`)
- **App 3 (Europe PMC + IMD + iNat/GBIF):**
  - `60` abstracts + IMD `75/2026` (Rice/Cattle), `all-MiniLM-L6-v2` `12/12` top-3, `44` context / `16` KB-only
  - iNat/GBIF (`is_severity_label=False`): Perambalur `0`, TN `15` FAW + `22` *Zea mays*, India fungal `0`
- **Stress test & smoke test:**
  - Track 1 (`b=32 <= 41`): ONO `QWK=0.5490` -> PHO `0.7146` (5-seed + TS `0.7504`, shares `36.02% / 41.93% / 22.05%`)
  - T4 smoke (NB03, `n=160`): `340.77 MB` VRAM, `PHO res=5.68e-06`, batch invariance `3.73e-08`
