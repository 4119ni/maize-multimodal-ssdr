# Experiment Results

Last updated: 2026-12-22
Primary IEEE manuscript: [Overleaf_v2/main.tex](../Overleaf_v2/main.tex) (archived V1 copy: [Overleaf_v1_archive/](../Overleaf_v1_archive/))
Dashboard: [perambalur_maize_decision_dashboard.html](../Experiments/perambalur_maize_decision_dashboard.html)
Executed notebook: [05_real_india_maize_ssdr_application.ipynb](../Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb)

```bash
conda activate maize_env
python Code/scripts/download_perambalur_data.py
python Code/scripts/download_multimodal_real_apis.py
python Code/scripts/download_sar_and_india_geo_apis.py
python Code/scripts/download_all_cds_osf.py
python Code/scripts/run_real_cds_1077_nested.py
python Code/scripts/run_real_india_perambalur_app.py
python Code/scripts/run_real_perambalur_sar_fusion.py
python Code/scripts/run_real_nlp_literature_app.py
```

---

## 1. App 1: Purdue CD&S Full Archive (`1,074` Unique Photos, Nested 5-Fold Group CV)

Source: OSF `s6ru5` (`Dataset_Severity/{one..five}`, Northern Leaf Spot, grades 1–5). EXIF GPS is present on all 1,077 raw files inside `40.472947–40.473206°N, -86.993142 to -86.993033°W` (West Lafayette, IN, USA) over two dates (`2020-07-15`: `n=171`; `2020-07-19`: `n=906`). Deduplication caught 3 exact byte duplicates (`1,077 -> 1,074` SHA-256) and 1 near-duplicate (`1,073` dHash64 groups at `Hamming <= 4`). Class counts (unique): G1=108, G2=329, G3=295, G4=231, G5=111.

Inner validation folds fit scalar temperature `T*` strictly inside each outer training fold. Logs: `Experiments/metrics/app1_real_cds_1077_summary.json`, `app1_real_cds_1077_all_models.csv`, `Experiments/figures/fig_app1_real_cds_1077_nested.png`.

| Model (`n=1,074` OOF) | NLL | RPS | Brier | ECE (10-bin) | QWK | Acc | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression (R18+Color)` | **0.7683** | 0.2479 | 0.4492 | 0.0621 | 0.8410 | 0.6648 | 0.3566 |
| `RandomForest (R18+Color)` | 0.8980 | 0.2985 | 0.4899 | 0.1264 | 0.8025 | 0.6397 | 0.3911 |
| `XGBoost (R18+Color)` | 0.7732 | **0.2456** | 0.4384 | 0.0906 | 0.8348 | **0.6825** | 0.3464 |
| `LightGBM (R18+Color)` | 0.9643 | 0.2643 | 0.4815 | 0.1707 | 0.8286 | 0.6713 | 0.3585 |
| `CatBoost (R18+Color)` | 0.7819 | 0.2551 | **0.4381** | **0.0511** | 0.8254 | 0.6713 | 0.3566 |
| `SSDR_StructColor_GAM_CLM` | 1.0558 | 0.3626 | 0.5911 | 0.0345 | 0.7497 | 0.5289 | 0.5028 |
| `SSDR_CLM_ResNet18_5Seed_NestedTS` | 0.9400 | 0.3027 | 0.5312 | 0.0874 | 0.8132 | 0.6080 | 0.4153 |
| `SSDR_CLM_EfficientNetB0_5Seed_NestedTS` | 0.9234 | 0.2956 | 0.5322 | 0.0880 | 0.8242 | 0.6034 | 0.4115 |
| `SSDR_CLM_ViT_Tiny_5Seed_NestedTS` | 0.8191 | 0.2500 | 0.4777 | 0.1228 | 0.8636 | 0.6648 | 0.3436 |
| `SSDR_CLM_Fused_R18+Eff+ViT_5Seed_NestedTS` | 0.8043 | **0.2456** | 0.4706 | 0.1127 | 0.8627 | 0.6657 | 0.3408 |
| `SSDR_MM_LeafColor+ViT_PHO_NestedTS` | 0.8253 | 0.2529 | 0.4773 | 0.0882 | 0.8569 | 0.6490 | 0.3585 |
| `SSDR_MM_LeafColor+Fused3_PHO_NestedTS` | 0.8134 | 0.2497 | 0.4728 | 0.1140 | **0.8692** | 0.6760 | **0.3296** |

- Confusion matrix (`SSDR_MM_LeafColor+Fused3_PHO_NestedTS`): `[[43,63,2,0,0],[28,273,28,0,0],[0,70,180,44,1],[0,1,51,146,33],[0,0,2,25,84]]` (1,068/1,074 = 99.4% within 1 grade).
- PHO diagnostics: `max_pho_residual = 1.34e-04`, `inv_err = 1.48e-05`, `mean T* = 0.8551`; variance shares (parallel PHO credits shared signal to color splines): color `86.53%`, orthogonal vision `13.47%`. Mean ensemble variance (15 members): aleatoric `0.5340`, epistemic `0.0653`.
- Trade-off: proportional-odds CLM shares one slope vector across four thresholds, winning QWK (`0.8692`) and MAE (`0.3296`) against the `R18+Color` baselines, while 5-class `LogisticRegression` (`NLL=0.7683`) and `CatBoost` (`Brier=0.4381`, `ECE=0.0511`) keep slightly lower multiclass probability error. See Section 5 for the matched `Fused3+Color` comparison and LODO date-shift test.

### Earlier 100-Photo Drive Pilot (`app1_real_cds_summary.json`)

An initial single 60/20/20 split with an unregularized 64-unit MLP collapsed predictions to G1 and G5 (`QWK=0.667`). Switching to symmetric cutpoint init `[-1.8, -0.6, 0.6, 1.8]`, PCA + L2 proportional-odds probe, leaf-color B-splines + PHO, and 5-fold `StratifiedGroupKFold` recovered all 5 grades. On the 100-photo sample, `chlorotic_frac` rose from `0.0057` (G1) to `0.1122` (G5), `necrotic_frac` from `0.0090` to `0.0443`, and `green_frac` fell from `0.5539` to `0.2899`. `SSDR_MM_LeafColor+ViT_PHO_TS` scored `NLL=0.8964`, `RPS=0.3074`, `Brier=0.5370`, `ECE=0.0497` (10 bins, 1-df OOF `T*=0.9111`), `QWK=0.8772`, `PHO res=1.61e-05`.

---

## 2. App 2: Perambalur 4-API Leaf-Wetness Risk (`2025` Test, `n=1,436`)

Data (`N=7,220`, `31` features, 0 missing; Train 2021–2023 `4,320`, Val 2024 `1,464`, Test 2025 `1,436`): NASA POWER AG + Open-Meteo ERA5-Land + NASA POWER `GWETTOP`/`GWETROOT`/`CLOUD_AMT`/`PAR` + ISRIC SoilGrids 250 m WCS (`0–30 cm`). Target is a meteorological risk proxy, not observed disease severity: forward 7-day count `[t, t+6]` of days with `T - Tdew <= 4 C`, `RH >= 80%`, or `rain >= 3 h`. Logs: `app2_real_perambalur_summary.json`, `fig_app2_real_perambalur_multiapi.png`.

| Ordinal Model (0–4) | NLL | RPS | Brier | ECE | QWK | Acc | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression` | 1.5843 | 0.6101 | 0.7803 | 0.1401 | **0.4037** | **0.3572** | 0.9109 |
| `RandomForest` | 1.5674 | 0.6263 | 0.7971 | 0.1610 | 0.3392 | 0.2967 | 1.0118 |
| `XGBoost` | 1.8814 | 0.7166 | 0.9089 | 0.2993 | 0.3521 | 0.3127 | 0.9868 |
| `LightGBM` | 2.2083 | 0.7492 | 0.9750 | 0.3899 | 0.3370 | 0.2911 | 0.9972 |
| `CatBoost` | 1.6469 | 0.6541 | 0.8221 | 0.1944 | 0.3335 | 0.3134 | 0.9854 |
| `SSDR_MultiAPI_GAM_CLM_1Seed_Raw` | 1.4632 | 0.5904 | 0.7565 | 0.0776 | 0.3864 | 0.3405 | 0.9136 |
| `SSDR_MultiAPI_GAM_CLM_5Seed_TS` | **1.4273** | **0.5672** | **0.7409** | **0.0603** | 0.3815 | 0.3454 | **0.8586** |

| Count Model (0–7) | MAE | RMSE | CRPS | NLL |
| --- | ---: | ---: | ---: | ---: |
| `RandomForest` | 1.7976 | 2.2227 | 1.3337 | — |
| `XGBoost` | 1.8238 | 2.2461 | 1.3359 | — |
| `LightGBM` | 1.8831 | 2.3026 | 1.3925 | — |
| `CatBoost` | 1.8056 | 2.2017 | 1.3058 | — |
| `SSDR_MultiAPI_BetaBinomial_1Seed` | **1.6484** | **1.9888** | **1.1411** | 2.0176 |
| `SSDR_MultiAPI_BetaBinomial_5Seed` | 1.6515 | 1.9926 | 1.1423 | **2.0168** |

`BetaBinomial` reduces count CRPS by 12.5–18.0% relative to tree baselines; `GAM_CLM_5Seed_TS` reduces ordinal ECE by 57–85%.

### Sentinel-1 SAR vs. Full-Year Sentinel-2 `44PKT` (`app2_sar_fusion_summary.json`)

- Full-year Jan–Dec 2021–2025 Sentinel-2 L2A (`44PKT`, `894` scenes): `58.5%` >40% cloud cover (`54–78%` May–Dec vs. `26–39%` Feb–Apr). November has 4 clear scenes (<20% cloud) across 5 years vs. 18 Sentinel-1 RTC scenes (`229` total SAR scenes).
- Earlier Jun–Dec 1,000-scene snapshot: `70.6%` >40% cloud; 64 clear 10 m COG NDVI/EVI patches on `44PKT` (`16` dates, `2022–2025`, mean NDVI `0.283`, EVI `0.324`).
- Causal backward `merge_asof(..., allow_exact_matches=False)` ablation using 22 Orbit-92 SAR dates (`88` rows: `2021:48, 2022:28, 2024:8, 2025:4`): `RandomForest` improved (`CRPS 1.3337 -> 1.3169`, `NLL 1.5674 -> 1.5362`); SSDR was essentially unchanged (`BetaBinomial CRPS 1.1423 -> 1.1438`, `RMSE 1.9926 -> 1.9907`; `CLM RPS 0.5672 -> 0.5665`, `NLL 1.4273 -> 1.4300`).

---

## 3. App 3: Europe PMC Retrieval, Live IMD Bulletin & iNat/GBIF Audit

- `sentence-transformers/all-MiniLM-L6-v2` (384-d) over 60 maize-disease Europe PMC abstracts (`12` x 5 queries) plus live IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`, Rice and Cattle).
- Top-3 topic match rate across 4 agronomic queries: `12/12` (cosine `0.531–0.670`). Keyword leakage filter tagged 44 `RESEARCH_LITERATURE_CONTEXT` and 16 `STATIC_RESEARCH_KB_ONLY`. PCA separates `fall_armyworm_india` (`PC1 > 0.35`) from fungal/oomycete entries (`PC1 < 0.20`).
- iNaturalist v1 and GBIF v1 (`public_gps_photo_api_audit.csv`, `is_severity_label=False`): Perambalur (`32493`) = 0; Tamil Nadu (`6842`) = 15 *S. frugiperda*, 22 *Zea mays*, 0 *E. turcicum*/*P. sorghi*; India = 95 iNat + 6 GBIF *S. frugiperda*, 100 GBIF *Zea mays*, 0 fungal maize pathogens; Global = 33 *E. turcicum*, 44 *P. sorghi*, 8 *B. maydis* (`206` records saved, `65` JPEGs downloaded).

---

## 4. Earlier Baseline Runs (`85b5015`)

- **NASA POWER-only Perambalur (`RH2M >= 75%` proxy, 2025 test `n=1,436`):** `BetaBinomial` CRPS `0.5059` vs. `LightGBM` `0.5463`, `CatBoost` `0.5508`, `XGBoost` `0.5597`, `RandomForest` `0.5742`. Ordinal: `LogisticRegression` `NLL=0.7063 / QWK=0.8923`, `SSDR_WeatherSoil_AdvisoryText_PHO_TS` `NLL=0.7425 / RPS=0.2786 / ECE=0.0811 / QWK=0.8565`.
- **Track 1 synthetic 3-modality stress test (`N=1,200`, `b=32 <= p+1=41`):** ONO-SVD collapsed to `QWK=0.5490 / RPS=0.5887`; `MultiModalityPHO` matched unorthogonalized fusion (`QWK=0.7146 / RPS=0.4239`, `PHO res=1.44e-04`, `b=1 vs 32 = 1.19e-07`, `eta_str r=0.9501` vs. `0.9467`). 5-seed + TS (`T*=1.1186`): `NLL=1.1616, RPS=0.3738, Brier=0.6210, ECE=0.1378, QWK=0.7504, MAE=0.8417` (variance shares: structured `36.02%`, image `41.93%`, text `22.05%`; aleatoric `1.0634`, epistemic `0.0862`, MI `0.0333`).
- **T4 smoke test (NB03, `n=160`, `b=16`, AMP `bfloat16`):** `340.77 MB` peak VRAM, `PHO res=5.68e-06`, batch invariance `3.73e-08`.

---

## 5. Reviewer-Rigor Audits (`reviewer_rigor_summary.json`)

Generated by `Code/scripts/run_reviewer_rigor_checks.py` (figure: `Experiments/figures/fig_reviewer_rigor_lodo_and_dm.png`).

### 5.1 App 1 Matched `Fused3+Color` CV & Cluster Bootstrap (`B=5,000`)

All baselines were given the exact same inner training split (`tr`) and 96-d `R18+Eff+ViT` + color matrix as `SSDR_MM_LeafColor+Fused3_PHO_NestedTS`.

| Model (`tr` split, `Fused3+Color`) | NLL | RPS | Brier | ECE | QWK | Acc | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression` | 0.9884 | 0.2589 | 0.4838 | 0.1750 | 0.8452 | 0.6834 | 0.3436 |
| `RandomForest` | 0.8766 | 0.2820 | 0.4748 | 0.1804 | 0.8438 | 0.6844 | 0.3287 |
| `XGBoost` | **0.7211** | **0.2251** | **0.4085** | 0.0734 | 0.8585 | **0.7123** | 0.3054 |
| `LightGBM` | 0.9887 | 0.2507 | 0.4616 | 0.1831 | 0.8464 | 0.6993 | 0.3250 |
| `CatBoost` | 0.7267 | 0.2302 | 0.4093 | **0.0726** | 0.8606 | 0.7076 | **0.3045** |
| `SSDR_MM_LeafColor+Fused3_PHO_NestedTS` | 0.8135 | 0.2497 | 0.4729 | 0.1160 | **0.8696** | 0.6778 | 0.3277 |

Paired cluster bootstrap 95% CIs (`SSDR - Baseline`): QWK vs. `LogReg` `+0.0244 [+0.0041, +0.0464]`, `RF` `+0.0258 [+0.0080, +0.0441]`, `LGBM` `+0.0232 [+0.0042, +0.0434]`, `XGB` `+0.0111 [-0.0070, +0.0309]`, `CatBoost` `+0.0090 [-0.0068, +0.0244]`. On NLL/RPS, `XGBoost` (`dNLL=+0.0924`, `dRPS=+0.0247`) and `CatBoost` (`dNLL=+0.0868`, `dRPS=+0.0195`) significantly beat CLM.

### 5.2 App 1 CD&S Leave-One-Date-Out (LODO) Shift

Grade counts differ sharply across dates: `2020-07-15` (`G1–G5 = 33/90/21/21/5`, `n=170`) vs. `2020-07-19` (`75/239/274/210/106`, `n=904`).

| Test Date (`n_tr -> n_te`) | Model | NLL | RPS | ECE | QWK | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2020-07-15` (`725 -> 170`) | `LightGBM` | 1.4259 | 0.3657 | 0.2101 | **0.7275** | **0.4353** |
| `2020-07-15` (`725 -> 170`) | `CatBoost` | **1.0201** | 0.3692 | 0.0909 | 0.6815 | 0.4765 |
| `2020-07-15` (`725 -> 170`) | `SSDR_MM_Fused3_PHO_TS` | 1.1302 | 0.3933 | **0.0481** | 0.7089 | 0.5118 |
| `2020-07-19` (`135 -> 904`) | `LogReg` / `RF` / `XGB` / `LGBM` / `CatBoost` | 1.5626–4.0035 | 0.6407–0.7817 | 0.1779–0.5012 | 0.2537–0.4162 | 0.8606–1.0144 |
| `2020-07-19` (`135 -> 904`) | `SSDR_MM_Fused3_PHO_TS` | **1.3463** | **0.4333** | 0.1892 | **0.7117** | **0.5929** |

### 5.3 App 2 Validation-Calibrated Tree CRPS & HAC (`lag=6`) Diebold–Mariano Tests

Fixed `Code/baselines/_tree_worker.py` to fit Beta-Binomial precision `phi*` via exact MLE on held-out 2024 validation predictions instead of in-sample training residuals. Across `T=359` unique 2025 dates (Newey–West `lag=6`, 7-day moving-block bootstrap `B=5,000`):

| Baseline | Old in-sample `phi` CRPS | Val-2024 MLE `phi*` | Val-cal CRPS | `SSDR 5-seed` CRPS (`1.1423`) Diff [95% CI] | DM (`lag=6`) | `p` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `RandomForest` | 1.3337 | 2.0204 | 1.3424 | `-0.2001 [-0.3507, -0.0500]` | -2.629 | 0.00855 |
| `XGBoost` | 1.3359 | 2.0508 | 1.3483 | `-0.2060 [-0.3699, -0.0651]` | -2.693 | 0.00709 |
| `LightGBM` | 1.3925 | 2.1462 | 1.3928 | `-0.2506 [-0.4102, -0.1211]` | -3.372 | 0.00075 |
| `CatBoost` | 1.3058 | 2.0514 | 1.3129 | `-0.1707 [-0.3012, -0.0653]` | -2.803 | 0.00507 |

Ordinal `SSDR GAM-CLM 5-Seed TS` (`NLL=1.4273`, `RPS=0.5672`) beats all 5 baselines on NLL (`p <= 0.0188`) and all 4 trees on RPS (`p <= 0.0169`), while `dRPS=-0.0429 [-0.0949, +0.0209]` vs. `LogisticRegression` (`p=0.1610`) is not significant.

### 5.4 Cornell NLB OSF `p67rz` Sample

Streamed 50 handheld DSLR frames (`6000x4000`, Aug–Sep 2015, `0/50` EXIF GPS) from `https://osf.io/download/arwmy/` (`images_handheld.tar.gz`, 10.2 GB, HTTP `206`). Annotation CSVs (`7ue84` `annotations_handheld.csv`, `u6mfb` `annotations_boom.csv`) point to OSF's Google Drive provider, which returned HTTP `404` through Waterbutler on 2026-12-22; `is_severity_label` remains `False` until annotations are accessible.

---

## 6. Track 3: `MaizeGeo3M` Co-Located 3-Modality Dataset & Real `ZOIBHead` (`track3_maizegeo3m_summary.json`)

Built strictly from public APIs (`Data/MaizeGeo3M/maizegeo3m_master.csv`, `644` unique `(lat, lon, observed_on)` records across `266` `2°×2°` spatial blocks; `117` India, `15` Tamil Nadu; `591` N / `53` S hemisphere; `POWER 644/644`, `ERA5 644/644`, `S2 644/644`, `SoilGrids 597/644`, `0` causal violations, `0` regex text-leakage hits).

### 6.1 Co-Located Binary Benchmark (`foliar_fungal=100` vs. `host_zea_mays=117`, Spatial-Block 5-Fold CV)

Year-balanced across `2018–2025` (shortcut audits: `year AUC=0.506`, **`latitude AUC=0.710`** reflecting temperate US/EU/East Asia reporting concentration vs. tropical `Zea mays` baseline). `pest_faw_india` was excluded after visual QA showed `inat_318605453.jpg` depicting an FAW larva on a non-maize broadleaf host.

| Model (2° Spatial-Block 5-Fold OOF) | NLL | Brier | ECE | ROC-AUC | PR-AUC | Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression (EnvOnly)` | 0.7307 | 0.2519 | 0.1728 | 0.6663 | 0.6608 | 0.5899 |
| `RandomForest (EnvOnly)` | 0.5631 | 0.1866 | 0.0824 | 0.7909 | 0.8012 | 0.7465 |
| `CatBoost (EnvOnly)` | 0.5962 | 0.1898 | 0.0791 | 0.7749 | 0.8128 | 0.7373 |
| `LogisticRegression (All3)` | 0.3157 | 0.0989 | 0.0463 | 0.9427 | 0.9359 | 0.8618 |
| `CatBoost (All3)` | **0.2168** | 0.0692 | 0.0485 | **0.9760** | **0.9727** | 0.8986 |
| `XGBoost (All3)` | 0.2184 | **0.0663** | **0.0270** | 0.9740 | 0.9709 | **0.9032** |
| `SSDR_Env_GAM_Only` | 0.6226 | 0.2157 | 0.0771 | 0.7179 | 0.7024 | 0.6774 |
| `SSDR_ImageOnly` | 0.4633 | 0.1423 | 0.1981 | 0.9218 | 0.9356 | 0.8710 |
| `SSDR_TextOnly` | 0.6492 | 0.2297 | 0.0616 | 0.6459 | 0.5689 | 0.5853 |
| `SSDR_MM_PHO_Parallel` | 0.4116 | 0.1259 | 0.1107 | 0.9198 | 0.9069 | 0.8479 |
| `SSDR_MM_PHO_Hierarchical_5Seed` | 0.4116 | 0.1259 | 0.1107 | 0.9199 | 0.9070 | 0.8479 |
| `SSDR_MM_PHO_Penalized_Hier_5Seed` | 0.4116 | 0.1259 | 0.1107 | 0.9199 | 0.9070 | 0.8479 |

- Multimodal `SSDR_MM_PHO` beats every single-modality SSDR model on NLL (`0.4116` vs. `0.4633` / `0.6226` / `0.6492`) and Brier (`0.1259` vs. `0.1423` / `0.2157` / `0.2297`), while nonlinear `CatBoost (All3)` (`AUC=0.9760`) and `XGBoost (All3)` (`AUC=0.9740`) outperform the L2-regularized additive linear head on `n=217`.
- Finite-sample PHO diagnostic (`p/n ≈ 0.4`): unpenalized `MultiModalityPHO` achieves exact orthogonality (`max_res=2.98e-04`, `inv_err=4.77e-07`) with `structured 88.12% / image 10.69% / text 1.19%`; ridge-penalized `MultiModalityPHO` (`K = S_pen + 0.08*n*I`) keeps exact prediction invariance (`inv_err=4.77e-07`) while shifting shares to `structured 75.88% / image 22.16% / text 1.96%` (`max_res=5.83`).
- `20°N–50°N` latitude-overlap sensitivity check (`Experiments/metrics/track3_maizegeo3m_lat_overlap_sensitivity.json`, `n=141`: `76` `foliar_fungal` vs. `65` `host_zea_mays` across `75` `2°×2°` blocks): latitude-only shortcut AUC drops from `0.710` to `0.6304` (`year AUC=0.5190`). Environment-only discrimination weakens (`SSDR_Env_GAM_Only` OOF subset `AUC=0.6522, NLL=0.6613`; fresh `20°N–50°N` refit `AUC=0.5755`, `CatBoost (EnvOnly)` `0.6850`, `RF (EnvOnly)` `0.6743`), while tri-modal discrimination remains intact (`SSDR_MM_PHO_Hierarchical_5Seed` `AUC=0.9224, NLL=0.4191, Brier=0.1286`; `CatBoost (All3)` `AUC=0.9834, NLL=0.1848, Brier=0.0555`).

### 6.2 Real `ZOIBHead` Evaluation on Purdue CD&S (`n=1,074` unique)

Green-masked chlorotic + necrotic leaf-area proportion (`<0.005` mapped to exact `0.0`; automated spectral proxy, not hand-traced masks) correlates `Spearman rho=0.7399` (`p=8.95e-187`) with human grades `1–5` and yields `18.5%` exact zeros (`mean=0.0695, max=0.6694`). On 5-fold grouped CV with frozen `ViT-Tiny` PCA-32 features, `ZOIBHead` reaches `MAE=0.0399`, `RMSE=0.0519`, and `CRPS=0.0237` (vs. constant-mean baseline `MAE=0.0670`).
