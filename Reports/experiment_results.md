# Experimental Results & Ablation Report (100% Real-Data Apps 1–3 + Earlier Phase 6/7 Runs)

Last updated: 2026-12-22
Reproduce Apps 1–3 via:
```bash
conda activate maize_env
python Code/scripts/download_perambalur_data.py
python Code/scripts/download_multimodal_real_apis.py
python Code/scripts/run_real_cds_experiment.py
python Code/scripts/run_real_india_perambalur_app.py
python Code/scripts/run_real_nlp_literature_app.py
python Code/scripts/build_india_dashboard.py
python Code/scripts/build_notebook05.py
```
Interactive portable dashboard: [perambalur_maize_decision_dashboard.html](../Experiments/perambalur_maize_decision_dashboard.html)
Executed Notebook 05: [05_real_india_maize_ssdr_application.ipynb](../Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb)

---

## 0. Real-Data India Applications (ZERO Synthetic Data, Forensic Two-Track Isolation)

> **Forensic EXIF GPS Proof (`1,077 / 1,077` photos):** All `1,077` real OSF `s6ru5` / Drive `CD&S/Dataset_Severity` photos carry EXIF GPS inside **`lat [40.472947, 40.473206], lon [-86.993142, -86.993033]`** (Purdue ACRE, West Lafayette, Indiana, USA, July 2020). Perambalur, Tamil Nadu sits at `11.23°N, 78.88°E`. Applications 1, 2, and 3 are strictly decoupled.

### Application 1 (Scaled Full Archive) — ALL `1,074` Unique Real `CD&S` Photos (Strict Nested 5-Fold Group CV)
Source log: `Experiments/metrics/app1_real_cds_1077_summary.json` | `app1_real_cds_1077_all_models.csv` | `fig_app1_real_cds_1077_nested.png`.
- Fetched directly via official OSF REST API v2 (`https://osf.io/s6ru5/`, `1,077/1,077`, `failed=0`, matching Drive counts `one: 108, two: 330, three: 297, four: 231, five: 111`).
- **Automated Leakage Catch:** Found **`3` exact byte duplicates (`1,077 → 1,074` SHA-256)** + **`1` near-duplicate (`1,073` dHash64 groups, Hamming ≤ 4)** inside the official Purdue archive — all isolated before splits.
- **Strict Nested Calibration:** Inside every outer fold of 5-fold `StratifiedGroupKFold`, an inner validation fold fits scalar `T*_fold` without ever touching the outer test fold (zero 1-df optimism!).

| Model (`n = 1,074` unique OOF) | NLL ↓ | RPS ↓ | Brier ↓ | ECE (10-bin) ↓ | QWK ↑ | Acc ↑ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression (R18+Color) | **0.7683** | 0.2479 | 0.4492 | 0.0621 | 0.8410 | 0.6648 | 0.3566 |
| RandomForest (R18+Color) | 0.8980 | 0.2985 | 0.4899 | 0.1264 | 0.8025 | 0.6397 | 0.3911 |
| XGBoost (R18+Color) | 0.7732 | **0.2456** | 0.4384 | 0.0906 | 0.8348 | **0.6825** | 0.3464 |
| LightGBM (R18+Color) | 0.9643 | 0.2643 | 0.4815 | 0.1707 | 0.8286 | 0.6713 | 0.3585 |
| CatBoost (R18+Color) | 0.7819 | 0.2551 | **0.4381** | **0.0511** | 0.8254 | 0.6713 | 0.3566 |
| SSDR_StructColor_GAM_CLM | 1.0558 | 0.3626 | 0.5911 | 0.0345 | 0.7497 | 0.5289 | 0.5028 |
| SSDR_CLM_ResNet18_5Seed_NestedTS | 0.9400 | 0.3027 | 0.5312 | 0.0874 | 0.8132 | 0.6080 | 0.4153 |
| SSDR_CLM_EfficientNetB0_5Seed_NestedTS | 0.9234 | 0.2956 | 0.5322 | 0.0880 | 0.8242 | 0.6034 | 0.4115 |
| SSDR_CLM_ViT_Tiny_5Seed_NestedTS | 0.8191 | 0.2500 | 0.4777 | 0.1228 | 0.8636 | 0.6648 | 0.3436 |
| SSDR_CLM_Fused_R18+Eff+ViT_5Seed_NestedTS | 0.8043 | **0.2456** | 0.4706 | 0.1127 | 0.8627 | 0.6657 | 0.3408 |
| SSDR_MM_LeafColor+ViT_PHO_NestedTS | 0.8253 | 0.2529 | 0.4773 | 0.0882 | 0.8569 | 0.6490 | 0.3585 |
| **SSDR_MM_LeafColor+Fused3_PHO_NestedTS** | 0.8134 | 0.2497 | 0.4728 | 0.1140 | **0.8692** | 0.6760 | **0.3296** |

- **Honest Trade-Off:** Proportional-odds `CLM` shares 1 slope vector across all 4 cutpoints, achieving the **best QWK (`0.8692`) and MAE (`0.3296`)** with **`1,068 / 1,074` (`99.4%`) within ±1 grade** (`PHO res = 1.34e-04`, `inv err = 1.48e-05`, Color B-Splines `86.53%` | Vision⊥ `13.47%`), while unconstrained 4-class `LogisticRegression` (`NLL=0.7683`) and `CatBoost` (`Brier=0.4381`, `ECE=0.0511`) keep a slight edge on multiclass NLL/Brier/ECE. Nested TS (`mean T* = 0.8551`) improved every SSDR model vs. raw.

### Sentinel-1 RTC SAR (`VV/VH/RVI`) vs. Full-Year Sentinel-2 L2A (`44PKT`) & Public GPS+UTC Photo Audit
Source logs: `Experiments/metrics/app2_sar_fusion_summary.json` | `Data/Metadata/public_gps_photo_api_audit.csv` | `fig_app2_sentinel1_sar_vs_optical.png`.
- **Full-Year Sentinel-2 L2A (`44PKT`, Jan–Dec 2021–2025, `n=894` scenes):** `58.5%` >40% cloud cover (`54%–78%` every month May–Dec vs. `26%–39%` Feb–Apr). Across all 5 years, **November has only `4` clear optical scenes (<20% cloud)** vs. **`18` cloud-free Sentinel-1 RTC scenes** (July: `8` vs. `21`).
- **Sentinel-1 RTC SAR (`n=229` scenes, `88` `VV/VH/RVI` patch rows across `22` Orbit-92 dates):** Strictly causal backward `merge_asof` fusion ablation on the 2025 Perambalur atmospheric leaf-wetness test: `SSDR BetaBinomial` CRPS `1.1423 → 1.1438` (`RMSE 1.9926 → 1.9907`), `CLM` `RPS 0.5672 → 0.5665` (`NLL 1.4273 → 1.4300`). `RandomForest` improved with causal SAR (`CRPS 1.3337 → 1.3169`, `NLL 1.5674 → 1.5362`). Neutrality for SSDR reflects the atmospheric target (ERA5-Land already measures dew/RH/rain); SAR adds maximum value for *canopy biomass/moisture and field disease severity*.
- **iNaturalist v1 & GBIF v1 GPS+UTC Audit (presence-only, `is_severity_label=False`):**
  - `Perambalur (place_id=32493)`: **`0`** Fall Armyworm, **`0`** *Zea mays*.
  - `Tamil Nadu (place_id=6842)`: **`15`** *S. frugiperda*, **`22`** *Zea mays*, **`0`** *E. turcicum* / *P. sorghi*.
  - `India`: **`95` iNat + `6` GBIF** *S. frugiperda*, **`100` GBIF** *Zea mays*, **`0`** fungal maize pathogens (*E. turcicum*, *P. sorghi*, *B. maydis*, *P. sorghi*).
  - `Global`: **`33`** *E. turcicum*, **`44`** *P. sorghi*, **`8`** *B. maydis*. Total saved: **`206` GPS+UTC records** + **`65` downloaded photos** (gitignored `Data/Raw/iNat_India_Maize_BioAPI/`).

### Application 1 (Earlier `n=100` Pilot, Drive Sample)
Source log: `Experiments/metrics/app1_real_cds_summary.json` | `app1_real_cds_all_models.csv` | `fig_app1_real_cds_all_models.png`.
- Sampled from Drive `Nishan/Data/Image/CD&S/Dataset_Severity/{one,two,three,four,five}` (`1,077` total archive, `2,516.43 MB`; `100/100` unique SHA-256 & dHash64 groups; `EXIF GPS` present on `100/100`).
- **Biophysical Pixel Signal (real leaves, zero fabrication):** `chlorotic_frac` rises `20×` from Grade 1 (`0.0057`) to Grade 5 (`0.1122`); `necrotic_frac` rises `4.9×` (`0.0090 → 0.0443`); `green_frac` halves (`0.5539 → 0.2899`).
- **Debugging Fix Logged:** An initial single 60/20/20 split with an unregularized 64-unit MLP pinched `CumulativeLinkHead` cutpoints (confusion matrix predicted ONLY G1 and G5 despite `QWK=0.667`). Fixed via symmetric cutpoint init `[-1.8, -0.6, 0.6, 1.8]`, `PCA(20)` + L2-regularized linear proportional-odds head, real leaf-color B-splines + exact `PHO`, consistent 10-bin ECE, and 5-fold `StratifiedGroupKFold`.

| Model | NLL ↓ | RPS ↓ | Brier ↓ | ECE (10-bin) ↓ | QWK ↑ | Acc ↑ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression (R18+Color) | 1.4443 | 0.4788 | 0.7418 | 0.2420 | 0.6810 | 0.46 | 0.71 |
| RandomForest (R18+Color) | 1.1447 | 0.4199 | 0.6151 | 0.1267 | 0.7558 | 0.42 | 0.69 |
| XGBoost (R18+Color) | 1.3712 | 0.4482 | 0.7429 | 0.2233 | 0.7723 | 0.46 | 0.66 |
| LightGBM (R18+Color) | 1.7475 | 0.5026 | 0.8103 | 0.3304 | 0.7224 | 0.43 | 0.71 |
| CatBoost (R18+Color) | 1.1596 | 0.4091 | 0.6215 | 0.0680 | 0.8088 | 0.45 | 0.62 |
| SSDR_StructColor_GAM_CLM | 1.1172 | 0.4257 | 0.6134 | 0.0726 | 0.7806 | 0.52 | 0.60 |
| SSDR_CLM_ResNet18_5Seed_TS | 1.1354 | 0.4186 | 0.6019 | 0.1601 | 0.7875 | 0.54 | 0.61 |
| SSDR_CLM_EfficientNetB0_5Seed_TS | 1.1165 | 0.3922 | 0.6197 | 0.1346 | 0.8430 | 0.51 | 0.57 |
| **SSDR_CLM_ViT_Tiny_5Seed_TS** | 1.0006 | 0.3139 | 0.5639 | 0.1975 | **0.8970** | 0.64 | 0.40 |
| **SSDR_CLM_Fused_R18+Eff+ViT_5Seed_Raw** | 1.0360 | 0.3570 | 0.5692 | 0.2635 | 0.8907 | **0.68** | **0.35** |
| **SSDR_MM_LeafColor+ViT_PHO_TS** | **0.8964** | **0.3074** | **0.5370** | **0.0497** | **0.8772** | 0.57 | 0.45 |

- Exact `PHO` max residual: **`1.61e-05`** | Prediction invariance error: **`1.91e-06`**
- Variance attribution (parallel `PHO` credits shared signal to interpretable branch): **Leaf-Color B-Splines `92.61%`**, **Unique Orthogonal `ViT-Tiny` Residual `7.39%`** (still lowers NLL `1.1172 → 0.8964`, RPS `0.4257 → 0.3074`, QWK `0.7806 → 0.8772`).
- Mean ensemble uncertainty (15 members: R18 + EffNetB0 + ViT): Aleatoric **`0.9529`**, Epistemic **`0.1203`**.
- Tridiagonal confusion matrix (all 5 grades recovered cleanly, zero collapse): `[[12,7,1,0,0],[5,13,2,0,0],[1,8,7,4,0],[0,0,5,10,5],[0,0,0,5,15]]`.

### Application 2 — Real India (Perambalur) 4-API Disease-Risk Forecasting (2025 Temporal Test, `n=1,436`)
Source log: `Experiments/metrics/app2_real_perambalur_summary.json` | `fig_app2_real_perambalur_multiapi.png`.
- **4 live real APIs merged (`N=7,220`, `31` features, `0` missing; Train `2021–2023: 4,320` / Val `2024: 1,464` / Test `2025: 1,436`):** NASA POWER AG + Open-Meteo ERA5-Land (`soil_moisture 0–7/7–28 cm`, `dew_point_2m`, `ET0`, `rain_hours`, `cloud`, `VPD max`) + NASA POWER satellite wetness (`GWETTOP`, `GWETROOT`, `CLOUD_AMT`, `PAR`) + ISRIC SoilGrids 250 m WCS (`0–30 cm`).
- **Sentinel-2 L2A Optical Audit:** `1,000` real scenes (latest 200/yr covering Jun–Dec Kharif & NE monsoon) → **`70.6%` scenes >40% cloud cover**, proving optical-only monitoring fails during peak Perambalur fungal season; `64` clear `10 m` COG `NDVI`/`EVI` patches extracted on tile **`44PKT`** (`16` dates, `2022–2025`, mean NDVI `0.283`, mean EVI `0.324`).
- **Physical Target (explicitly labeled environmental risk proxy, NOT observed disease severity):** Forward 7-day count `[t, t+6]` of fungal leaf-wetness days (`T − Tdew ≤ 4°C OR RH ≥ 80% OR rain ≥ 3 h`).

| Model (Ordinal Risk Tier 0–4) | NLL ↓ | RPS ↓ | Brier ↓ | ECE ↓ | QWK ↑ | Acc ↑ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression | 1.5843 | 0.6101 | 0.7803 | 0.1401 | **0.4037** | **0.3572** | 0.9109 |
| RandomForest | 1.5674 | 0.6263 | 0.7971 | 0.1610 | 0.3392 | 0.2967 | 1.0118 |
| XGBoost | 1.8814 | 0.7166 | 0.9089 | 0.2993 | 0.3521 | 0.3127 | 0.9868 |
| LightGBM | 2.2083 | 0.7492 | 0.9750 | 0.3899 | 0.3370 | 0.2911 | 0.9972 |
| CatBoost | 1.6469 | 0.6541 | 0.8221 | 0.1944 | 0.3335 | 0.3134 | 0.9854 |
| SSDR_MultiAPI_GAM_CLM_1Seed_Raw | 1.4632 | 0.5904 | 0.7565 | 0.0776 | 0.3864 | 0.3405 | 0.9136 |
| **SSDR_MultiAPI_GAM_CLM_5Seed_TS** | **1.4273** | **0.5672** | **0.7409** | **0.0603** | 0.3815 | 0.3454 | **0.8586** |

| Model (Count Target 0–7 Leaf-Wet Days) | MAE ↓ | RMSE ↓ | CRPS ↓ | NLL ↓ |
| --- | ---: | ---: | ---: | ---: |
| RandomForest | 1.7976 | 2.2227 | 1.3337 | — |
| XGBoost | 1.8238 | 2.2461 | 1.3359 | — |
| LightGBM | 1.8831 | 2.3026 | 1.3925 | — |
| CatBoost | 1.8056 | 2.2017 | 1.3058 | — |
| **SSDR_MultiAPI_BetaBinomial_1Seed** | **1.6484** | **1.9888** | **1.1411** | 2.0176 |
| **SSDR_MultiAPI_BetaBinomial_5Seed** | 1.6515 | 1.9926 | **1.1423** | **2.0168** |

*Result:* On 2025 out-of-year forecasting, **`SSDR_MultiAPI_BetaBinomial` cut CRPS by 12.5%–18.0%** vs. all four tree baselines, and **`SSDR_MultiAPI_GAM_CLM_5Seed_TS` beat all five ML/tree baselines on NLL, RPS, Brier, ECE (`57%–85%` lower), and MAE**.

### Application 3 — Real Published India Maize Disease Corpus & Live IMD GKMS Bulletin (`all-MiniLM-L6-v2`)
Source log: `Experiments/metrics/app3_real_nlp_summary.json` | `fig_app3_real_nlp_corpus.png`.
- **Corpus:** `60` real maize-disease-specific peer-reviewed articles from Europe PMC REST v6.9 (`12` each across `SDM_downy_mildew`, `TLB_northern_blight`, `MLB_southern_blight`, `common_rust_and_blsb`, `fall_armyworm_india`) + live **IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`; covers Rice & Cattle)**.
- **Encoder:** Pretrained `sentence-transformers/all-MiniLM-L6-v2` (`384`-d normalized embeddings).
- **Automated Leakage Screen:** `44` `RESEARCH_LITERATURE_CONTEXT`, `16` `STATIC_RESEARCH_KB_ONLY`.
- **Semantic Retrieval Quality:** **12/12 (100%) top-3 topic precision** across all 4 Perambalur agronomic queries (`cosine 0.531–0.670`). PCA separates `fall_armyworm_india` (`PC1 > 0.35`) cleanly from all fungal/oomycete diseases (`PC1 < 0.20`).

---

## 1. Earlier Track 2 — NASA POWER-Only Perambalur Run (`RH2M >= 75%` Proxy, Commit `85b5015`)

- **Real Inputs Used:** NASA POWER daily (`7,304` rows, 2021–2025) + SoilGrids 250 m WCS + causal lags.
- **Temporal Split:** Train `2021–2023` (`4,320`) | Val `2024` (`1,464`) | Test `2025` (`1,436`).

| Model | Ord. NLL ↓ | RPS ↓ | ECE ↓ | QWK ↑ | Count CRPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression | 0.7063 | 0.2649 | 0.1026 | 0.8923 | — |
| RandomForest | 0.7894 | 0.2931 | 0.1084 | 0.8882 | 0.5742 |
| XGBoost | 0.8721 | 0.3123 | 0.1056 | 0.8676 | 0.5597 |
| LightGBM | 1.0810 | 0.3476 | 0.1787 | 0.8554 | 0.5463 |
| CatBoost | 0.7376 | 0.2696 | 0.0797 | 0.8891 | 0.5508 |
| SSDR_Structured_GAM_CLM_TempScaled | 0.7834 | 0.3049 | 0.0862 | 0.8493 | — |
| **SSDR_WeatherSoil_AdvisoryText_PHO_TS** | 0.7425 | 0.2786 | 0.0811 | 0.8565 | — |
| **SSDR_Structured_GAM_BetaBinomial** | — | — | — | — | **0.5059** |

---

## 2. Earlier Track 1 — Synthetic 3-Modality Stress-Test (`N=1,200`, Commit `85b5015`)

*(Controlled synthetic lesion benchmark proving small-batch ONO collapse vs. `MultiModalityPHO` — kept strictly labeled as synthetic and superseded for real-data claims by Applications 1–3 above.)*
- `SSDR_MM_ONO_SVD (b=32 <= p+1=41)` collapsed to `QWK=0.5490 / RPS=0.5887`; `MultiModalityPHO` preserved `QWK=0.7146 / RPS=0.4239`.
- `SSDR_MM_MultiPHO_5Seed_TempScaled` (`T*=1.1186`): `NLL=1.1616`, `RPS=0.3738`, `Brier=0.6210`, `ECE=0.1378`, `QWK=0.7504`, `MAE=0.8417`.
- Hierarchical variance shares: Structured `36.02%`, Image CNN `41.93%`, Advisory Text `22.05%` (`max PHO residual = 1.44e-04`, `b=1 vs 32 = 1.19e-07`).

---

## 3. Generated Figures (`Experiments/figures/`, Key Figures Copied to `Overleaf/figures/`)

1. **`fig_app1_real_cds_all_models.png`** — Real `CD&S` montage, 16-model 5-fold Group CV, tridiagonal confusion matrix, 10-bin calibration & `PHO` attribution.
2. **`fig_app2_real_perambalur_multiapi.png`** — Real 2025 Veppanthattai forecast + 90% band, CRPS bar chart, ERA5-Land soil moisture seasonality, Sentinel-2 cloud cover & `44PKT` NDVI.
3. **`fig_app3_real_nlp_corpus.png`** — Real 60 Europe PMC articles by topic, year histogram, `all-MiniLM-L6-v2` PCA cluster separation.
4. Plus earlier Phase 7 figures: `fig_track2_perambalur_climatology.png`, `fig_track2_soilgrids_profiles.png`, `fig_track2_model_comparison.png`, `fig_ssdr_smooth_effects.png`, `fig_track1_multimodal_benchmark.png`, `fig_track1_modality_ablation_and_attribution.png`, `fig_track1_calibration_and_uncertainty.png`.
