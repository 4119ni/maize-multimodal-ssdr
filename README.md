# maize-multimodal-ssdr

PyTorch 2.x implementation of Multimodal Semi-Structured Distributional Regression (SSDR) for maize (*Zea mays* L.) foliar disease severity and agro-climatic risk forecasting.

Combines structured additive predictors (linear terms, penalized cubic B-splines, cyclic day-of-year splines, 2D thin-plate splines) with pretrained vision (`timm`) and text (`transformers`) backbones using Post-Hoc Orthogonalization (PHO) so neural branches do not absorb interpretable covariate effects. Outputs calibrated conditional distributions via Cumulative Link (ordinal), Beta-Binomial (bounded count), and Zero-One-Inflated Beta (proportion) heads.

- **Study crop:** Maize (*Zea mays* L.)
- **Core vision benchmark (Track 1):** Purdue CD&S `Dataset_Severity` (Northern Leaf Spot, grades 1–5; OSF [`s6ru5`](https://osf.io/s6ru5/))
- **Regional weather-risk study (Track 2):** Perambalur district, Tamil Nadu, India (`10.90–11.50°N, 78.67–79.50°E`; `Perambalur`, `Veppanthattai`, `Alathur` blocks)
- **Interactive dashboard:** [Experiments/perambalur_maize_decision_dashboard.html](Experiments/perambalur_maize_decision_dashboard.html) (4.74 MB self-contained HTML)
- **Executed notebook:** [Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb](Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb)

## Validation Protocol

EXIF GPS inspection of all 1,077 Purdue CD&S images places them inside `40.472947–40.473206°N, -86.993142 to -86.993033°W` (West Lafayette, IN, USA) on two capture dates (`2020-07-15`: `n=171`; `2020-07-19`: `n=906`). Legacy Drive `locations.csv` and `Data/Weather/NASA_POWER/*` files belong to Andhra Pradesh (`15–18°N, 79–83°E`) and are quarantined. Tracks are kept separate:

- **Track 1:** Public field severity imagery (`CD&S` NLS 1–5; `Cornell NLB` lesion annotations) and synthetic orthogonalization stress tests.
- **Track 2:** Perambalur multi-API weather, reanalysis, soil, satellite, and agromet text data (environmental leaf-wetness risk proxy, not observed disease severity).

## Main Results

### App 1: Purdue CD&S Field Severity (Nested 5-Fold `StratifiedGroupKFold`, `n=1,074` unique)

Raw OSF archive has 1,077 files; SHA-256 and dHash64 (`Hamming <= 4`) deduplication leaves 1,074 unique images across 1,073 groups. Inner validation folds fit scalar temperature `T*` without reading outer test folds. Full table: [Experiments/metrics/app1_real_cds_1077_all_models.csv](Experiments/metrics/app1_real_cds_1077_all_models.csv).

| Model | NLL | RPS | Brier | ECE (10-bin) | QWK | Acc | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression (R18+Color)` | **0.7683** | 0.2479 | 0.4492 | 0.0621 | 0.8410 | 0.6648 | 0.3566 |
| `RandomForest (R18+Color)` | 0.8980 | 0.2985 | 0.4899 | 0.1264 | 0.8025 | 0.6397 | 0.3911 |
| `XGBoost (R18+Color)` | 0.7732 | **0.2456** | 0.4384 | 0.0906 | 0.8348 | **0.6825** | 0.3464 |
| `LightGBM (R18+Color)` | 0.9643 | 0.2643 | 0.4815 | 0.1707 | 0.8286 | 0.6713 | 0.3585 |
| `CatBoost (R18+Color)` | 0.7819 | 0.2551 | **0.4381** | **0.0511** | 0.8254 | 0.6713 | 0.3566 |
| `SSDR_StructColor_GAM_CLM` | 1.0558 | 0.3626 | 0.5911 | 0.0345 | 0.7497 | 0.5289 | 0.5028 |
| `SSDR_CLM_ViT_Tiny_5Seed_NestedTS` | 0.8191 | 0.2500 | 0.4777 | 0.1228 | 0.8636 | 0.6648 | 0.3436 |
| `SSDR_MM_LeafColor+Fused3_PHO_NestedTS` | 0.8134 | 0.2497 | 0.4728 | 0.1140 | **0.8692** | 0.6760 | **0.3296** |

Proportional-odds CLM shares one slope vector across four thresholds, giving the best QWK (`0.8692`), MAE (`0.3296`), and 1,068/1,074 (99.4%) predictions within 1 grade (`max_pho_residual = 1.34e-04`, `inv_err = 1.48e-05`, color share `86.53%`, orthogonal vision share `13.47%`). Unconstrained 4-class `LogisticRegression` and `CatBoost` remain lower on NLL/Brier/ECE.

### App 2: Perambalur 4-API Leaf-Wetness Risk (2025 Temporal Test, `n=1,436`)

Features (`31`, 0 missing) merge NASA POWER AG, Open-Meteo ERA5-Land, NASA POWER `GWETTOP`/`GWETROOT`/`CLOUD_AMT`/`PAR`, and ISRIC SoilGrids 250 m WCS (`0–30 cm`). Train: 2021–2023 (`4,320`), Val: 2024 (`1,464`), Test: 2025 (`1,436`). Target is forward 7-day count of days with `T - Tdew <= 4 C`, `RH >= 80%`, or `rain >= 3 h`.

- Count `0–7`: `SSDR_MultiAPI_BetaBinomial_1Seed` CRPS **`1.1411`**, RMSE **`1.9888`** (`5Seed`: CRPS `1.1423`, NLL `2.0168`) vs. `CatBoost` `1.3058`, `RandomForest` `1.3337`, `XGBoost` `1.3359`, `LightGBM` `1.3925`.
- Ordinal `0–4`: `SSDR_MultiAPI_GAM_CLM_5Seed_TS` NLL **`1.4273`**, RPS **`0.5672`**, Brier **`0.7409`**, ECE **`0.0603`**, MAE **`0.8586`** (`LogisticRegression` QWK `0.4037` vs. `0.3815`).
- Satellite audit (2021–2025): 894 full-year Sentinel-2 L2A scenes on tile `44PKT` (`58.5%` >40% cloud; November: 4 clear scenes <20% cloud vs. 18 Sentinel-1 RTC scenes out of 229 total). Causal Orbit-92 SAR (`22` dates, `88` rows) stayed neutral for SSDR (`CRPS 1.1423 -> 1.1438`) and slightly improved `RandomForest` (`1.3337 -> 1.3169`).

### App 3: Literature Indexing & Public GPS Audit

- `sentence-transformers/all-MiniLM-L6-v2` (384-d) over 60 maize-disease Europe PMC abstracts (12 x 5 topics) and live IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`, covering Rice and Cattle): 12/12 top-3 topic retrieval matches; 44 context / 16 static KB-only after keyword leakage screening.
- iNaturalist v1 and GBIF v1 audit (presence-only, `is_severity_label=False`): Perambalur (`32493`) = 0; Tamil Nadu (`6842`) = 15 *Spodoptera frugiperda*, 22 *Zea mays*; India = 95 iNat + 6 GBIF *S. frugiperda*, 0 fungal maize pathogens.

### Controlled Stress Test & Early T4 Smoke Run

- Track 1 synthetic stress test (`N=1,200`, `b=32 <= p+1=41`): ONO-SVD collapsed to `QWK=0.5490 / RPS=0.5887`; `MultiModalityPHO` kept `QWK=0.7146 / RPS=0.4239` (5-seed + TS: `NLL=1.1616, RPS=0.3738, QWK=0.7504`, variance shares: structured `36.02%`, image `41.93%`, text `22.05%`).
- Colab T4 smoke test (Notebook 03, `n=160`, `b=16`, AMP `bfloat16`): `340.77 MB` peak VRAM, PHO residual `5.68e-06`, batch invariance `3.73e-08`.

## Quickstart

```bash
conda activate maize_env

# Unit tests (15 tests)
cd Code && PYTHONPATH=src pytest -v tests/test_ssdr.py && cd ..

# Reproduce data fetches (no API keys required)
python Code/scripts/download_perambalur_data.py
python Code/scripts/download_multimodal_real_apis.py
python Code/scripts/download_sar_and_india_geo_apis.py
python Code/scripts/download_all_cds_osf.py

# Reproduce experiments, dashboard, and Notebook 05
python Code/scripts/run_real_cds_1077_nested.py
python Code/scripts/run_real_india_perambalur_app.py
python Code/scripts/run_real_perambalur_sar_fusion.py
python Code/scripts/run_real_nlp_literature_app.py
python Code/scripts/build_india_dashboard.py
python Code/scripts/build_notebook05.py
```

Raw image downloads (`Data/Raw/`) are gitignored. Tracked manifests live in `Data/Metadata/`.

## Repository Layout

| Path | Contents |
| --- | --- |
| `Code/src/ssdr/` | PyTorch SSDR package (`splines.py`, `orthogonalization.py`, `distributions.py`, `model.py`, `ensemble.py`, `data_pipeline.py`, `SPEC.md`) |
| `Code/baselines/` | `LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost` in torch-free worker `_tree_worker.py` (avoids macOS `libomp` SIGSEGV) |
| `Code/scripts/` | API fetchers, experiment runners, dashboard and notebook builders |
| `Code/tests/test_ssdr.py` | 15 pytest checks for ONO, PHO, `MultiModalityPHO`, splines, heads, `TemperatureScaler` |
| `Colab/00..05` | Environment setup, data audit, Perambalur extraction, T4 prototype, Airbnb-replica T4 template, executed NB05 |
| `Data/` | Perambalur weather, ERA5-Land, SoilGrids, Sentinel-1/2 catalogs, Europe PMC corpus, IMD bulletin, metadata registries ([Data/README.md](Data/README.md)) |
| `Experiments/` | Saved CSV/JSON metrics, OOF/test predictions, 12 figures, HTML dashboard |
| `Overleaf_v2/` | Primary clean `IEEEtran` V2 manuscript (`main.tex`, `literature_review.tex`, `references.bib`, 5 uniform 300-DPI figures via `Code/scripts/generate_ieee_v2_figures.py`) |
| `Overleaf_v1_archive/` | Preserved V1 manuscript archive (`main.tex`, `sections/02_literature_review.tex`, `references.bib`, 14 figures) |
| `Overleaf/` | Original V1 Overleaf working folder (preserved untouched) |
| `Presentation/` | 25-slide `.pptx` and `.pdf` deck |
| `Literature_Review_PDFs/` | 4 standalone thematic review PDFs |
| `References_PDF/` | 11 downloaded open-access PDFs and index ([References_PDF/README.md](References_PDF/README.md)) |
| `Reports/` | Methodology, results, limitations, viva notes, reviewer audit, field protocol, task ledger |
| `configs/project_config.yaml` | Shared region, spline, and experiment defaults |

## Architecture

![Multimodal SSDR Architecture](Overleaf/figures/fig_ssdr_architecture.png)

![Perambalur Study Grid](Overleaf/figures/fig_perambalur_study_grid.png)

![Full CD&S Nested CV](Overleaf/figures/fig_app1_real_cds_1077_nested.png)

![Sentinel-1 SAR vs Sentinel-2](Overleaf/figures/fig_app2_sentinel1_sar_vs_optical.png)

## Notes & Known Limits

- App 2 forecasts an atmospheric proxy, not observed field severity; Perambalur currently has 0 public geotagged maize disease photos on iNaturalist/GBIF.
- Purdue CD&S images come from a single plot over two dates (`2020-07-15` and `2020-07-19`). See [Reports/limitations.md](Reports/limitations.md) for full caveats.
- MaizeGeo3M `20°N–50°N` latitude-overlap sensitivity check (`Experiments/metrics/track3_maizegeo3m_lat_overlap_sensitivity.json`, `n=141` across `75` `2°×2°` blocks): restricting to overlapping latitudes lowers latitude-only shortcut AUC from `0.710` to `0.6304` and drops environment-only `SSDR_Env_GAM_Only` to `AUC=0.6522` (`0.5755` on fresh refit), whereas multimodal `SSDR Tri-Modal PHO` retains `AUC=0.9224` (`NLL=0.4191`) and `CatBoost (All 3)` retains `AUC=0.9834` (`NLL=0.1848`).
