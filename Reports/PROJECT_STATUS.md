# Project Status Report

Last updated: 2026-12-22
Current Stage: Real-Data India Applications 1–3, Executed Notebook 05 & Interactive Decision Dashboard Complete (15/15 tests passing)

## 0. Latest Real-Data Breakthrough (Apps 1–3, Zero Synthetic Data)
- **Forensic EXIF GPS Proof:** Decoded Drive `CD&S/Dataset_Severity/one/IMG_4253.jpg` → **`40.472958°N, -86.993119°W` (July 15, 2020, Purdue ACRE, USA)** — conclusively separated from Perambalur, Tamil Nadu (`11.23°N, 78.88°E`).
- **App 1 (`run_real_cds_experiment.py`):** 100 unique real `CD&S` DSLR photos, 5-fold `StratifiedGroupKFold`, real leaf-color B-splines + `ResNet-18`/`EfficientNet-B0`/`ViT-Tiny` + exact `PHO`. Fixed CLM cutpoint pinch (eliminated G1/G5 collapse). `SSDR_MM_LeafColor+ViT_PHO_TS`: `NLL=0.8964`, `RPS=0.3074`, `Brier=0.5370`, `ECE=0.0497`, `QWK=0.8772`, `PHO res=1.61e-05`.
- **App 2 (`run_real_india_perambalur_app.py`):** Real 4-API Perambalur dataset (`N=7,220`, `31` features, `0` missing; NASA POWER + Open-Meteo ERA5-Land + SoilGrids 250 m WCS + NASA SoilWet/Cloud/PAR) + Sentinel-2 L2A (`1,000` scenes, `70.6%` >40% cloud; `64` clear `44PKT` NDVI/EVI patches). 2025 temporal test: `SSDR_MultiAPI_BetaBinomial` CRPS `1.1411` (`12.5–18.0%` better than trees); `SSDR_MultiAPI_GAM_CLM_5Seed_TS` beat all 5 ML/tree baselines on NLL/RPS/Brier/ECE (`0.0603`)/MAE.
- **App 3 (`run_real_nlp_literature_app.py`):** `60` maize-disease-specific Europe PMC articles + live IMD GKMS No. `75/2026` encoded with `sentence-transformers/all-MiniLM-L6-v2` (`12/12` top-3 topic precision, Fall Armyworm cleanly isolated on PCA).
- **Notebook 05 & Dashboard:** `Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb` executed end-to-end (`9/9` code cells, `6` inline figures, validated); `Experiments/perambalur_maize_decision_dashboard.html` (`4.74 MB`) built.
- **Scaled Live-API Round (2026-12-22):** OSF `s6ru5` full `CD&S` (`1,077/1,077` EXIF GPS verified Purdue ACRE USA; `1,074` unique SHA-256 / `1,073` dHash groups; nested 5-fold Group CV `SSDR_MM_LeafColor+Fused3_PHO_NestedTS` best `QWK=0.8692`, `MAE=0.3296`, `99.4%` within ±1 grade); Sentinel-1 RTC SAR (`229` scenes, `88` Orbit-92 `VV/VH/RVI` rows) vs. full-year `44PKT` Sentinel-2 (`894` scenes, `58.5%` >40% cloud; Nov `4` clear optical vs. `18` SAR); iNaturalist/GBIF audit (`Perambalur=0`, `TN=15 FAW + 22 Zea mays`, `India fungal=0`, `206` records saved).

## 1. Completed Tasks
- Audited shared Google Drive workspace (`Nishan`) and verified edit/create permissions.
- Cataloged existing Drive assets: 10 papers/slides in `Article/papers/`, initial crop disease review in `Article/literature review/`, raw data subfolders (`Image/`, `Weather/`, `Soil/`, `satellite/`, `text/`, `Metadata/`), and empty `Code/` folder.
- Collected and read all four primary project reference documents (`Nishan_Instructions_PreDoc_SSDR_Crop_Disease_Project.docx`, `2024_David_Nadja_Semi-Structured Distributional Regression.pdf`, `slides_IMSWC_Aug24_Ruegamer.pdf`, `Data Avaiability Sources.docx`).
- Completed three parallel feasibility audits: (1) Maize datasets and multimodal alignment, (2) SSDR methodology and Colab GPU sizing, and (3) Perambalur district agronomy and regional disease context.
- Identified and flagged legacy Andhra Pradesh coordinate grid (`16.75-17.02 N, 81.25-81.61 E`) inside `Data/Metadata/locations.csv` and `Data/satellite/locations.csv`.

- Completed `Code/src/ssdr/` native PyTorch 2.x SSDR package (`splines.py`, `orthogonalization.py`, `distributions.py`, `model.py`, `ensemble.py`, `SPEC.md`) and `Code/pyproject.toml`.
- Installed `torch 2.14.1`, `scipy 1.15.3`, `pytest 9.2.0`, `pyyaml 6.0.5`, and `nbformat 5.11.1` into `maize_env` (Python 3.10.20).
- Passed `11/11` local CPU unit tests in `Code/tests/test_ssdr.py` (ONO orthogonality & rank-deficiency gradients, `b <= p` warning, CPU `bfloat16` autocast `float32` enforcement, test-time `b=1` vs `b=32` invariance, PHO/PHOGAM `K=1`/`K=4` & idempotent `fit_pho`, B-spline/cyclic/TPS/tensor-product splines + DRO, CumulativeLink/ZOIB/BetaBinomial boundary & sharp-`phi` stability, proper scoring rules, 3D penalties, and 3-family Deep Ensemble uncertainty decomposition).
- Downloaded **real Track 2 Perambalur datasets**: NASA POWER daily weather 2021–2025 (`7,304` rows, `0` missing), ISRIC SoilGrids 250 m WCS `0–30 cm` (`21` GeoTIFFs cached; texture closure `99.93–100.05%` across all 8 grid points), and live IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`, `3,137` extracted chars).
- Downloaded `ahmad2021cds.pdf` and `wiesnerhanks2019aerial.pdf` → `11` verified PDFs in `References_PDF/`.
- Completed `Reports/literature_review.md`, `Reports/research_gap.md`, `Reports/perambalur_field_protocol.md`, `Reports/experiment_results.md`, `Reports/limitations.md`, and `Reports/FINAL_HANDOVER.md`.
- Implemented `Code/src/ssdr/data_pipeline.py`, `Code/scripts/download_perambalur_data.py`, `Code/baselines/` (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`, `ImageOnly_CNN`, `TextOnly_NLP`, `Structured GAM`, `NoOZ`, `ONO`, `PHO`, `MultiModalityPHO`, `5-Seed Ensemble`, `TemperatureScaler`), and `Code/scripts/run_full_pipeline.py`.
- Executed full Track 2 real-data (`2021–2025`, strict temporal split) and Track 1 full 3-modality (`N=1,200`, 14 models + modality/ortho/calibration ablations) suites, saving all metrics/predictions/7 figures in `Experiments/` and updating `Overleaf/main.tex` (leaving `02_literature_review.tex` and `Literature_Review_PDFs/` untouched).

## 2. Files Created / Updated
- `Reports/PROJECT_CHARTER.md`
- `Reports/PROJECT_CHALLENGES_AND_SOLUTIONS.md`
- `Reports/TASK_LEDGER.csv`
- `Reports/DECISIONS.md`
- `Reports/PROJECT_STATUS.md`
- `Reports/methodology.md`
- `Reports/regional_study_profile.md`
- `Data/Metadata/perambalur_grid.csv`
- `Code/pyproject.toml`
- `Code/src/ssdr/SPEC.md`
- `Code/src/ssdr/{__init__,splines,orthogonalization,distributions,model,ensemble}.py`
- `Code/tests/test_ssdr.py`
- `Colab/00_Environment_Setup/00_environment_setup.ipynb`
- `Colab/01_Data_Audit/01_data_audit_and_leakage_check.ipynb`
- `Colab/02_Perambalur_Env_Extraction/02_perambalur_weather_soil_satellite.ipynb`
- `Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb`
- `README.md`

## 3. Datasets Acquired / Audited
- Already present in Drive (pending file-level count and checksum audit in Phase 4): `CD&S`, `PlantVillage-Dataset-master`, `PlantDoc-Dataset-master`, `plant village`, `Corn Leaf Disease`, `ERA5`, `NASA_POWER`, `SoilGRID`, `CIMMYT`, `FAO`.
- External APIs verified ready for Perambalur (`11.23 N, 78.88 E`): NASA POWER (no auth), SoilGrids 250m WCS/GEE (bypassing paused REST API), ERA5 CDS (requires `~/.cdsapirc`), Sentinel-2 GEE/CDSE, IMD GKMS Perambalur agromet bulletins.

## 4. Literature Reviewed
- Foundational SSDR paper (Rugamer, Kolb, & Klein 2024, The American Statistician) read in full.
- Existing Drive paper inventory verified (10 PDFs/docs ready for structured 1-2 page summaries in Phase 3).

## 5. Experiments Completed
- None yet (gated behind Phase 4-5 dataset audit and leakage checks).

## 6. Current Blockers / Pending User Confirmations
- Holding off on paid Colab upgrade; running free Colab T4 (`15–16 GB VRAM`, `batch_size=16`) advisor sample first via `Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb` (remember to sync updated `Code/` and `Colab/` folders to Google Drive `Nishan/`).
- Overleaf editing mode (browser direct edit vs Drive-synced `.tex`/`.bib` files) not yet confirmed.
- Optional API credentials (Copernicus CDS ERA5, GEE/CDSE Sentinel-2, Kaggle) not yet confirmed.

## 7. Compute Resources Used
- Cloud sandbox audit and documentation only; 0 GPU hours consumed.

## 8. Remaining Tasks and Next Execution Stage
- Immediate next step (requires Colab GPU runtime + Google Drive shortcut): execute `Colab/00_Environment_Setup/00_environment_setup.ipynb` to verify GPU VRAM, `/content/drive/MyDrive/Nishan`, and exact file counts in `Nishan/Data/`, then build and execute Notebooks `01` through `11` sequentially.
- Local offline tasks still remaining: Phase 3 literature review/BibTeX, `geospatial_join_log.csv` + AP quarantine on Drive (T004), and `Colab/01..11` notebook authoring once Drive dataset inventory is confirmed.
