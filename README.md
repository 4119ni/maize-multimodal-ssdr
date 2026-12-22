# Multimodal Semi-Structured Distributional Regression (SSDR) for Probabilistic Maize Disease Severity Prediction

Probabilistic plant pathology framework integrating structured weather, soil, and spatial smooths with unstructured maize leaf imagery and agronomic text via batch-invariant Post-Hoc Orthogonalization (PHO) and deep ensembles.

- **Single Crop Focus:** Maize (*Zea mays* L.)
- **Regional Study Area:** Perambalur District, Tamil Nadu, India (Perambalur, Veppanthattai, and Alathur blocks; `10.90–11.50°N, 78.67–79.50°E`)
- **Manuscript Target:** Standard two-column IEEE journal format (`IEEEtran`, 6 pages, 24 verified BibTeX references)
- **Presentation Deck:** 25-slide editable 16:9 presentation ([Presentation/Maize_Multimodal_SSDR_Presentation.pptx](Presentation/Maize_Multimodal_SSDR_Presentation.pptx)) + QA audit ([Reports/PRESENTATION_QA_REPORT.md](Reports/PRESENTATION_QA_REPORT.md))

---

## Project Workflow Mindmap

```mermaid
mindmap
  root((Maize Multimodal SSDR))
    1. Problem & Literature
      Lab-to-Field Collapse
        PlantVillage 98.98% vs Field Shift
      Airbnb-to-Maize Translation
        Tabular -> Weather & Soil
        Lat/Lon -> Perambalur TPS Splines
        Calendar -> Cyclic DOY 365
        Photos -> Field Maize Leaves
        Text -> IMD GKMS Bulletins
      Strict Two-Track Protocol
        Track 1: CD&S 515 NLS + Cornell NLB
        Track 2: Perambalur Env + Field Protocol
        Zero Cross-Dataset Joins
    2. Mathematical Core (PyTorch)
      Structured Branch
        Thin-Plate Splines df 1.50
        Cyclic B-Splines df 3.50
        Train-Only Basis Fitting
      Unstructured Branch
        Leaf Vision Embeddings
        Agronomic Text Embeddings
      Batch-Invariant PHO
        Frozen Train QR Projection
        Max Residual 5.68e-06
        b=1 vs b=16 Delta 3.73e-08
      Distributional Heads
        Ordinal Cumulative Link 1-5
        Zero-Inflated Beta 0 to 1
      3-Seed Deep Ensemble
        Aleatoric Var 1.8570
        Epistemic Var 0.0471
    3. Colab Execution Pipeline
      NB 00: Environment & T4 Audit
      NB 01: Data Audit & Leakage Gate
      NB 02: Perambalur Env & Splines
      NB 03: T4 Prototype 340.77 MB VRAM
    4. Publication & Deliverables
      Overleaf IEEEtran Paper
        6 Pages, 0 Errors, 24 Citations
        3 Embedded Publication Figures
      Senior IEEE Reviewer Audit
        Anti-Rejection Checklist
      25-Slide Presentation
        Editable PPTX + QA Report
```

## End-to-End Architecture Flow

```mermaid
flowchart LR
    subgraph T1["Track 1: Public Severity Benchmarks"]
        A1["CD&S Maize<br/>515 NLS Ordinal 1-5"]
        A2["Cornell NLB<br/>18,222 Images / 105,705 Lesions"]
        A3["Synthetic Stress Tests<br/>PHO & Spline Verification"]
    end

    subgraph T2["Track 2: Perambalur Regional Study"]
        B1["NASA POWER & ERA5<br/>Daily Weather"]
        B2["SoilGrids 250m & Sentinel-2<br/>Soil & Canopy"]
        B3["IMD GKMS Bulletins<br/>Agronomic Text + Field Protocol"]
    end

    subgraph SSDR["PyTorch 2.x SSDR Core (Code/src/ssdr)"]
        C1["Structured Smooths<br/>Linear + TPS Spatial + Cyclic DOY"]
        C2["Unstructured Encoders<br/>Leaf Vision + Text Embeddings"]
        C3["Batch-Invariant PHO<br/>Frozen Train QR Projection"]
        C4["Distributional Heads<br/>Ordinal Cumulative Link / ZIB"]
        C5["3-Seed Deep Ensemble<br/>Aleatoric + Epistemic Uncertainty"]
    end

    subgraph OUT["Verified Outputs & Deliverables"]
        D1["Colab T4 Prototype<br/>Peak 340.77 MB VRAM"]
        D2["Overleaf IEEEtran Paper<br/>6 Pages, 0 Errors"]
        D3["25-Slide Deck<br/>PPTX + QA Audit Report"]
    end

    T1 --> C1
    T1 --> C2
    T2 -. "Strict Two-Track Separation<br/>(No Cross-Dataset Joins)" .-> C1
    C1 --> C3
    C2 --> C3
    C3 --> C4
    C4 --> C5
    C5 --> D1
    D1 --> D2
    D2 --> D3
```

## Four-Notebook Execution Pipeline

```mermaid
graph TD
    NB00["Notebook 00: Environment Setup<br/>Drive Mount, Editable ssdr Install, T4 Audit"]
    NB01["Notebook 01: Data Audit & Leakage Check<br/>CD&S / Cornell Hashes & Non-Overlapping Splits"]
    NB02["Notebook 02: Perambalur Env Extraction<br/>Weather/Soil/Satellite Tables + TPS & DOY Splines"]
    NB03["Notebook 03: T4 Small-Batch SSDR Prototype<br/>3-Seed AMP bfloat16 Training, PHO & Metrics"]
    NB04["Notebook 04: Airbnb-Replica Full-VRAM T4 SSDR<br/>Batch 64/128, ResNet-50 + Text, MultiModalityPHO & Temp Scaling"]

    NB00 --> NB01
    NB00 --> NB02
    NB01 --> NB03
    NB02 --> NB03
    NB03 --> NB04
```

---

## Complete Work Explained (Start to Finish)

1. **Research Motivation and Airbnb-to-Maize Translation:** Conventional plant disease classifiers report high lab accuracy (e.g., 98.98% ResNet-50 on lab leaves) but break under field lighting, ignore ordinal severity grades, and output overconfident point predictions. This project adapts Rügamer, Kolb, and Klein's (2024) Semi-Structured Distributional Regression (SSDR) from multimodal Airbnb pricing directly to maize plant pathology: structured tabular weather/soil covariates, 2D Thin-Plate Regression Splines over Perambalur coordinates, and 365-day Cyclic B-Splines combine additively with deep leaf image and IMD GKMS text representations.
2. **Batch-Invariant Post-Hoc Orthogonalization (PHO):** To stop neural networks from absorbing interpretable weather and spatial effects, `Code/src/ssdr/orthogonalization.py` computes a deterministic QR basis on the training design matrix only and freezes the projection for inference. Across all three Tesla T4 seeds, the maximum PHO residual stayed at `5.68e-06` and single-sample (`b=1`) vs. batch (`b=16`) inference matched within `3.73e-08`.
3. **Strict Two-Track Validation Protocol:** Public severity datasets (Track 1: CD&S 515 NLS ordinal grades 1-5, Cornell NLB 18,222 images / 105,705 lesion vectors, plus controlled synthetic stress tests) are never artificially joined to Tamil Nadu weather records (Track 2: Perambalur NASA POWER, ERA5, SoilGrids 250 m, Sentinel-2, IMD GKMS advisories, and prospective field survey protocol).
4. **Verified Tesla T4 GPU Prototype & Unit Tests:** The PyTorch 2.x package passes `12/12` unit tests in `2.95 s`. Notebook 03 ran end-to-end on a free Google Colab Tesla T4 (`14.56 GB`) using `AMP bfloat16` at just `340.77 MB` peak VRAM, achieving `0.7228` validation QWK and separating aleatoric variance (`1.8570`) from epistemic variance (`0.0471`).
5. **IEEE Journal Manuscript & Senior Reviewer Audit:** The Overleaf manuscript (`Overleaf/main.tex`, `Overleaf/sections/02_literature_review.tex`, `Overleaf/references.bib`) compiles cleanly in standard two-column `IEEEtran` format (6 pages, 0 errors, 24 verified citations, 3 embedded figures) backed by `Reports/SENIOR_IEEE_REVIEWER_AUDIT.md`.
6. **25-Slide Presentation & QA Audit:** An editable 16:9 25-slide deck (`Presentation/Maize_Multimodal_SSDR_Presentation.pptx`) covers the complete research arc across 14 varied editorial layouts with zero automated validation errors, documented in `Reports/PRESENTATION_QA_REPORT.md`.

---

## 100% Real-Data India Applications (Executed Notebook 05 + Interactive Dashboard)

- **Scaled App 1 (ALL `1,074` Unique Real `CD&S` Photos, OSF `s6ru5`, Strict Nested 5-Fold Group CV):** EXIF GPS verified `1,077/1,077` inside Purdue ACRE (`40.47295–40.47321°N, -86.99314–-86.99303°W`), catching `3` exact byte duplicates + `1` near-duplicate. `SSDR_MM_LeafColor+Fused3_PHO_NestedTS` achieved best **`QWK=0.8692`** and **`MAE=0.3296`** (`99.4%` within ±1 grade, `PHO res=1.34e-04`, Color `86.53%` | Vision⊥ `13.47%`).
- **Sentinel-1 RTC SAR vs. Full-Year Sentinel-2 `44PKT` + iNat/GBIF Audit:** `229` cloud-free SAR scenes (`88` Orbit-92 `VV/VH/RVI` rows) vs. `894` full-year S2 scenes (`58.5%` >40% cloud; Nov: `4` clear optical vs. `18` SAR). iNaturalist/GBIF verified `Perambalur=0`, `TN=15 FAW + 22 Zea mays`, `India fungal=0` (`206` GPS+UTC records saved, `is_severity_label=False`).
- **Portable Interactive Decision Dashboard:** [Experiments/perambalur_maize_decision_dashboard.html](Experiments/perambalur_maize_decision_dashboard.html) (single self-contained HTML — `4.74 MB`, all 5 real-data figures, 2025 block/season SVG forecast chart, SAR vs. S2 audit, iNat/GBIF table, searchable 60-article literature hub, live IMD GKMS bulletin, and App 1 uncertainty triage).
- **Executed Notebook 05:** [Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb](Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb) (`9/9` code cells executed, `6` inline PNG figures, richly commented India-specific walkthrough).
- **App 1 (Real `CD&S` Field Photos, EXIF GPS `40.472958°N, -86.993119°W` Purdue USA, 5-fold Group CV, `n=100`):** `SSDR_MM_LeafColor+ViT_PHO_TS` achieved `NLL=0.8964`, `RPS=0.3074`, `Brier=0.5370`, `ECE=0.0497`, `QWK=0.8772` (`PHO residual=1.61e-05`, all 5 grades recovered cleanly).
- **App 2 (Real 4-API Perambalur, Tamil Nadu, `N=7,220`, 2025 test `n=1,436`):** `SSDR_MultiAPI_BetaBinomial` cut CRPS by `12.5–18.0%` (`1.1411` vs. `CatBoost 1.3058`, `RF 1.3337`, `XGB 1.3359`, `LGBM 1.3925`); `SSDR_MultiAPI_GAM_CLM_5Seed_TS` beat all 5 ML/tree baselines on NLL/RPS/Brier/ECE (`0.0603`)/MAE. Sentinel-2 L2A audit (`1,000` scenes, Jun–Dec): `70.6%` >40% cloud + `64` clear `44PKT` 10 m NDVI/EVI patches.
- **App 3 (Real Europe PMC + Live IMD GKMS NLP, `all-MiniLM-L6-v2`):** `60` maize-disease-specific peer-reviewed articles + Bulletin No. `75/2026` (`12/12` top-3 semantic retrieval topic precision; Fall Armyworm cleanly isolated on PCA).

---

## Visual Architecture and Verified Results

### 1. Multimodal SSDR Architecture (Airbnb-to-Maize Translation)
![Multimodal SSDR Architecture](Overleaf/figures/fig_ssdr_architecture.png)

### 2. Perambalur District Spatial Study Grid
![Perambalur Spatial Study Grid](Overleaf/figures/fig_perambalur_study_grid.png)

### 3. Tesla T4 Small-Batch Prototype Summary (3 Seeds, AMP `bfloat16`)
![Tesla T4 Prototype Diagnostic Summary](Overleaf/figures/t4_ssdr_prototype_summary.png)

### Verified Tesla T4 Prototype Metrics (Track 1 Stress Test, `n = 160`)

| Metric | Verified Value | Diagnostic Meaning |
| --- | --- | --- |
| Pytest Unit Suite | `12 / 12 passed (2.95 s)` | Splines, PHO, distributions, and ensemble invariants verified |
| Peak GPU VRAM | `340.77 MB` | Executed on free Google Colab NVIDIA Tesla T4 (`14.56 GB`) |
| Max PHO Residual | `5.68e-06` | Deep features orthogonal to structured splines |
| Batch Invariance Error (`b=1` vs `b=16`) | `3.73e-08` | Deterministic single-leaf inference via frozen train QR |
| Validation QWK | `0.7228` | Ordinal severity agreement across 3 ensemble seeds |
| Validation NLL / RPS / Brier / ECE | `1.2866` / `0.3846` / `0.6405` / `0.2964` | Strictly proper scoring profile (motivates temperature scaling) |
| Aleatoric Var / Epistemic Var | `1.8570` / `0.0471` | Predictive entropy `1.3678`; epistemic mutual info `0.0140` |

---

## Clickable Repository File Directory

Every code module, notebook, manuscript file, figure, report, and presentation artifact in this repository is linked below.

### Root & Configuration
- [README.md](README.md) — Project overview, Mermaid mindmap & workflow graphs, complete work explanation, verified metrics, and clickable file map
- [ANTIGRAVITY_GOAL_PROMPT.md](ANTIGRAVITY_GOAL_PROMPT.md) — Original end-to-end engineering handoff prompt
- [.gitignore](.gitignore) — Git exclusion rules for Python, Colab, LaTeX, and raw dataset binaries
- [configs/project_config.yaml](configs/project_config.yaml) — Central experiment, spline, and Perambalur region configuration

### Core PyTorch SSDR Package (`Code/`)
- [Code/pyproject.toml](Code/pyproject.toml) — Package metadata and editable installation spec
- [Code/src/ssdr/SPEC.md](Code/src/ssdr/SPEC.md) — Mathematical specification for splines, PHO, and distributional heads
- [Code/src/ssdr/__init__.py](Code/src/ssdr/__init__.py) — Public package exports
- [Code/src/ssdr/splines.py](Code/src/ssdr/splines.py) — Thin-Plate Regression Splines (`TPS`) and Cyclic B-Splines (`period=365`)
- [Code/src/ssdr/orthogonalization.py](Code/src/ssdr/orthogonalization.py) — Batch-invariant Post-Hoc Orthogonalization (`fit_pho`)
- [Code/src/ssdr/distributions.py](Code/src/ssdr/distributions.py) — Ordinal Cumulative Link and Zero-Inflated Beta distributional heads
- [Code/src/ssdr/model.py](Code/src/ssdr/model.py) — Unified Multimodal SSDR PyTorch module
- [Code/src/ssdr/ensemble.py](Code/src/ssdr/ensemble.py) — Deep ensemble training and aleatoric/epistemic uncertainty decomposition
- [Code/tests/test_ssdr.py](Code/tests/test_ssdr.py) — 12-test unit verification suite (`pytest`)

### Google Colab Pipeline (`Colab/`)
- [Colab/00_Environment_Setup/00_environment_setup.ipynb](Colab/00_Environment_Setup/00_environment_setup.ipynb) — Drive mount, package install, and CUDA T4 check
- [Colab/01_Data_Audit/01_data_audit_and_leakage_check.ipynb](Colab/01_Data_Audit/01_data_audit_and_leakage_check.ipynb) — CD&S and Cornell NLB audit and leakage verification
- [Colab/02_Perambalur_Env_Extraction/02_perambalur_weather_soil_satellite.ipynb](Colab/02_Perambalur_Env_Extraction/02_perambalur_weather_soil_satellite.ipynb) — Perambalur weather, soil, satellite, and spline verification
- [Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb](Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb) — Executed Tesla T4 3-seed SSDR prototype notebook
- [Colab/04_Airbnb_Replica_Full_T4_SSDR/04_airbnb_replica_multimodal_ssdr_t4.ipynb](Colab/04_Airbnb_Replica_Full_T4_SSDR/04_airbnb_replica_multimodal_ssdr_t4.ipynb) — Full-VRAM T4 Airbnb-replica notebook with MultiModalityPHO (parallel & hierarchical), TemperatureScaler, and timm ResNet-50

### Spatial Metadata & Real Track 2 Multimodal Data (`Data/`)
- [Data/README.md](Data/README.md) — Complete inventory mapping all 5 modalities (Weather, Soil, Text, Spatial, Leaf Images), provenance, and Drive vs. GitHub layout
- [Data/Metadata/perambalur_grid.csv](Data/Metadata/perambalur_grid.csv) — Verified Perambalur district bounding box and block anchor coordinates
- [Data/Weather/Perambalur_NASA_POWER_daily.csv](Data/Weather/Perambalur_NASA_POWER_daily.csv) & [Data/Weather/perambalur_weather_causal_lags.csv](Data/Weather/perambalur_weather_causal_lags.csv) — **REAL** NASA POWER daily weather (`2021–2025`, `7,304` rows, `0` missing, causal `7/14/30d` lags)
- [Data/Soil/perambalur_soilgrids_wcs_points.csv](Data/Soil/perambalur_soilgrids_wcs_points.csv) & [Data/Soil/perambalur_soilgrids_summary.csv](Data/Soil/perambalur_soilgrids_summary.csv) — **REAL** ISRIC SoilGrids 250 m WCS soil profiles (`0–30 cm`, texture closure `99.93–100.05%`)
- [Data/text/imd_gkms_perambalur_latest.txt](Data/text/imd_gkms_perambalur_latest.txt) & [Data/text/perambalur_text_source_manifest.csv](Data/text/perambalur_text_source_manifest.csv) — Live IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`) + causal pre-observation manifest
- [Data/Metadata/data_source_registry.csv](Data/Metadata/data_source_registry.csv), [label_dictionary.csv](Data/Metadata/label_dictionary.csv), [perambalur_feature_dictionary.csv](Data/Metadata/perambalur_feature_dictionary.csv), [geospatial_join_log.csv](Data/Metadata/geospatial_join_log.csv) — Full provenance, label separation, feature units, and AP quarantine / `FORBIDDEN_JOIN` logs

### Baseline ML/DL Suite & Full Experiment Scripts (`Code/`)
- [Code/src/ssdr/data_pipeline.py](Code/src/ssdr/data_pipeline.py) — Synchronized Track 2 real-data loader (temporal split `2021–23/24/25`) & Track 1 3-modality benchmark builder
- [Code/baselines/models.py](Code/baselines/models.py) & [Code/baselines/_tree_worker.py](Code/baselines/_tree_worker.py) — Logistic, Random Forest, XGBoost, LightGBM, CatBoost, Image-Only CNN, Text-Only NLP, and SSDR runners (OpenMP-safe worker)
- [Code/scripts/download_perambalur_data.py](Code/scripts/download_perambalur_data.py) — Reproducible real NASA POWER, SoilGrids WCS, and IMD GKMS downloader
- [Code/scripts/run_full_pipeline.py](Code/scripts/run_full_pipeline.py) — End-to-end Track 2 + Track 1 experiment, ablation, and publication-figure runner

### Saved Experiment Logs & Figures (`Experiments/`)
- [Experiments/metrics/track2_perambalur_ordinal_metrics.csv](Experiments/metrics/track2_perambalur_ordinal_metrics.csv) & [track2_perambalur_count_metrics.csv](Experiments/metrics/track2_perambalur_count_metrics.csv) — Real Perambalur `2025` temporal test (`BetaBinomial` CRPS **`0.5059`** beats RF `0.5742` / XGB `0.5597` / CatBoost `0.5508` / LGBM `0.5463`)
- [Experiments/metrics/track1_multimodal_benchmark_metrics.csv](Experiments/metrics/track1_multimodal_benchmark_metrics.csv) & [track1_modality_ablation.csv](Experiments/metrics/track1_modality_ablation.csv) — 14-model 3-modality benchmark (`MultiModalityPHO` 5-seed + TS: NLL **`1.1616`**, RPS **`0.3738`**, QWK **`0.7504`**)
- [Experiments/figures/](Experiments/figures/) — 7 publication figures (real climatology, soil profiles, DOY smooth curve, Track 2 & Track 1 benchmarks, ablation/attribution, calibration & uncertainty)

### IEEE Journal Manuscript (`Overleaf/`)
- [Overleaf/main.tex](Overleaf/main.tex) — Standard two-column `IEEEtran` journal master document (with expanded Section IV Multimodal Data Structures)
- [Overleaf/sections/02_literature_review.tex](Overleaf/sections/02_literature_review.tex) — Original literature review, Airbnb-to-Maize methodology translation, and gap matrix (kept unchanged)
- [Overleaf/references.bib](Overleaf/references.bib) — 22 verified peer-reviewed BibTeX citations
- [Overleaf/figures/fig_ssdr_architecture.png](Overleaf/figures/fig_ssdr_architecture.png) — Figure 1: Multimodal SSDR architecture diagram
- [Overleaf/figures/fig_perambalur_study_grid.png](Overleaf/figures/fig_perambalur_study_grid.png) — Figure 2: Perambalur district spatial study grid
- [Overleaf/figures/t4_ssdr_prototype_summary.png](Overleaf/figures/t4_ssdr_prototype_summary.png) — Figure 3: Executed Tesla T4 prototype 3-panel summary

### Standalone Literature Review PDFs (`Literature_Review_PDFs/`)
- [Literature_Review_PDFs/LR_01_Plant_Pathology_Vision_and_Maize_Benchmarks.pdf](Literature_Review_PDFs/LR_01_Plant_Pathology_Vision_and_Maize_Benchmarks.pdf) — Standalone Review 1: Plant pathology vision and maize field benchmarks (PlantVillage, PlantDoc, CD&S, Cornell NLB)
- [Literature_Review_PDFs/LR_02_Distributional_Regression_and_Penalized_Splines.pdf](Literature_Review_PDFs/LR_02_Distributional_Regression_and_Penalized_Splines.pdf) — Standalone Review 2: Distributional regression, GAMLSS, thin-plate splines, and ordinal/ZOIB heads
- [Literature_Review_PDFs/LR_03_Multimodal_SSDR_Airbnb_Replica_and_PHO.pdf](Literature_Review_PDFs/LR_03_Multimodal_SSDR_Airbnb_Replica_and_PHO.pdf) — Standalone Review 3: Multimodal SSDR, Airbnb-to-Maize translation, and exact Multi-Modality PHO
- [Literature_Review_PDFs/LR_04_Proper_Scoring_Calibration_Uncertainty_and_Perambalur.pdf](Literature_Review_PDFs/LR_04_Proper_Scoring_Calibration_Uncertainty_and_Perambalur.pdf) — Standalone Review 4: Proper scoring rules, post-hoc calibration, deep ensembles, and Perambalur grounding

### Reference Papers Library (`References_PDF/`)
- [References_PDF/README.md](References_PDF/README.md) — Verified 22-paper reference index (**11 downloaded & verified PDFs** including `rugamer2024ssdr`, `rugamer2023pho`, `ahmad2021cds`, and `wiesnerhanks2019aerial`)

### Presentation Deliverables (`Presentation/`)
- [Presentation/Maize_Multimodal_SSDR_Presentation.pptx](Presentation/Maize_Multimodal_SSDR_Presentation.pptx) — 25-slide editable 16:9 PowerPoint deck (Keynote-compatible `.pptx`)

### Research Reports & Audits (`Reports/`)
- [Reports/PROJECT_CHARTER.md](Reports/PROJECT_CHARTER.md) — Research scope, objectives, and Two-Track Protocol charter
- [Reports/PROJECT_STATUS.md](Reports/PROJECT_STATUS.md) — Current milestone tracking and verification status
- [Reports/TASK_LEDGER.csv](Reports/TASK_LEDGER.csv) — Granular task ledger across engineering and writing tracks
- [Reports/DECISIONS.md](Reports/DECISIONS.md) — Architecture and experimental integrity decision log
- [Reports/PROJECT_CHALLENGES_AND_SOLUTIONS.md](Reports/PROJECT_CHALLENGES_AND_SOLUTIONS.md) — Engineering and data obstacles with verified fixes
- [Reports/methodology.md](Reports/methodology.md) — Detailed statistical methodology notes
- [Reports/regional_study_profile.md](Reports/regional_study_profile.md) — Perambalur agro-climatic and cropping profile
- [Reports/T4_PROTOTYPE_ADVISOR_BRIEFING.md](Reports/T4_PROTOTYPE_ADVISOR_BRIEFING.md) — Cell-by-cell advisor briefing for Notebook 03
- [Reports/SENIOR_IEEE_REVIEWER_AUDIT.md](Reports/SENIOR_IEEE_REVIEWER_AUDIT.md) — Senior IEEE Transactions reviewer rejection-risk audit
- [Reports/PRESENTATION_QA_REPORT.md](Reports/PRESENTATION_QA_REPORT.md) — 25-slide storyboard, automated validation, and visual QA report
- [Reports/DEFENSE_AND_CONCEPT_PREP_NOTES.md](Reports/DEFENSE_AND_CONCEPT_PREP_NOTES.md) — Plain-language advisor defense notes, verified numbers cheat sheet, and IEEE reviewer Q&A scripts
- [Reports/literature_review.md](Reports/literature_review.md) — 5-category taxonomy, comparison matrix, and annotated bibliography summaries (Phases 1 & 3)
- [Reports/research_gap.md](Reports/research_gap.md) — 5 research gaps and 3 testable research questions (RQ1–RQ3)
- [Reports/perambalur_field_protocol.md](Reports/perambalur_field_protocol.md) — Standardized smartphone field-collection protocol (EXIF GPS, UTC, rubric, FAW flag)
- [Reports/experiment_results.md](Reports/experiment_results.md) — Complete Track 2 real-data & Track 1 3-modality benchmark and ablation report
- [Reports/limitations.md](Reports/limitations.md) — Explicit scientific, spatial-resolution, and data-alignment limitations
- [Reports/FINAL_HANDOVER.md](Reports/FINAL_HANDOVER.md) — Phase 1–8 deliverable mapping and Google Drive sync checklist

---

## Quick Local Verification

```bash
cd Code
PYTHONPATH=src pytest -v tests/test_ssdr.py
```
