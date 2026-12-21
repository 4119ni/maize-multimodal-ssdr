# Project Charter: Multimodal Semi-Structured Distributional Regression for Maize Disease Severity Prediction

- Project Title: Multimodal Semi-Structured Distributional Regression for Crop Disease Severity Prediction Using Weather, Leaf Images and Agronomic Text
- Primary Crop: Maize (Zea mays L.)
- Primary Geographic Study Area: Perambalur District, Tamil Nadu, Southern India (focus blocks: Veppanthattai, Perambalur, and Alathur)
- Date Initiated: 2026-12-21
- Shared Drive Root: https://drive.google.com/drive/folders/1KA4MoiLFD2czWhl--PVk0CweJRDn-uBR
- Overleaf Manuscript: https://www.overleaf.com/1411376181fshkjytgcpjm#25c050

## 1. Research Objective

Build a reproducible, application-oriented research pipeline and publishable journal manuscript that predicts the full conditional probability distribution of maize disease severity rather than a point-estimate disease class. The model combines interpretable structured additive predictors (weather, soil, agronomic covariates) with deep neural representations (leaf images and valid pre-observation agricultural text) inside a Semi-Structured Distributional Regression (SSDR) framework with identifiability-preserving orthogonalization and explicit aleatoric and epistemic uncertainty quantification.

## 2. Primary Reference Documents

1. `Nishan_Instructions_PreDoc_SSDR_Crop_Disease_Project.docx` (pre-doctoral project roadmap and deliverables)
2. `2024_David_Nadja_Semi-Structured Distributional Regression.pdf` (Rugamer, Kolb, & Klein, 2024, The American Statistician, 78(1), 88-99, DOI: 10.1080/00031305.2022.2164054)
3. `slides_IMSWC_Aug24_Ruegamer.pdf` (David Rugamer, Bernoulli-IMS Aug 2024 presentation)
4. `Data Avaiability Sources.docx` (initial data source recommendations across image, weather, tabular, soil, satellite, and text modalities)

## 3. Core Scope Boundaries and Two-Track Feasibility Strategy

- Crop boundary: Maize (Zea mays L.) only in the main pipeline. Other crops (tomato, rice, potato) appear only in related literature.
- Two-Track Data Strategy (driven by Phase 0 multimodal alignment audit):
  - Track 1 (Methodological and Benchmark Validation): Use Corn Disease & Severity (CD&S, 515 Northern Leaf Spot ordinal 1-5 images) and Cornell NLB (18,222 images, 105,705 lesion vectors) as verified severity/proxy-severity benchmarks, with PlantVillage (3,852 maize images) and PlantDoc for classification pretraining and field robustness tests. Clearly label any site-level or synthetic tabular stress tests as methodological benchmarks, never as Perambalur field data.
  - Track 2 (Perambalur Regional Grounding and Field Protocol): Build verified Perambalur environmental baselines (11.23 N, 78.88 E) from NASA POWER, ERA5, SoilGrids 250m (WCS/GEE), Sentinel-2 L2A, and time-stamped IMD GKMS agromet advisories, paired with a standardized field-collection protocol (EXIF GPS, UTC timestamp, severity rubric, Fall Armyworm confounder flag) for genuine observation-level validation.
- Software Architecture: Custom PyTorch 2.x SSDR package (referencing PySDDR concepts and verified against mgcv/gamlss on tabular subsets), supporting both Online Orthogonalization (ONO) and Post-Hoc Orthogonalization (PHO/PHOGAM) in float32, with Cumulative Link (ordinal), Zero-One-Inflated Beta (ZOIB), and Beta-Binomial distributional heads.

## 4. Phase Gate Acceptance Criteria

- Phase 0: Drive folder tree extended without modifying existing files; all four reference docs archived; governance reports (Charter, Challenges, Task Ledger, Decisions, Status, README) live; Andhra Pradesh coordinate mismatch in existing `locations.csv` quarantined.
- Phase 1: Complete SSDR mathematical and implementation spec verified directly against Rugamer et al. (2024) and Rugamer (2023 ICML).
- Phase 2: Perambalur regional study profile grounded in TNAU, Roever KVK, ICAR-IIMR, and IMD sources.
- Phase 3: Verified literature summaries (1-2 pages each), comparison matrix, BibTeX database, and three evidence-backed research questions.
- Phase 4-5: Complete audit of raw datasets in Drive, deduplicated manifests, grouped leakage-free splits, and geospatial join logs.
- Phase 6-7: Reproducible Colab baseline notebooks and unit-tested PyTorch SSDR module passing orthogonality, rank-deficiency, and test-time batch invariance checks.
- Phase 8-9: Multi-seed Colab GPU training (E01-E10), 5-seed Deep Ensemble uncertainty decomposition, 12 ablation studies, and 15 data-backed publication figures.
- Phase 10-11: Updated Overleaf manuscript with log-verified numbers and complete reproducibility handover.
