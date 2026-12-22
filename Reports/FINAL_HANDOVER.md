# Pre-Doctoral Project Handover Report (Phases 1–8)

Last updated: 2026-12-22
Repository: https://github.com/4119ni/maize-multimodal-ssdr

## 1. Deliverable Mapping Against Pre-Doctoral Instructions

| Phase / Deliverable | Status | Concrete Artifacts |
| --- | --- | --- |
| **Phase 1: Problem Understanding & Paper Archive** | Complete (11 open-access PDFs downloaded + 4 thematic review PDFs) | `References_PDF/` (`11` verified PDFs incl. `rugamer2024ssdr`, `rugamer2023pho`, `ahmad2021cds`, `wiesnerhanks2019aerial`), `Literature_Review_PDFs/` (4 standalone PDFs), `Reports/literature_review.md` |
| **Phase 2: Multimodal Dataset Collection** | Complete for Track 2 real env data + metadata registries; raw Track 1 images kept off-Git on Google Drive | `Data/Weather/` (`7,304` real NASA POWER rows 2021–2025, 0 missing), `Data/Soil/` (real ISRIC SoilGrids 250 m WCS `0–30 cm`, texture closure `99.93–100.05%`), `Data/text/` (live IMD GKMS Bulletin No. `75/2026` PDF/TXT + manifest + static KB separation), `Data/Metadata/*.csv`, `Data/README.md` |
| **Phase 3: Literature Review & Gap Matrix** | Complete | `Reports/literature_review.md` (5-category taxonomy + comparison matrix + deep summaries), `Reports/research_gap.md` (5 gaps + RQ1–RQ3), `Overleaf/sections/02_literature_review.tex` (preserved intact) |
| **Phase 4: Learn SSDR** | Complete | `Reports/methodology.md`, `Code/src/ssdr/SPEC.md`, `Reports/DEFENSE_AND_CONCEPT_PREP_NOTES.md`, `Code/src/ssdr/` (`15/15` pytest passing) |
| **Phase 5: Data Preparation & Synchronization** | Complete | `Code/scripts/download_perambalur_data.py`, `Code/src/ssdr/data_pipeline.py` (train-only scalers/splines, strict temporal split `2021–23/24/25`, causal `.shift(1)` lags, 3-modality synchronizer), `Reports/perambalur_field_protocol.md` |
| **Phase 6: Model Implementation** | Complete | `Code/baselines/_tree_worker.py`, `Code/baselines/models.py` (Logistic, Random Forest, XGBoost, LightGBM, CatBoost, Image-Only CNN, Text-Only NLP, Structured GAM, NoOZ, ONO-SVD, PHO, Hierarchical `MultiModalityPHO`, 5-seed `SSDRDeepEnsemble`, `TemperatureScaler`) |
| **Phase 7: Experiments, Ablations & Figures** | Complete | `Code/scripts/run_full_pipeline.py`, `Experiments/metrics/` (7 JSON/CSV logs), `Experiments/predictions/` (2 CSVs), `Experiments/figures/` (7 publication figures, 6 copied to `Overleaf/figures/`), `Reports/experiment_results.md`, `Reports/limitations.md` |
| **Phase 8: Manuscript & Presentation** | Complete (pending native Perambalur field photos for submission) | `Overleaf/main.tex` (updated with verified Track 2 & Track 1 tables/figures, keeping `02_literature_review.tex` intact), `Overleaf/references.bib` (22 verified entries), `Presentation/Maize_Multimodal_SSDR_Presentation.pptx` (25 slides) |

## 2. Google Drive Sync Checklist (Mirroring GitHub `Nishan/`)

Because Google Drive is not mounted inside this local macOS terminal, run a quick sync/copy into your shared Drive folder (`1KA4MoiLFD2czWhl--PVk0CweJRDn-uBR`):
- Upload `Data/Weather/`, `Data/Soil/`, `Data/text/`, `Data/Metadata/`, and `Data/README.md` → `Nishan/Data/`
- Upload `Code/` → `Nishan/Code/`
- Upload `Experiments/` → `Nishan/Experiments/`
- Upload `Reports/` → `Nishan/Reports/`
- Upload `References_PDF/` → `Nishan/Articles/` (or keep alongside `Article/papers/`)
- Sync `Overleaf/main.tex` and newly added `Overleaf/figures/*.png` to the shared Overleaf project (`1411376181fshkjytgcpjm`)

## 3. Recommended Next Scientific Milestone

1. Execute Notebook `04` on free Colab T4 against unpacked real **`CD&S` 515 NLS ordinal images** (and Cornell NLB lesion vectors) stored on Drive so Track 1 replaces synthetic lesion images with real handheld field imagery.
2. Initiate Track 2 smartphone data collection in Perambalur (Veppanthattai, Perambalur, Alathur blocks) following `Reports/perambalur_field_protocol.md` (EXIF GPS, UTC timestamp, `faw_damage_flag`).
3. Extend the verified dataset into the follow-on doctoral phase: **Bayesian SSDR** (`umlauf2018bayesian`).
