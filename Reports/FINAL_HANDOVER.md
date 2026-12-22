# Pre-Doctoral Project Handover Report (Real-Data India Applications + Phases 1–8)

Last updated: 2026-12-22
Repository: https://github.com/4119ni/maize-multimodal-ssdr

## 1. Real-Data Application Deliverables (Zero Synthetic Data)

| Deliverable | Path | Verified Highlight |
| --- | --- | --- |
| **App 1 · Real `CD&S` Leaf Severity (5-Fold Group CV)** | `Code/scripts/run_real_cds_experiment.py` · `Experiments/metrics/app1_real_cds_summary.json` | 100 unique real DSLR photos (EXIF GPS verified: Purdue ACRE, USA, `40.472958°N, -86.993119°W`); `SSDR_MM_LeafColor+ViT_PHO_TS`: **`NLL=0.8964, RPS=0.3074, Brier=0.5370, ECE=0.0497, QWK=0.8772`** (`PHO res = 1.61e-05`, all 5 grades recovered) |
| **App 2 · Real 4-API Perambalur Risk Forecast** | `Code/scripts/run_real_india_perambalur_app.py` · `Experiments/metrics/app2_real_perambalur_summary.json` | NASA POWER + Open-Meteo ERA5-Land + SoilGrids 250 m WCS + NASA SoilWet/Cloud/PAR (`N=7,220`, 2025 test `n=1,436`); `BetaBinomial` CRPS **`1.1411`** (`12.5–18.0%` better than trees); `CLM` ECE **`0.0603`** (`57–85%` lower); Sentinel-2 L2A `1,000` scenes (`70.6%` >40% cloud) + `64` `44PKT` NDVI patches |
| **App 3 · Published Literature & Live IMD NLP** | `Code/scripts/run_real_nlp_literature_app.py` · `Experiments/metrics/app3_real_nlp_summary.json` | `60` maize-disease-specific Europe PMC articles + live IMD GKMS No. `75/2026` encoded with `sentence-transformers/all-MiniLM-L6-v2` (`12/12` top-3 semantic retrieval precision, Fall Armyworm isolated on PCA) |
| **Executed Notebook 05** | `Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb` | Richly commented, India-framed, executed end-to-end (`8/8` code cells, `4` inline PNG figures, `nbformat.validate` PASSED) |
| **Interactive Decision Dashboard** | `Experiments/perambalur_maize_decision_dashboard.html` | Self-contained portable HTML (`2.93 MB`): interactive 2025 block/season SVG forecast chart, searchable 60-article literature hub, live IMD bulletin, App 1 uncertainty triage, and embedded figures |

## 2. Phase 1–8 Deliverable Status

| Phase | Status | Concrete Artifacts |
| --- | --- | --- |
| **Phase 1–3: Papers & Literature Review** | Complete | `References_PDF/` (`11` title-verified PDFs, `28.19 MB`), `Literature_Review_PDFs/` (`4` standalone PDFs, untouched), `Reports/literature_review.md`, `Reports/research_gap.md`, `Overleaf/sections/02_literature_review.tex` (untouched) |
| **Phase 2 & 5: Real Data & Two-Track Guard** | Complete | `Data/Weather/`, `Data/Soil/`, `Data/satellite/`, `Data/text/` (`60` real `.txt` articles + CSV + live IMD PDF), `Data/Metadata/*.csv` (incl. `cds_real_sample_manifest.csv`, forensic EXIF GPS proof, AP quarantine), `Data/README.md` |
| **Phase 4 & 6: SSDR Core & Baselines** | Complete | `Code/src/ssdr/` (**`15/15` pytest passing in `2.32s`**), `Code/baselines/` (`Logistic`, `RF`, `XGBoost`, `LightGBM`, `CatBoost`, `ResNet-18`, `EfficientNet-B0`, `ViT-Tiny`, `all-MiniLM-L6-v2`, `PHO`, `MultiModalityPHO`, `TemperatureScaler`) |
| **Phase 7: Experiments, Figures & Dashboard** | Complete | `Experiments/metrics/app1..3_*`, `Experiments/predictions/app1..2_*`, `Experiments/figures/fig_app1..3_*.png` (+ earlier Phase 7 figures), `Experiments/perambalur_maize_decision_dashboard.html`, `Reports/experiment_results.md`, `Reports/limitations.md` |
| **Phase 8: Manuscript & Presentation** | Complete | `Overleaf/main.tex` (updated with real Apps 1–3 + 3 new figures in `Overleaf/figures/`; `02_literature_review.tex` untouched), `Presentation/Maize_Multimodal_SSDR_Presentation.pptx` |

## 3. Recommended Next Scientific Milestone
1. Collect **300–500 native GPS+UTC-tagged Perambalur maize leaf photos** across `Veppanthattai`, `Perambalur`, and `Alathur` blocks (`Reports/perambalur_field_protocol.md`, mandatory `faw_present` flag) for true paired Track 2 multimodal SSDR.
2. Fine-tune `ResNet-50` + `ViT-Small` on **all `1,077` real Drive `CD&S` photos** on Colab T4 GPU with nested temperature calibration, and add **Cornell NLB** lesion coverage (`ZOIBHead`).
3. Add **Sentinel-1 SAR (VV/VH backscatter)** to fill Perambalur's cloudy NE monsoon optical gaps (`70.6%` scenes >40% cloud).
