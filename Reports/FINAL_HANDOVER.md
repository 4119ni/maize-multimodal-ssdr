# Handover Summary

Last updated: 2026-12-22
Repository: https://github.com/4119ni/maize-multimodal-ssdr (`main`)
Google Drive: `Nishan/` (`1KA4MoiLFD2czWhl--PVk0CweJRDn-uBR`)

## Deliverables

| Area | Location | Notes |
| --- | --- | --- |
| Core SSDR package & tests | `Code/src/ssdr/`, `Code/tests/test_ssdr.py` | 15/15 pytest passing |
| Tabular/tree baselines | `Code/baselines/` | Torch-free subprocess `_tree_worker.py` (`Logistic`, `RF`, `XGB`, `LGBM`, `CatBoost`) |
| App 1 (`CD&S` 1,074 unique) | `Code/scripts/download_all_cds_osf.py`, `run_real_cds_1077_nested.py` | QWK `0.8692`, MAE `0.3296`, 99.4% within 1 grade (nested 5-fold CV) |
| App 2 (Perambalur 4-API + SAR) | `Code/scripts/download_perambalur_data.py`, `download_multimodal_real_apis.py`, `download_sar_and_india_geo_apis.py`, `run_real_india_perambalur_app.py`, `run_real_perambalur_sar_fusion.py` | `BetaBinomial` CRPS `1.1411`, `CLM` ECE `0.0603`; S2 `894` scenes vs. S1 `229` scenes |
| App 3 (Europe PMC + IMD + iNat/GBIF) | `Code/scripts/run_real_nlp_literature_app.py`, `Data/Metadata/public_gps_photo_api_audit.csv` | 60 abstracts + live bulletin; `all-MiniLM-L6-v2` 12/12 top-3; Perambalur=0, India fungal=0 |
| Executed notebook | `Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb` | 9/9 code cells executed, 6 inline PNG outputs |
| Dashboard | `Experiments/perambalur_maize_decision_dashboard.html` | Self-contained 4.74 MB HTML |
| Manuscript | `Overleaf/main.tex`, `sections/02_literature_review.tex`, `references.bib`, `figures/` | `IEEEtran`, 14 figures |
| Deck & guides | `Presentation/Maize_Multimodal_SSDR_Presentation.{pptx,pdf}`, `Reports/BEGINNER_GUIDE_AND_VIVA_CHEATSHEET.{md,pdf}`, `Reports/SENIOR_IEEE_REVIEWER_AUDIT.md` | 25 slides with speaker notes |
| References | `References_PDF/` (11 PDFs, 28.19 MB), `Literature_Review_PDFs/` (4 PDFs) | Verified headers and titles |

## Suggested Next Work

1. Add paired bootstrap CIs / Diebold-Mariano tests on saved CSV predictions (`Experiments/predictions/`).
2. Add `Cornell NLB` (US) to evaluate cross-site generalization and `ZOIBHead` on real lesion proportions.
3. Run leave-one-date-out sensitivity on CD&S (`2020-07-15` vs. `2020-07-19`) and optional T4 fine-tuning (`ResNet-50` / `ViT-Small`).
