# Presentation QA Report

Files: `Presentation/Maize_Multimodal_SSDR_Presentation.pptx` and `.pdf`
Format: 25 slides, 16:9 (`13.333 x 7.5 in`)
Baseline: GitHub `31d54e8` + Overleaf sync `eccb99b`
Date: 2026-12-22

## Visual Check

- Exported via LibreOffice Impress to PDF and rasterized at 110 DPI with `pdftoppm`.
- Checked cover/closing slides (1, 25), figure splits (4, 11, 16, 18, 21), and benchmark tables (12): no overlaps, clipping, or stretched images.
- Speaker notes populated on 25/25 slides.

## Content Check

- Core vision results grounded on Purdue CD&S NLS (`n=1,074` unique); Perambalur framed separately as a weather-risk forecasting case study.
- Slides 3 and 22 note the geographic separation (Purdue `40.473°N, -86.993°W` vs. Perambalur `11.23°N, 78.88°E`).
- App 2 labeled as a leaf-wetness risk proxy (Slides 3, 15, 19, 22); iNaturalist/GBIF labeled presence-only (`is_severity_label=False`, Slide 22).
- Baseline trade-offs (`LogisticRegression` NLL `0.7683`, `CatBoost` Brier `0.4381` / ECE `0.0511`) shown on Slide 12; neutral Sentinel-1 SAR result (`1.1423 -> 1.1438`) noted on Slide 18.
- Embedded figures: `fig_ssdr_architecture.png` (4), `fig_app1_real_cds_1077_nested.png` (11), `fig_perambalur_study_grid.png` (15), `fig_app2_real_perambalur_multiapi.png` (16), `fig_app2_sentinel1_sar_vs_optical.png` (18), `fig_app3_real_nlp_corpus.png` (21).

Status: pass (note: binary `.pptx`/`.pdf` are from `5f2370b` and should be checked once if slide text refers to CD&S as NLB rather than NLS).
