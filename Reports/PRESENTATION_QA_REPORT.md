# Presentation Quality Assurance Report (Dec 22 Real-Data Refresh)
**Deck:** `Presentation/Maize_Multimodal_SSDR_Presentation.pptx` & `Presentation/Maize_Multimodal_SSDR_Presentation.pdf`  
**Slide Count:** 25 slides (16:9 widescreen, `13.333 in x 7.5 in`)  
**Verified Grounding Baseline:** GitHub commit `31d54e8` + Overleaf IEEE sync `eccb99b`  
**QA Date:** December 22, 2026

---

## 1. Visual & Layout Audit
- **Rendered Inspection:** Exported all 25 slides to PDF via LibreOffice Impress and rasterized to PNG via `pdftoppm` (`110 DPI`). Inspected dark cover/closing bookends (`Slides 1, 25`), architecture and embedded figure splits (`Slides 4, 11, 16, 18, 21`), and multi-column benchmark tables (`Slide 12`).
- **Typography & Spacing:** Zero text overlaps, zero clipping, zero stretched images (aspect-ratio-preserving bounding boxes used on all 6 real figures), clean margins, high-contrast dark navy/teal/ochre editorial palette.
- **Speaker Notes:** Beginner-friendly, plain-English speaker notes populated under **25/25 slides**.

## 2. Factual & Safety Compliance Checklist
- [x] **US-Anchored Core Framing:** Core vision benchmark anchored on real US Purdue CD&S (`n=1,074` unique photos, extensible to Cornell NLB); Perambalur framed explicitly as an independent completed regional weather-risk forecasting case study.
- [x] **Zero Invalid Cross-Continent Joins:** Explicit guardrail banner on Slide 3 and Slide 22 confirming US Purdue EXIF photos (`40.473 N, -86.993 W`) are never joined to Perambalur weather/soil (`11.23 N, 78.88 E`).
- [x] **Explicit Proxy & Presence-Only Labels:** App 2 target explicitly labeled *environmental leaf-wetness risk proxy* (Slides 3, 15, 19, 22); iNaturalist/GBIF audit explicitly labeled *presence-only (`is_severity_label=False`)* (Slide 22).
- [x] **Honest Trade-Off Reporting:** App 1 Logistic Regression NLL (`0.7683`) and CatBoost Brier (`0.4381`) / ECE (`0.0511`) trade-offs reported directly on Slide 12; neutral Sentinel-1 SAR effect on App 2 SSDR (`CRPS 1.1423 -> 1.1438`) explained physically on Slide 18.
- [x] **All 6 Verified Real Figures Embedded:**
  1. `fig_ssdr_architecture.png` (Slide 4)
  2. `fig_app1_real_cds_1077_nested.png` (Slide 11)
  3. `fig_perambalur_study_grid.png` (Slide 15)
  4. `fig_app2_real_perambalur_multiapi.png` (Slide 16)
  5. `fig_app2_sentinel1_sar_vs_optical.png` (Slide 18)
  6. `fig_app3_real_nlp_corpus.png` (Slide 21)
- [x] **Protected Files Untouched:** `Overleaf/sections/02_literature_review.tex` and `Literature_Review_PDFs/` were not modified.

## 3. Verdict
**PASS (Publication & Viva Ready).** Both the editable `.pptx` and print-ready `.pdf` are synchronized locally in `Presentation/` and backed up to Google Drive `Nishan/Presentation/`.
