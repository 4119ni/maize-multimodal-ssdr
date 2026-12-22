# Project Status

Last updated: 2026-12-22
Latest pushed commit: `5f2370b` (`origin/main` on `https://github.com/4119ni/maize-multimodal-ssdr`)

## Completed

- Core PyTorch package (`Code/src/ssdr/`): B-spline, cyclic, TPS, and tensor-product bases with DRO; `OnlineOrthogonalizationCell`, `PostHocOrthogonalizer`, `MultiModalityPHO`, `TemperatureScaler`; `CumulativeLinkHead`, `ZOIBHead`, `BetaBinomialHead`; `SSDRDeepEnsemble`; `15/15` pytest checks passing.
- App 1 full OSF `CD&S` archive (`1,077` files downloaded, `1,074` unique SHA-256, `1,073` dHash64 groups; EXIF GPS verified Purdue ACRE on two dates `2020-07-15` and `2020-07-19`): nested 5-fold `StratifiedGroupKFold` complete (`SSDR_MM_LeafColor+Fused3_PHO_NestedTS` QWK `0.8692`, MAE `0.3296`; `LogisticRegression` NLL `0.7683`; `CatBoost` Brier `0.4381`, ECE `0.0511`).
- App 2 Perambalur 4-API dataset (`N=7,220`, `31` features, 0 missing; NASA POWER + Open-Meteo ERA5-Land + NASA POWER wetness/cloud/PAR + SoilGrids 250 m WCS): 2025 temporal test complete (`BetaBinomial` CRPS `1.1411`, `GAM_CLM_5Seed_TS` NLL `1.4273`, ECE `0.0603`).
- Satellite audit: 894 full-year Sentinel-2 L2A `44PKT` scenes (`58.5%` >40% cloud; Nov: 4 clear <20% cloud) vs. 229 Sentinel-1 RTC scenes (Nov: 18 scenes); causal Orbit-92 SAR ablation logged (`22` dates, `88` rows).
- App 3 NLP & API gap audit: 60 maize-disease Europe PMC abstracts + live IMD GKMS No. `75/2026` encoded with `all-MiniLM-L6-v2` (12/12 top-3 topic match); iNaturalist/GBIF audit (`206` records, `65` presence JPEGs; Perambalur = 0, India fungal = 0).
- Deliverables: executed Notebook 05 (`9/9` code cells, `6` inline figures), portable HTML dashboard (`4.74 MB`), Overleaf `main.tex` + `references.bib` + 14 figures (zero-error compile synced in `eccb99b`), refreshed 25-slide `.pptx`/`.pdf`, `Reports/BEGINNER_GUIDE_AND_VIVA_CHEATSHEET.{md,pdf}`, `Reports/SENIOR_IEEE_REVIEWER_AUDIT.md`, synced to Google Drive `Nishan/`.

## Open Items

- Paired bootstrap CIs / Diebold-Mariano p-values on saved App 1 and App 2 prediction CSVs.
- External US vision benchmark (`Cornell NLB`) for cross-site validation and `ZOIBHead` evaluation on real lesion proportions.
- Leave-one-date-out CD&S check (`2020-07-15` vs. `2020-07-19`) and optional end-to-end T4 fine-tuning (`ResNet-50`, `ViT-Small`).
- Multi-orbit Sentinel-1 SAR (ascending + descending) to fill sparse 2024–2025 Orbit-92 gaps.
- Manual download of 3 skipped open-access PDFs (`rugamer2023deepregression`, `kook2024deeptrafo`, `wiesnerhanks2018nlb`) if needed locally.
