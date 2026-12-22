# IEEE Reviewer Audit

Baseline: GitHub `31d54e8` + Overleaf sync `eccb99b` (12 pages, 0 LaTeX errors).
Date: 2026-12-22.

## Venue Readiness

| Venue | Score | Likely Outcome | Gap to Close |
| --- | :---: | --- | --- |
| IEEE Access | 8.2 / 10 | Minor revision | Tighter claim scope in abstract; paired bootstrap CIs / DM tests |
| Conference / Workshop (IGARSS, CVPR-Ag, etc.) | 8.5 / 10 | Accept | Condense to 6–8 pages focusing on PHO collapse fix, CD&S NLS, and SAR/cloud audit |
| *Computers and Electronics in Agriculture* | 7.1 / 10 | Major revision | Add second US vision benchmark (`Cornell NLB`) and leave-one-date-out CD&S check |
| *IEEE Trans. AgriFood Electronics* | 6.8 / 10 | Major revision | Add `Cornell NLB` cross-site evaluation or edge-deployment latency/energy numbers |

## Rejection Risks (Ranked)

1. **[Mitigated / Explicit] Single plot, two dates in App 1 (`CD&S` NLS):** All 1,077 files (`1,074` unique) come from one Purdue ACRE plot on `2020-07-15` (`n=170` unique; G1–G5 `33/90/21/21/5`) and `2020-07-19` (`n=904` unique; `75/239/274/210/106`). LODO shift testing is now complete: SSDR holds QWK `0.7117` under `07-15 -> 07-19` shift while all nominal classifiers collapse (`0.25–0.42`). A 50-frame Cornell NLB handheld sample was streamed from `osf.io/p67rz/` (`arwmy`), pending OSF Google Drive annotations (`7ue84`/`u6mfb`, HTTP `404`).
2. **[Critical] No single co-located 3-modality field cohort:** App 1 pairs color traits + vision, App 2 pairs weather + soil + SAR, and App 3 evaluates NLP retrieval separately; only the synthetic benchmark fuses tabular + image + text simultaneously. Never imply all 3 real modalities share the same plots.
3. **[Fixed / Transparent] App 1 fairness and NLL/RPS trade-off:** Matched `Fused3+Color` baselines (`tr` split) show `XGBoost` (`NLL=0.7211, RPS=0.2251`) and `CatBoost` (`NLL=0.7267, RPS=0.2302`) beat CLM (`NLL=0.8135, RPS=0.2497`) within distribution and tie it on QWK (`p>0.05` via cluster bootstrap), while CLM clearly wins under epidemic-stage date shift (`LODO`).
4. **[Major] App 2 predicts an atmospheric proxy:** Label App 2 consistently as a leaf-wetness risk proxy (`T - Tdew <= 4 C`, `RH >= 80%`, or `rain >= 3 h`), not observed field severity.
5. **[Closed] Significance tests and fair tree dispersion:** Fixed `_tree_worker.py` in-sample residual bias with held-out 2024 Beta-Binomial MLE `phi*`; ran `B=5,000` cluster bootstrap CIs (App 1) and Newey–West HAC (`lag=6`) Diebold–Mariano tests + 7-day block bootstrap (App 2, `T=359` dates).
6. **[Minor] Frozen vision trunks:** Justify via small training fold size (`~859` images/fold) and edge footprint (`340.77 MB` T4 smoke VRAM); note fine-tuning (`ResNet-50`/`ViT-Small`) as future work.
7. **[Minor] Neutral SAR ablation:** Orbit-92 SAR left SSDR CRPS unchanged (`1.1423 -> 1.1438`) while improving `RandomForest` (`1.3337 -> 1.3169`); cite the atmospheric target and sparse 2024–2025 Orbit-92 coverage (`8`/`4` rows), plus the operational 18 vs. 4 clear November scene advantage.
8. **[Minor] App 3 retrieval only:** Keep App 3 framed as corpus indexing, leakage filtering (`44` context / `16` KB-only), and crop-entity gating (Bulletin `75/2026` covers Rice and Cattle).

## Checklist

- Ready now: `MultiModalityPHO` vs. ONO-SVD collapse fix, full `1,074`-photo CD&S NLS nested CV, Perambalur 4-API 2025 forecast, full-year Sentinel-2 vs. Sentinel-1 cloud audit, Europe PMC/IMD/iNat/GBIF audits, 15/15 unit tests, dashboard, 12-page LaTeX draft.
- Before tier-1 journal submission: bootstrap CIs / DM tests, `Cornell NLB` (`ZOIBHead`) cross-site check, leave-one-date-out CD&S test.
- Deferred to future field study: co-located Tamil Nadu multi-date severity photography.

## Draft Cover Letter

> Dear Editor,
>
> We submit *"Multimodal Semi-Structured Distributional Regression for Probabilistic Maize Disease Severity Prediction"* for review in *[Venue]*.
>
> We port Semi-Structured Distributional Regression (SSDR) to PyTorch 2.x with ordinal Cumulative Link, Beta-Binomial, and Zero-One-Inflated Beta heads, frozen-BatchNorm vision adapters, and a parallel/hierarchical Post-Hoc Orthogonalization extension (`MultiModalityPHO`) that prevents online SVD rank collapse on small mini-batches and preserves batch-size invariance.
>
> To avoid cross-region data joins, we evaluate Track 1 and Track 2 separately: (1) on all 1,074 unique EXIF-verified Purdue CD&S Northern Leaf Spot images (nested 5-fold grouped CV), leaf-color B-splines fused with `ResNet-18`, `EfficientNet-B0`, and `ViT-Tiny` achieve QWK 0.8692 and MAE 0.3296 (99.4% within 1 grade), while we report lower NLL/ECE from unconstrained `LogisticRegression` and `CatBoost`; (2) on a 2025 temporal test of 4-API Perambalur weather, soil, and satellite wetness data (`n=1,436`, leaf-wetness proxy), Beta-Binomial SSDR attains CRPS 1.1411 (12.5–18.0% below GBDTs) and GAM-CLM reaches ECE 0.0603. We also document a 5-year Sentinel-2 vs. Sentinel-1 cloud audit and a Europe PMC / IMD GKMS / iNaturalist-GBIF data-gap audit.
>
> Code, tests (15/15 passing), and saved logs are at `https://github.com/4119ni/maize-multimodal-ssdr`.
>
> Sincerely,
> Nishan Das

## Contribution Bullets

- **Multi-Modality PHO:** Resolves small-batch ONO-SVD collapse (`b=32 <= p+1=41`: `QWK 0.5490 -> 0.7146`) with full-training projection (`max_pho_residual = 1.34e-04`, `inv_err = 1.48e-05`, T4 smoke batch invariance `3.73e-08`).
- **Support-matched distributional heads:** Cumulative Link, Beta-Binomial, and ZOIB heads in `float32` with nested temperature scaling.
- **Audited two-track real data:** EXIF/hash verification of 1,077 CD&S NLS files (3 byte duplicates, 1 near-duplicate caught), SoilGrids urban-zero `bbox_mean` fallback, Sentinel-2 (`58.5%` >40% cloud; Nov `77.9%`) vs. Sentinel-1 RTC audit, and iNat/GBIF gap counts (`Perambalur=0`, `India fungal=0`).
