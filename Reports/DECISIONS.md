# Project Architecture and Research Decisions Log

## D001: Single-Crop Scope and Perambalur Geography (2026-12-21)
- Decision: Fix primary crop to Maize (Zea mays L.) and primary regional study area to Perambalur district, Tamil Nadu (Veppanthattai, Perambalur, and Alathur blocks).
- Reason: Matches pre-doctoral instructions (`Nishan_Instructions_PreDoc_SSDR_Crop_Disease_Project.docx`) and Perambalur's standing as a leading Tamil Nadu maize district (maize and cotton ~80% of cultivated area).
- Alternatives Considered: Multi-crop pipeline (tomato, rice, potato) or West Godavari, Andhra Pradesh (found in legacy `locations.csv`).
- Impact: Existing `locations.csv` (16.75-17.02 N, 81.25-81.61 E) is quarantined and replaced with a verified Perambalur bounding box.

## D002: Two-Track Multimodal Feasibility Strategy (2026-12-21)
- Decision: Separate Track 1 (methodological validation on public severity benchmarks CD&S NLS 515 images and Cornell NLB 18,222 images, with explicitly labeled site-level/synthetic tabular stress tests) from Track 2 (Perambalur environmental baselines + standardized smartphone field-collection protocol).
- Reason: Phase 0 audit confirmed zero publicly available datasets simultaneously link field maize leaf images, verified severity labels, exact GPS, capture timestamps, weather, soil, satellite, and pre-observation text.
- Alternatives Considered: Artificially joining PlantVillage images with Perambalur weather/soil data (rejected as scientifically invalid).
- Impact: Preserves scientific integrity, prevents wasted GPU runs on invalid joins, and delivers a reusable regional protocol.

## D003: Custom PyTorch 2.x SSDR Implementation Over R deepregression and PySDDR (2026-12-21)
- Decision: Build a clean, modular PyTorch 2.x SSDR package supporting both Online Orthogonalization (ONO) and Post-Hoc Orthogonalization (PHO/PHOGAM), using `PySDDR` as a conceptual spline/DRO reference and validating structured smooths against `mgcv`/`gamlss`.
- Reason: R `deepregression` and `deeptrafo` were archived from CRAN on 2026-02-02; `PySDDR` targets Python 3.7/3.8, lacks text support, and omits Cumulative Link, ZOIB, and Beta-Binomial heads.
- Alternatives Considered: Running R `deepregression` via `reticulate` in Colab or patching legacy `PySDDR`.
- Impact: Enables native `timm`/`transformers` backbones, AMP GPU training, safe float32 SVD/QR orthogonalization, and custom severity distributions.

## D004: Support Both ONO and PHO/PHOGAM Orthogonalization (2026-12-21)
- Decision: Implement safe float32 ONO (with `torch.no_grad()` truncated SVD/QR and disabled at test time) for direct Rugamer et al. (2024) replication, alongside Post-Hoc Orthogonalization (PHO/PHOGAM, Rugamer 2023 ICML) for small-batch multimodal training.
- Reason: ONO fails when physical GPU batch size `b <= p` (structured basis columns) and throws NaN gradients on rank-deficient batches if backpropagated through `torch.linalg.qr`.
- Alternatives Considered: ONO only or dropping orthogonalization.
- Impact: Guarantees identifiability even under Colab T4 VRAM batch constraints and provides a strong ablation axis (No-OZ vs ONO vs PHO).
