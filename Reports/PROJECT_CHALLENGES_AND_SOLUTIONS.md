# Project Challenges and Mitigation Solutions

Last updated: 2026-12-21

## Challenge 1: Disease Classification vs. Disease Severity
- Issue: PlantVillage (3,852 maize images) and PlantDoc provide disease-class labels, not severity measurements. Even in Corn Disease & Severity (CD&S), ordinal severity grades (1 to 5) exist only for 515 Northern Leaf Spot (NLS) images, not for NLB or GLS.
- Mitigation: Maintain a strict label dictionary separating disease identity, disease presence, ordinal severity grade, continuous affected leaf area percentage, and bounding-box/lesion vectors. Use PlantVillage and PlantDoc only for pretraining, transfer learning, and domain-shift robustness checks. Never manufacture severity scores from class names.

## Challenge 2: Multimodal Data Alignment (Hard Feasibility Gap)
- Issue: Audit confirmed that zero publicly available datasets as of December 2026 link field maize leaf images, verified severity labels, exact GPS coordinates, capture timestamps, weather, soil, satellite, and pre-observation text at the observation level. Furthermore, the existing `locations.csv` in Drive covers West Godavari / Eluru, Andhra Pradesh (16.75-17.02 N, 81.25-81.61 E), not Perambalur, Tamil Nadu (10.90-11.50 N, 78.67-79.50 E).
- Mitigation: Classify every linkage in `geospatial_join_log.csv` into Exact, Spatial-Temporal, Regional Contextual, or Unlinked. Quarantine the Andhra Pradesh grid. Execute a Two-Track Strategy: Track 1 validates SSDR methodology on public severity benchmarks (CD&S NLS + Cornell NLB) with explicitly labeled benchmark/synthetic tabular stress tests; Track 2 builds Perambalur environmental baselines and a smartphone field-collection protocol with mandatory EXIF GPS, UTC timestamp, severity rubric, and FAW flag.

## Challenge 3: Geographic Domain Shift and Fall Armyworm Confounding
- Issue: PlantVillage uses detached leaves on lab backgrounds; CD&S and Cornell NLB are US temperate trials (Indiana and New York). In Perambalur, field images face harsh lighting, natural backgrounds, and widespread Fall Armyworm (Spodoptera frugiperda) chewing damage peaking in November, which visually confounds fungal leaf blight severity scoring.
- Mitigation: Use PlantDoc and Mendeley Ghana field datasets for domain-generalization testing, never claim Perambalur validation from US/lab datasets, and include an explicit Fall Armyworm confounder flag in the Perambalur field protocol.

## Challenge 4: SSDR Identifiability and Mini-Batch Orthogonalization Traps
- Issue: Without orthogonalization, a neural network absorbs linear and smooth effects meant for the structured predictor. In Online Orthogonalization (ONO), mini-batch QR breaks when batch size `b <= p` (total structured linear + spline basis columns), annihilating the DNN branch, and `torch.linalg.qr` throws NaN backward gradients on rank-deficient mini-batches. Leaving ONO active at test time also creates cross-sample test-batch leakage.
- Mitigation: Implement both (a) safe float32 ONO with `torch.no_grad()` truncated SVD / pivoted QR for Q (disabled at test time per Rugamer 2023) and (b) Post-Hoc Orthogonalization (PHO / PHOGAM, Rugamer 2023 ICML), which avoids `b <= p` collapse on small GPU batches and guarantees batch-independent out-of-sample decomposition. Verify identifiability with automated unit tests.

## Challenge 5: Distributional Output Selection and Numerical Stability
- Issue: Treating ordinal grades or bounded proportions in [0, 1] as Gaussian violates support constraints and produces invalid uncertainty intervals. Standard Beta likelihood crashes on exact 0.0 (healthy leaves) or 1.0 values.
- Mitigation: Match distribution to verified target type: Cumulative Link / Proportional Odds (monotonic softplus cutpoints) for CD&S 1-5 ordinal grades; Zero-One-Inflated Beta (ZOIB) for continuous proportions in [0, 1]; Beta-Binomial for overdispersed leaf/lesion counts. Force float32 precision inside the orthogonalization cell and `lgamma`/log-likelihood layers even under fp16/bf16 AMP.

## Challenge 6: Weather Time Dependence and API Traps
- Issue: Post-observation weather leaks future outcomes. Operational API traps include SoilGrids paused REST API, ICRISAT DLD folding Perambalur into 1966 Tiruchirappalli boundaries, sparse NOAA stations in rural Tamil Nadu, NE monsoon cloud cover on Sentinel-2 (Oct-Dec), and GEE noncommercial EECU quotas (1,000 EECU-hrs/mo active since April 2026).
- Mitigation: Compute strictly causal pre-observation weather windows (7d, 14d, 30d, growth-stage lags) from NASA POWER and ERA5. Extract SoilGrids 250m via WCS (`EPSG:152160`) or GEE Community Assets. Never use ICRISAT DLD as standalone Perambalur statistics.

## Challenge 7: Agricultural Text Leakage
- Issue: Static TNAU and CIMMYT disease descriptions directly name pathogens and curative treatments; attaching them by label leaks the target.
- Mitigation: Restrict predictive text features strictly to time-stamped pre-observation advisories (such as twice-weekly IMD GKMS Perambalur bulletins and monthly TNAU Pest Forecasts) or pre-diagnosis farmer notes. Keep static disease manuals strictly in the domain knowledge base.

## Challenge 8: Software Deprecation and Colab GPU Limits
- Issue: R `deepregression` and `deeptrafo` were archived from CRAN on 2026-02-02, and Python `PySDDR` targets Python 3.7/3.8 without text or ZOIB/ordinal support. Free Colab T4 (15 GB, no native bf16) constrains large ViT + BERT batch sizes.
- Mitigation: Build a native PyTorch 2.x SSDR module. Start with frozen pretrained backbones, apply fp16 AMP on T4 (bf16 on L4), set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, use gradient checkpointing and Drive checkpointing, and rely on PHO so small physical micro-batches never violate `b > p`.

## Challenge 9: Literature and Data Provenance Accuracy
- Issue: Fabricated DOIs, stale regional tables (e.g., Roever KVK's unit-error maize production row), or unverified metric claims undermine publication credibility.
- Mitigation: Verify every paper via Crossref/DOI/arXiv/official PDFs, cross-check regional figures across TNAU/district portals, and tie every reported experimental number directly to a saved Drive experiment log.
