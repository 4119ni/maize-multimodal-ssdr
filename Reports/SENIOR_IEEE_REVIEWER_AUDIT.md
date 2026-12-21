# Senior IEEE / COMPAG Peer Reviewer Audit: Anti-Rejection Checklist

Target Venues: IEEE Transactions on AgriFood Electronics (TAFE), IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), Computers and Electronics in Agriculture (COMPAG), or IEEE Access (Special Section on Precision Agriculture).

Role: Strict Associate Editor and Senior Reviewer screening for desk-reject and major-revision triggers.

## 1. Fatal Desk-Reject Triggers (Preempted by Design)

1. Fabricated Multimodal Joins ("Frankenstein Datasets")
   - Reviewer red flag: Joining PlantVillage or CD&S leaf images (collected in the US) with Perambalur weather station rows as if they represent the same physical field observation.
   - How we preempt it: Explicit Two-Track Validation Protocol. Track 1 evaluates public field severity benchmarks (CD&S 515 NLS ordinal images and Cornell NLB 18,222 images / 105,705 lesion vectors) with explicitly labeled synthetic covariate stress tests. Track 2 anchors real Perambalur spatio-temporal environmental baselines (NASA POWER, ERA5, SoilGrids 250m, Sentinel-2, IMD GKMS bulletins) to `perambalur_grid.csv` alongside a standardized smartphone field-collection protocol.

2. Reporting Synthetic Prototype Results as Real-World Field Performance
   - Reviewer red flag: Claiming QWK = 0.7228 or NLL = 1.2866 on real maize fields when the T4 prototype ran on `n=160` synthetic stress-test data.
   - How we preempt it: Every table, caption, and abstract sentence explicitly labels the T4 prototype as a Track 1 architectural stress test verifying PHO identifiability (`5.68e-06`), batch-size invariance (`3.73e-08`), and GPU memory footprint (`340.77 MB`), separating it cleanly from upcoming Track 1 real-image (CD&S 515 NLS) and Track 2 field runs.

3. Plagiarism or Uncited Borrowing from Rügamer et al. (2024) / Airbnb Benchmark
   - Reviewer red flag: Copying phrasing from the `deepregression` JSS paper or the Munich Airbnb example without clearly distinguishing prior work from novel domain contributions.
   - How we preempt it: All prose is written from scratch in concise IEEE technical voice; the Munich Airbnb multimodal SSDR formulation is explicitly cited to Rügamer et al. (2024) and Rügamer et al. (2023), and our paper clearly enumerates the four agricultural extensions not present in the Airbnb continuous-price setup (bounded ordinal CLM / zero-inflated ZOIB likelihoods, exact Post-Hoc Orthogonalization for small-batch field stability, spatio-seasonal TPS + cyclic DOY splines for monsoon epidemiology, and deep-ensemble aleatoric/epistemic decomposition).

## 2. Major-Revision Triggers to Resolve Before Submission

4. Missing Ablation and Baseline Comparisons
   - Reviewer expectation: A multimodal SSDR paper must prove that (a) adding weather + text improves over image-only CNN/ViT, (b) distributional CLM/ZOIB improves calibration (NLL, RPS, Brier, ECE) over standard MSE or softmax cross-entropy, and (c) exact PHO matches or beats unorthogonalized late fusion while preserving interpretable partial weather curves.
   - Actionable plan: Run the 5-model ablation matrix (Tabular GAM/GAMLSS, Image-only ResNet/ViT, Unorthogonalized Multimodal Late Fusion, Multimodal SSDR with ONO, Multimodal SSDR with Exact PHO + 5-seed Deep Ensemble) across identical stratified folds.

5. Spatial and Temporal Data Leakage
   - Reviewer expectation: Random 80/20 splits across neighboring days or neighboring field plots inflate accuracy due to autocorrelation.
   - Actionable plan: Keep scalers, B-spline knots, and DRO smoothing penalties fit strictly inside the training fold (already verified in Notebook 03), and enforce group-aware / temporal block cross-validation for Track 2 Perambalur time series.

6. Calibration Under Small Sample Sizes
   - Reviewer observation from T4 prototype: ECE was 0.2964 on `n=160` with 6 epochs, which is expected for a tiny stress test but too high for publication.
   - Actionable plan: Train to convergence on full CD&S 515 NLS + Cornell NLB benchmarks, tune temperature/Dirichlet post-calibration if needed, and report reliability diagrams alongside NLL, RPS, Brier, and QWK.

7. Reproducibility and Code/Artifact Hygiene
   - Reviewer expectation: Fixed random seeds, exact package versions, deterministic test-time inference (`b=1` vs `b=16` invariance), and unit-tested statistical components.
   - Status: Already implemented (`12/12` pytest passing, `3.73e-08` batch invariance, full config YAML and metrics JSON logging).
