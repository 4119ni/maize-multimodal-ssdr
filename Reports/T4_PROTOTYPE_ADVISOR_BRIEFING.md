# Tesla T4 Small-Batch Prototype Briefing: Multimodal SSDR for Maize Disease Severity

Project: Multimodal Semi-Structured Distributional Regression (SSDR) for Crop Disease Severity Prediction Using Weather, Leaf Images, and Agronomic Text
Crop and Study Region: Maize (Zea mays L.), Perambalur District, Tamil Nadu, India (Veppanthattai, Perambalur, and Alathur blocks)
Run Date: 2026-12-21
Drive Notebook: `Nishan/Colab/03_t4_smallbatch_ssdr_demo.ipynb`
Drive Summary Figure: `Nishan/Experiments/t4_ssdr_prototype_summary.png`
Drive Metrics Artifact: `Nishan/Experiments/metrics/t4_ssdr_prototype_metrics.json`

## 1. Objective and Scope

Before scaling to full multi-modal datasets and paid GPU runs, we validated the complete PyTorch 2.x Multimodal SSDR architecture end-to-end on a free Google Colab NVIDIA Tesla T4 (14.56 GB VRAM) using a small-batch prototype (`batch_size=16`, 3-seed deep ensemble).

Data transparency note: This prototype executed on the explicitly labeled Track 1 synthetic stress-test benchmark (`n=160` observations across 5 ordinal severity grades, paired with synthetic relative humidity, temperature, and leaf wetness duration covariates). The real `Data/Image/CD&S` folder in Drive does not yet contain unpacked ordinal `1..5` Northern Leaf Spot (NLS) subfolders; once unpacked via Notebook 01, the exact same notebook switches automatically to the 515 real field NLS images without code changes.

## 2. Architecture Validated on GPU

The prototype verifies five core methodological properties required for the manuscript:

1. Structured additive branch: Z-scored linear weather covariates plus a penalized cubic B-spline basis (`n_basis=8`, `degree=3`) orthogonalized against the linear space, with smoothing penalty calibrated to 3.5 effective degrees of freedom via Demmler-Reinsch orthogonalization (`solve_dro_lambda`). All scalers and splines are fit strictly on the training split to prevent data leakage.
2. Unstructured vision branch: Pretrained `resnet18` wrapped in `_FrozenBackbone` (locking BatchNorm layers in evaluation mode) projecting into a 64-dimensional latent representation.
3. Exact Post-Hoc Orthogonalization (PHO): Following Rugamer (2023), the unstructured predictor is projected onto the orthogonal complement of the augmented structured design matrix over the full training set after training, restoring identifiability of the structured weather partial effects.
4. Distributional ordinal head: Cumulative link (proportional odds) head over 5 ordinal severity classes with monotonically ordered cutpoints, trained via penalized negative log-likelihood.
5. Uncertainty decomposition: A 3-member deep ensemble (seeds 42, 101, 202) decomposes predictive uncertainty into aleatoric variance (inherent label/observation noise) and epistemic variance (model disagreement and mutual information).

## 3. Verified Tesla T4 Execution Metrics

| Metric | Verified Result | Verification Note |
|---|---|---|
| Hardware and Runtime | Tesla T4 (14.56 GB), PyTorch 2.14.1+cu130 | AMP `bfloat16`, `batch_size=16` |
| Unit Test Suite (`pytest`) | 12 / 12 passed (2.95 s) | Covers splines, PHO, distributions, ensemble |
| Peak GPU Memory | 340.77 MB | Leaves >14 GB headroom for larger backbones |
| Max PHO Residual | 5.68e-06 | Confirms exact structured/unstructured orthogonality |
| Batch-Size Invariance (`b=1` vs `b=16`) | 3.73e-08 | Confirms deterministic test-time inference |
| Validation NLL (Ordinal) | 1.2866 | Strictly proper scoring rule |
| Validation RPS | 0.3846 | Ranked Probability Score (ordinal calibration) |
| Validation Brier Score | 0.6405 | Multi-class probabilistic accuracy |
| Validation ECE | 0.2964 | Expected Calibration Error (6-epoch small batch) |
| Validation QWK | 0.7228 | Quadratic Weighted Kappa (ordinal agreement) |
| Mean Aleatoric / Epistemic Variance | 1.8570 / 0.0471 | Predictive entropy 1.3678; epistemic MI 0.0140 |

## 4. Immediate Next Milestones

1. Run Notebook 01 (`01_data_audit_track1_benchmarks.ipynb`) to verify and unpack the 515 real Northern Leaf Spot ordinal images in `Data/Image/CD&S` and re-run Notebook 03 on real field imagery.
2. Execute Notebook 02 (`02_perambalur_environmental_pipeline.ipynb`) to pull Perambalur NASA POWER, ERA5, SoilGrids 250m, and Sentinel-2 time series aligned to `Data/Metadata/perambalur_grid.csv`.
3. Finalize Section 2 (Literature Review) and `references.bib` in the shared Overleaf manuscript.
