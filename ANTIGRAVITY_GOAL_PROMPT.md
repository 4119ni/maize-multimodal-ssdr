# Antigravity IDE /goal Handoff Prompt — MAIZE_SSDR_PROJECT

## Mission
Build and validate the code, data-audit notebooks, and PyTorch Semi-Structured Distributional Regression (SSDR) pipeline for:
"Multimodal Semi-Structured Distributional Regression for Crop Disease Severity Prediction Using Weather, Leaf Images and Agronomic Text"
Primary crop: Maize (Zea mays L.)
Study region: Perambalur district, Tamil Nadu, India (Veppanthattai, Perambalur, Alathur blocks).

## Hard Scientific & Engineering Rules (Non-Negotiable)
1. Never confuse disease classification (PlantVillage, PlantDoc) with disease severity. Only verified severity labels (CD&S 515 Northern Leaf Spot ordinal grades 1-5; Cornell NLB lesion vectors as documented proxy) may be used as severity targets.
2. Never join unrelated datasets as if they were the same observation. Follow the Two-Track Strategy in `Reports/PROJECT_CHARTER.md`:
   - Track 1: Methodological validation on CD&S NLS (ordinal 1-5) and Cornell NLB (proxy continuous) with explicitly labeled site-level/synthetic tabular stress tests.
   - Track 2: Perambalur environmental baseline (`10.90-11.50 N, 78.67-79.50 E` from `Data/Metadata/perambalur_grid.csv`) using NASA POWER, ERA5, SoilGrids 250m WCS/GEE (NOT paused REST API), Sentinel-2, and time-stamped IMD GKMS agromet advisories.
3. Quarantine legacy `locations.csv` on Drive (it contains West Godavari, Andhra Pradesh `16.75-17.02 N, 81.25-81.61 E`, not Perambalur).
4. Build a native PyTorch 2.x SSDR package in `Code/src/ssdr/` (do NOT use archived R `deepregression` or legacy Python 3.7 `PySDDR`).
5. Implement BOTH safe float32 Online Orthogonalization (ONO: `torch.no_grad()` truncated SVD/QR for `Q`, disabled at test time) AND Post-Hoc Orthogonalization (PHO / PHOGAM, Rugamer 2023 ICML) to avoid `b <= p` batch collapse and rank-deficient QR NaN gradients.
6. Implement three distributional heads in float32 (even under fp16/bf16 AMP):
   - `CumulativeLinkHead` (monotonic cutpoints via softplus) for ordinal severity grades
   - `ZOIBHead` (Zero-One-Inflated Beta) for continuous leaf-area proportions in `[0, 1]`
   - `BetaBinomialHead` (via `torch.lgamma`) for overdispersed leaf/lesion counts
7. Keep all heavy raw datasets on Google Drive (`/content/drive/MyDrive/Nishan/Data/`), staging active images to `/content/data/` during Colab GPU runs.

## Ordered Execution Tasks for Antigravity
1. Inspect `configs/project_config.yaml`, `Reports/methodology.md`, `Reports/regional_study_profile.md`, and `Reports/TASK_LEDGER.csv`.
2. Build `Code/src/ssdr/`:
   - `splines.py`: B-spline / thin-plate spline basis builder + Demmler-Reinsch Orthogonalization (DRO) lambda solver for effective degrees of freedom (`df`).
   - `orthogonalization.py`: `OnlineOrthogonalizationCell` (float32 SVD/QR, `no_grad` on `Q`, off at eval) and `PostHocOrthogonalizer` (exact mini-batch PHO/PHOGAM accumulator).
   - `distributions.py`: `CumulativeLinkHead`, `ZOIBHead`, `BetaBinomialHead` with penalized NLL and proper scoring rules (NLL, CRPS/RPS, Brier, QWK).
   - `model.py`: Multimodal SSDR architecture combining structured linear + smooth predictors, image encoder (`timm` ResNet/EfficientNet/ViT), optional pre-observation text encoder (`transformers`), orthogonalization, and distributional head.
   - `ensemble.py`: 5-seed Deep Ensemble wrapper decomposing aleatoric vs epistemic uncertainty via law of total variance.
3. Build `Code/tests/test_ssdr.py` and run `pytest` locally on CPU to prove:
   - Orthogonality (`||X^T U_tilde|| < 1e-5`)
   - Rank-deficient mini-batch stability (zero NaNs in forward and backward)
   - Out-of-sample test-batch invariance (identical predictions for `b=1` vs `b=32`)
   - ZOIB exact `0.0` and `1.0` boundary stability without NaNs
   - Monotonic cumulative probabilities in `CumulativeLinkHead`
4. Once Colab GPU CLI is connected, execute `Colab/00_Environment_Setup/00_environment_setup.ipynb` to verify GPU VRAM, Drive shortcut `/content/drive/MyDrive/Nishan`, and exact file counts inside `Nishan/Data/`.
5. Proceed to Notebooks `01` through `11` sequentially, logging every run to `Experiments/metrics/` and updating `Reports/TASK_LEDGER.csv`.
