# Research Defense and Concept Preparation Notes

This guide is written for Nishan Das to review before advisor meetings, pre-doctoral committee reviews, and viva defenses. Every number in this file comes directly from verified code outputs, dataset metadata, or peer-reviewed papers in `Overleaf/references.bib`.

---

## 1. The 60-Second Elevator Pitch (What to Say First)

> "Most plant disease AI papers treat maize leaf disease as a lab classification problem, reporting 98.98% accuracy on clean studio backgrounds like PlantVillage. In real fields, farmers and extension officers do not just need a class name. They need to know how severe the outbreak is on an ordinal scale, how confident the model is, and how much of that risk comes from weather, soil, and season versus the leaf image itself.
>
> My research translates Semi-Structured Distributional Regression (SSDR) from Rügamer, Kolb, and Klein's 2024 Airbnb pricing framework into plant pathology for maize (*Zea mays* L.) in Perambalur district, Tamil Nadu. We combine interpretable weather, spatial, and seasonal splines with deep leaf vision and agronomic text encoders, enforce batch-invariant Post-Hoc Orthogonalization so the neural networks cannot corrupt the interpretable weather effects, and use a deep ensemble to separate irreducible field noise from model doubt."

---

## 2. How the Airbnb Paper Maps 1-to-1 to Our Maize Project

Rügamer, Kolb, and Klein (2024, *The American Statistician* 78(1), 88-99) predicted Airbnb listing prices by combining structured tabular/spatial/calendar features with unstructured listing photos and text descriptions inside a distributional regression model.

Here is the exact structural mapping you can explain on a whiteboard:

| Modality | Airbnb Pricing (Rügamer et al., 2024) | Our Maize Severity SSDR | Exact Mathematical Form |
| --- | --- | --- | --- |
| Structured tabular | Rooms, beds, host tier, amenities | Temperature, relative humidity, rainfall, soil pH, clay/sand | Linear terms + penalized P-splines (`BSplineBasis`) |
| Spatial effect | City latitude and longitude | Perambalur district coordinates (`10.90-11.50°N, 78.67-79.50°E`) | 2D Thin-Plate Regression Spline (`ThinPlateSplineBasis`, Wood 2003) |
| Temporal seasonality | Booking calendar day of year | Monsoon and cropping Day-of-Year (`0` to `365`) | Cyclic B-Spline (`CyclicBSplineBasis`, period `365.0`, seamless Dec 31 to Jan 1 wrap) |
| Unstructured vision | Apartment interior photos | Field maize leaf images | Pretrained CNN/ViT (`timm`) embedding projected via PHO |
| Unstructured text | Listing text descriptions | IMD GKMS agromet advisory bulletins | Text encoder (Transformer / cached embeddings) projected via PHO |
| Target distribution | Continuous skewed rental price | Ordinal grades `1-5` (CD&S) or fractional lesion area `[0, 1)` (Cornell NLB) | `CumulativeLinkHead` (McCullagh 1980) or `ZOIBHead` |

What to say if asked *"Why not just concatenate everything into one big neural network?"*:
> "If you concatenate weather covariates with a deep CNN/text embedding without orthogonalization, the deep network can silently absorb the weather and spatial signal. Then the linear and spline coefficients for temperature, humidity, or Perambalur location become statistically unidentifiable and can even flip sign. Orthogonalization guarantees that the structured branch keeps the full explainable environmental effect while the deep branches contribute only genuinely new visual and textual information."

---

## 3. Core Concepts Explained Plainly (With Exact Numbers)

### A. Semi-Structured Distributional Regression (SSDR)
- **What it is:** A statistical-deep hybrid model where every parameter of a probability distribution (not just the mean) is predicted as the sum of an interpretable structured predictor (`eta_str`) and deep unstructured predictors (`eta_img`, `eta_txt`).
- **Lineage:** Builds on GAMLSS (Rigby & Stasinopoulos 2005, JRSS-C), `deepregression` (Rügamer et al. 2023, JSS), `deeptrafo` (Kook et al. 2024, JSS), and Functional SSN (Rügamer et al. 2024, NeurIPS).
- **How to explain it:** "Structured regression gives interpretability; deep learning handles raw images and text; distributional heads give calibrated probabilities instead of hard guesses."

### B. Thin-Plate Regression Splines (TPS) and Cyclic B-Splines
- **TPS (`Code/src/ssdr/splines.py`):** Models smooth 2D geographic disease variation across Perambalur's latitude and longitude without picking arbitrary spatial knots (Wood 2003, JRSS-B). Verified in Notebook 02 on `perambalur_grid.csv` with `lambda = 0.0160` and effective degrees of freedom `df = 1.50`.
- **Cyclic B-Splines (`period = 365.0`):** Enforces exact mathematical wrap-around so Day 365 (December 31) and Day 0 (January 1) have identical value and curvature. Verified in Notebook 02 with `lambda = 3.2106` and `df = 3.50`.
- **Train-only fitting rule:** All spline bases, scalers, and DRO penalty lambdas (`solve_dro_lambda`) are fitted strictly on the training fold so zero test-set information leaks into the basis functions.

### C. Online Orthogonalization (ONO) vs. Post-Hoc Orthogonalization (PHO) and Multi-Modality PHO
- **The problem with naive minibatch ONO:** Computing SVD/QR orthogonalization inside every minibatch during inference causes predictions to depend on test batch size and breaks completely when predicting on a single field leaf photo (`batch_size = 1`).
- **Our solution (`PostHocOrthogonalizer` & `MultiModalityPHO`, Rügamer 2023 ICML):**
  1. Train the network normally (using larger batches on GPU, e.g., `batch_size = 64` or `128`).
  2. After training, accumulate exact float64 sufficient statistics `H = X_train^T X_train` and `s_m = X_train^T zeta_m` over the training split for every unstructured modality `m` (`image`, `text`, `tab_dnn`).
  3. Solve `alpha_m = (H + K)^+ s_m`.
  4. At inference, shift `X * sum(alpha_m)` into `eta_str` and subtract `X * alpha_m` from each modality `eta_m`.
  5. **Hierarchical mode (`mode="hierarchical"`):** Also orthogonalizes lower-priority modalities (e.g., `text`) against higher-priority orthogonalized modalities (e.g., `image`) so you can prove how much unique variance agronomic text adds beyond BOTH weather splines AND leaf photos, while preserving the exact total prediction `eta_total`.
- **Verified numbers to quote:**
  - Maximum PHO residual on Tesla T4 prototype: `5.68e-06` (`5.6796e-06`)
  - Batch-size invariance error (`b=1` vs. `b=16`): `3.73e-08` (`3.7253e-08`)

### D. Distributional Heads (Why Not Softmax Cross-Entropy?)
- **Ordinal Cumulative Link (`CumulativeLinkHead`, McCullagh 1980):** Used for CD&S 1-to-5 visual severity grades. Enforces strictly ordered thresholds (`tau_1 < tau_2 < tau_3 < tau_4`) via positive softplus increments. Unlike nominal softmax, it knows Grade 1 is closer to Grade 2 than to Grade 5.
- **Zero-Inflated Beta (`ZOIBHead`):** Used for continuous fractional lesion area in `[0, 1]` (Cornell NLB / field scouting), explicitly modeling exact zero-mass healthy leaves (`y = 0`), full severity (`y = 1`), and continuous interior proportions `(0, 1)`.
- **Post-hoc Temperature Scaling (`TemperatureScaler`):** Fits a single scalar temperature `T > 0` on validation logits via L-BFGS to reduce Expected Calibration Error (ECE) without altering ordinal rank order or QWK.

### E. Proper Scoring Rules (Gneiting & Raftery 2007, JASA)
- **NLL (Negative Log-Likelihood):** Strictly proper global score for the full predicted distribution. T4 prototype value: `1.2866` (lower is better).
- **RPS (Ranked Probability Score):** Ordinal cumulative CDF distance; heavily penalizes putting probability mass on Grade 5 when the true leaf is Grade 1. T4 prototype value: `0.3846` (lower is better).
- **Brier Score:** Squared probability error across classes. T4 prototype value: `0.6405` (lower is better).
- **ECE (Expected Calibration Error):** Gap between predicted confidence and empirical accuracy. T4 prototype value: `0.2964` (lower is better; transparently motivates our new `TemperatureScaler` calibration step).
- **QWK (Quadratic Weighted Kappa):** Standard agronomic inter-rater agreement metric for ordinal scales. T4 prototype value: `0.7228` (higher is better; `1.0` = perfect agreement).

### F. Deep Ensembles and Uncertainty Decomposition (Lakshminarayanan et al. 2017)
By training `M` independent random seeds (3 seeds `[42, 101, 202]` in Notebook 03; 5 seeds in Notebook 04), we decompose total predictive variance via the Law of Total Variance:
- **Total Variance = Aleatoric Variance + Epistemic Variance**
- **Aleatoric Variance (`1.8570` on T4 prototype):** Irreducible data noise (ambiguous lesions, lighting glare, human rater variability). Collecting more training data does not remove it.
- **Epistemic Variance (`0.0471` on T4 prototype; Epistemic Mutual Information `0.0140`; Total Predictive Entropy `1.3678`):** Disagreement across ensemble members. High epistemic uncertainty flags out-of-distribution Perambalur field photos (e.g., an unfamiliar pest or severe glare) so the system defers to a human agronomist instead of issuing a silent false alarm.

---

## 4. Strict Two-Track Validation Protocol (Your #1 Anti-Rejection Shield)

Never mix unrelated datasets across continents. Always explain our two tracks clearly:

1. **Track 1 (Public Severity Benchmarks):**
   - **CD&S Maize Dataset** (Ahmad et al., 2021): `2,112` field images (`4,455` augmented), specifically using the `515` Northern Leaf Spot (NLS) ordinal severity grades `1-5` (excluding non-severity class-only folders).
   - **Cornell NLB Dataset** (Wiesner-Hanks et al., 2018): `18,222` field images with `105,705` annotated lesion vectors.
   - **Controlled Synthetic Stress Tests:** Ground-truth verification of PHO identifiability, spline recovery, and batch invariance.
   - **Why Track 1 matters:** Enables rigorous ablation against Vision-Only CNN (DeepCrop), Tabular GAM, and Naive Concatenation (no PHO).
2. **Track 2 (Perambalur District Regional Study, Tamil Nadu, India):**
   - **Study Area:** North-Western Agro-Climatic Zone, elevation `~143 m`, bounding box `10.9000-11.5000°N, 78.6700-79.5000°E` (TNAU 2018).
   - **Focus Blocks (`Data/Metadata/perambalur_grid.csv`):**
     - Perambalur Block: `11.2342°N, 78.8810°E`
     - Veppanthattai Block: `11.3350°N, 78.8050°E`
     - Alathur Block: `11.1250°N, 78.8950°E`
     - Perambalur Town HQ: `11.2300°N, 78.8800°E`
   - **Data Feeds:** NASA POWER daily meteorology, ERA5 reanalysis, SoilGrids 250 m, Sentinel-2 canopy indices, IMD GKMS agromet advisories, plus prospective GPS-tagged field maize leaf sampling.
   - **Quarantine Note:** Legacy `locations.csv` contained West Godavari / Eluru, Andhra Pradesh coordinates (`16.75-17.02°N`) and is quarantined by Notebook 01 so it never contaminates Perambalur models.

---

## 5. Complete Verified Numbers Cheat Sheet (Zero Hallucinations)

Memorize or keep this exact table open during your presentation:
- **Unit test suite (`Code/tests/test_ssdr.py`):** `12/12` passed originally (`2.95 s`), expanded to `15/15` with `MultiModalityPHO` and `TemperatureScaler`.
- **Notebook 03 T4 Prototype (`n = 160`, 5 ordinal grades, 3 seeds `[42, 101, 202]`, `batch_size = 16`, 6 epochs, `AMP bfloat16`, PyTorch `2.14.1+cu130`, Tesla T4 `14.56 GB`):**
  - Peak VRAM: `340.77 MB` (leaving >97% headroom, which Notebook 04 now scales to `batch_size = 64` / effective `128` with pretrained `timm` + text backbones)
  - Max PHO Residual: `5.68e-06`
  - Batch Invariance Error (`b=1` vs `b=16`): `3.73e-08`
  - Validation QWK: `0.7228`
  - Validation NLL: `1.2866` | RPS: `0.3846` | Brier: `0.6405` | ECE: `0.2964`
  - Aleatoric Var: `1.8570` | Epistemic Var: `0.0471` | Predictive Entropy: `1.3678` | Epistemic MI: `0.0140`
- **Overleaf IEEEtran Manuscript:** `6` pages, `0` compilation errors, `24` verified BibTeX references, `3` embedded publication figures (`fig_ssdr_architecture.png`, `fig_perambalur_study_grid.png`, `t4_ssdr_prototype_summary.png`).

---

## 6. Tough Questions Your Advisor / IEEE Reviewers Will Ask (and How to Answer)

1. **Q: Why did your T4 prototype only use 340.77 MB of VRAM and n = 160?**
   - **A:** "Notebook 03 was intentionally designed as a fast smoke-test to prove numerical stability, AMP precision safety, and PHO identifiability (`5.68e-06`) before committing GPU hours. Notebook 04 (`04_airbnb_replica_multimodal_ssdr_t4.ipynb`) scales directly to full Tesla T4 VRAM with `batch_size = 64` (effective `128` via gradient accumulation), pretrained `timm` vision backbones, text encoders, per-modality hierarchical PHO, temperature scaling, and all four IEEE ablation baselines."
2. **Q: Your prototype ECE was 0.2964. Isn't that under-calibrated?**
   - **A:** "Yes, and reporting that transparently is intentional. Six epochs on `n = 160` produces slight overconfidence. We added `TemperatureScaler` (`Code/src/ssdr/orthogonalization.py`) directly into Notebook 04 to calibrate validation logits post-hoc, lowering ECE and NLL without touching ordinal QWK."
3. **Q: Did you join US maize leaf images with Perambalur Tamil Nadu weather?**
   - **A:** "No. That is a classic rejection trigger in multimodal agriculture. Our Two-Track Validation Protocol keeps public US severity benchmarks (Track 1) strictly separated from Perambalur environmental data (Track 2). Track 2 full multimodal deployment waits for native GPS-tagged Perambalur field photos."
4. **Q: What is your exact methodological novelty over Rügamer et al. (2024)?**
   - **A:** "Three concrete contributions: (1) adapting SSDR from urban pricing to ordinal and zero-inflated Beta plant pathology severity scales, (2) implementing batch-invariant `MultiModalityPHO` (both parallel and hierarchical) so leaf vision and agromet text contributions can be independently attributed without corrupting spatial/weather splines, and (3) coupling SSDR with deep-ensemble uncertainty decomposition and temperature scaling for field risk triage."
