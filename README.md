# Multimodal Semi-Structured Distributional Regression (SSDR) for Probabilistic Maize Disease Severity Prediction

Probabilistic plant pathology framework integrating structured weather, soil, and spatial smooths with unstructured maize leaf imagery and agronomic text via batch-invariant Post-Hoc Orthogonalization (PHO) and deep ensembles.

- **Single Crop Focus:** Maize (*Zea mays* L.)
- **Regional Study Area:** Perambalur District, Tamil Nadu, India (Perambalur, Veppanthattai, and Alathur blocks; `10.90–11.50°N, 78.67–79.50°E`)
- **Manuscript Target:** Standard two-column IEEE journal format (`IEEEtran`, 6 pages, 24 verified BibTeX references)

---

## End-to-End Research Workflow

```mermaid
flowchart LR
    subgraph T1["Track 1: Public Severity Benchmarks"]
        A1["CD&S Maize<br/>515 NLS Ordinal 1-5"]
        A2["Cornell NLB<br/>18,222 Images / 105,705 Lesions"]
        A3["Synthetic Stress Tests<br/>PHO & Spline Verification"]
    end

    subgraph T2["Track 2: Perambalur Regional Study"]
        B1["NASA POWER & ERA5<br/>Daily Weather"]
        B2["SoilGrids 250m & Sentinel-2<br/>Soil & Canopy"]
        B3["IMD GKMS Bulletins<br/>Agronomic Text + Field Protocol"]
    end

    subgraph SSDR["PyTorch 2.x SSDR Core (Code/src/ssdr)"]
        C1["Structured Smooths<br/>Linear + TPS Spatial + Cyclic DOY"]
        C2["Unstructured Encoders<br/>Leaf Vision + Text Embeddings"]
        C3["Batch-Invariant PHO<br/>Frozen Train QR Projection"]
        C4["Distributional Heads<br/>Ordinal Cumulative Link / ZIB"]
        C5["3-Seed Deep Ensemble<br/>Aleatoric + Epistemic Uncertainty"]
    end

    subgraph OUT["Verified Outputs & Deliverables"]
        D1["Colab T4 Prototype<br/>Peak 340.77 MB VRAM"]
        D2["Overleaf IEEEtran Paper<br/>6 Pages, 0 Errors"]
        D3["25-Slide Keynote & PPTX<br/>+ QA Audit Report"]
    end

    T1 --> C1
    T1 --> C2
    T2 -. "Strict Two-Track Separation<br/>(No Cross-Dataset Joins)" .-> C1
    C1 --> C3
    C2 --> C3
    C3 --> C4
    C4 --> C5
    C5 --> D1
    D1 --> D2
    D2 --> D3
```

## Four-Notebook Execution Pipeline

```mermaid
graph TD
    NB00["Notebook 00: Environment Setup<br/>Drive Mount, Editable ssdr Install, T4 Audit"]
    NB01["Notebook 01: Data Audit & Leakage Check<br/>CD&S / Cornell Hashes & Non-Overlapping Splits"]
    NB02["Notebook 02: Perambalur Env Extraction<br/>Weather/Soil/Satellite Tables + TPS & DOY Splines"]
    NB03["Notebook 03: T4 Small-Batch SSDR Prototype<br/>3-Seed AMP bfloat16 Training, PHO & Metrics"]

    NB00 --> NB01
    NB00 --> NB02
    NB01 --> NB03
    NB02 --> NB03
```

---

## Visual Architecture and Verified Results

### 1. Multimodal SSDR Architecture (Airbnb-to-Maize Translation)
![Multimodal SSDR Architecture](Overleaf/figures/fig_ssdr_architecture.png)

### 2. Perambalur District Spatial Study Grid
![Perambalur Spatial Study Grid](Overleaf/figures/fig_perambalur_study_grid.png)

### 3. Tesla T4 Small-Batch Prototype Summary (3 Seeds, AMP `bfloat16`)
![Tesla T4 Prototype Diagnostic Summary](Overleaf/figures/t4_ssdr_prototype_summary.png)

### Verified Tesla T4 Prototype Metrics (Track 1 Stress Test, `n = 160`)

| Metric | Verified Value | Diagnostic Meaning |
| --- | --- | --- |
| Pytest Unit Suite | `12 / 12 passed (2.95 s)` | Splines, PHO, distributions, and ensemble invariants verified |
| Peak GPU VRAM | `340.77 MB` | Executed on free Google Colab NVIDIA Tesla T4 (`14.56 GB`) |
| Max PHO Residual | `5.68e-06` | Deep features orthogonal to structured splines |
| Batch Invariance Error (`b=1` vs `b=16`) | `3.73e-08` | Deterministic single-leaf inference via frozen train QR |
| Validation QWK | `0.7228` | Ordinal severity agreement across 3 ensemble seeds |
| Validation NLL / RPS / Brier / ECE | `1.2866` / `0.3846` / `0.6405` / `0.2964` | Strictly proper scoring profile (motivates temperature scaling) |
| Aleatoric Var / Epistemic Var | `1.8570` / `0.0471` | Predictive entropy `1.3678`; epistemic mutual info `0.0140` |

---

## Clickable Repository File Directory

Every code module, notebook, manuscript file, figure, report, and presentation artifact in this repository is linked below.

### Root & Configuration
- [README.md](README.md) — Project overview, Mermaid workflow graphs, verified metrics, and clickable file map
- [ANTIGRAVITY_GOAL_PROMPT.md](ANTIGRAVITY_GOAL_PROMPT.md) — Original end-to-end engineering handoff prompt
- [.gitignore](.gitignore) — Git exclusion rules for Python, Colab, LaTeX, and raw dataset binaries
- [configs/project_config.yaml](configs/project_config.yaml) — Central experiment, spline, and Perambalur region configuration

### Core PyTorch SSDR Package (`Code/`)
- [Code/pyproject.toml](Code/pyproject.toml) — Package metadata and editable installation spec
- [Code/src/ssdr/SPEC.md](Code/src/ssdr/SPEC.md) — Mathematical specification for splines, PHO, and distributional heads
- [Code/src/ssdr/__init__.py](Code/src/ssdr/__init__.py) — Public package exports
- [Code/src/ssdr/splines.py](Code/src/ssdr/splines.py) — Thin-Plate Regression Splines (`TPS`) and Cyclic B-Splines (`period=365`)
- [Code/src/ssdr/orthogonalization.py](Code/src/ssdr/orthogonalization.py) — Batch-invariant Post-Hoc Orthogonalization (`fit_pho`)
- [Code/src/ssdr/distributions.py](Code/src/ssdr/distributions.py) — Ordinal Cumulative Link and Zero-Inflated Beta distributional heads
- [Code/src/ssdr/model.py](Code/src/ssdr/model.py) — Unified Multimodal SSDR PyTorch module
- [Code/src/ssdr/ensemble.py](Code/src/ssdr/ensemble.py) — Deep ensemble training and aleatoric/epistemic uncertainty decomposition
- [Code/tests/test_ssdr.py](Code/tests/test_ssdr.py) — 12-test unit verification suite (`pytest`)

### Google Colab Pipeline (`Colab/`)
- [Colab/00_Environment_Setup/00_environment_setup.ipynb](Colab/00_Environment_Setup/00_environment_setup.ipynb) — Drive mount, package install, and CUDA T4 check
- [Colab/01_Data_Audit/01_data_audit_and_leakage_check.ipynb](Colab/01_Data_Audit/01_data_audit_and_leakage_check.ipynb) — CD&S and Cornell NLB audit and leakage verification
- [Colab/02_Perambalur_Env_Extraction/02_perambalur_weather_soil_satellite.ipynb](Colab/02_Perambalur_Env_Extraction/02_perambalur_weather_soil_satellite.ipynb) — Perambalur weather, soil, satellite, and spline verification
- [Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb](Colab/03_T4_SmallBatch_Prototype/03_t4_smallbatch_ssdr_demo.ipynb) — Executed Tesla T4 3-seed SSDR prototype notebook

### Spatial Metadata (`Data/`)
- [Data/Metadata/perambalur_grid.csv](Data/Metadata/perambalur_grid.csv) — Verified Perambalur district bounding box and block anchor coordinates

### IEEE Journal Manuscript (`Overleaf/`)
- [Overleaf/main.tex](Overleaf/main.tex) — Standard two-column `IEEEtran` journal master document
- [Overleaf/sections/02_literature_review.tex](Overleaf/sections/02_literature_review.tex) — Literature review, Airbnb-to-Maize methodology translation, and gap matrix
- [Overleaf/references.bib](Overleaf/references.bib) — 24 verified peer-reviewed BibTeX citations
- [Overleaf/figures/fig_ssdr_architecture.png](Overleaf/figures/fig_ssdr_architecture.png) — Figure 1: Multimodal SSDR architecture diagram
- [Overleaf/figures/fig_perambalur_study_grid.png](Overleaf/figures/fig_perambalur_study_grid.png) — Figure 2: Perambalur district spatial study grid
- [Overleaf/figures/t4_ssdr_prototype_summary.png](Overleaf/figures/t4_ssdr_prototype_summary.png) — Figure 3: Executed Tesla T4 prototype 3-panel summary

### Presentation Deliverables (`Presentation/`)
- [Presentation/Maize_Multimodal_SSDR_Presentation.pptx](Presentation/Maize_Multimodal_SSDR_Presentation.pptx) — 25-slide editable 16:9 PowerPoint deck (Keynote-compatible `.pptx`)

### Research Reports & Audits (`Reports/`)
- [Reports/PROJECT_CHARTER.md](Reports/PROJECT_CHARTER.md) — Research scope, objectives, and Two-Track Protocol charter
- [Reports/PROJECT_STATUS.md](Reports/PROJECT_STATUS.md) — Current milestone tracking and verification status
- [Reports/TASK_LEDGER.csv](Reports/TASK_LEDGER.csv) — Granular task ledger across engineering and writing tracks
- [Reports/DECISIONS.md](Reports/DECISIONS.md) — Architecture and experimental integrity decision log
- [Reports/PROJECT_CHALLENGES_AND_SOLUTIONS.md](Reports/PROJECT_CHALLENGES_AND_SOLUTIONS.md) — Engineering and data obstacles with verified fixes
- [Reports/methodology.md](Reports/methodology.md) — Detailed statistical methodology notes
- [Reports/regional_study_profile.md](Reports/regional_study_profile.md) — Perambalur agro-climatic and cropping profile
- [Reports/T4_PROTOTYPE_ADVISOR_BRIEFING.md](Reports/T4_PROTOTYPE_ADVISOR_BRIEFING.md) — Cell-by-cell advisor briefing for Notebook 03
- [Reports/SENIOR_IEEE_REVIEWER_AUDIT.md](Reports/SENIOR_IEEE_REVIEWER_AUDIT.md) — Senior IEEE Transactions reviewer rejection-risk audit
- [Reports/PRESENTATION_QA_REPORT.md](Reports/PRESENTATION_QA_REPORT.md) — 25-slide storyboard, automated validation, and visual QA report

---

## Quick Local Verification

```bash
cd Code
PYTHONPATH=src pytest -v tests/test_ssdr.py
```
