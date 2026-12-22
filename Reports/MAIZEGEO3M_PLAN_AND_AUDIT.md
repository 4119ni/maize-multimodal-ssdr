# MaizeGeo3M: Remote-Stitched Real 3-Modality Dataset Plan & Audit

Date: 2026-12-22
Status: Plan approved for implementation (`Track 3: MaizeGeo3M`)

## Goal
Build a reusable, real, observation-level 3-modality maize-pathology dataset (`Image + Co-Located Weather/Soil/Satellite + Causal Label-Scrubbed Text`) strictly from public websites and open APIs—zero physical field collection, zero synthetic pixels/weather/soil, and zero cross-region joins.

## Why Not Perambalur?
Live iNaturalist v1 and GBIF v1 audits returned **0** maize/pest/pathogen records inside Perambalur district (`place_id=32493`) and **0** fungal maize pathogen records across India. Therefore, Track 2 remains Perambalur's 2021–2025 environmental risk baseline, while **Track 3 (`MaizeGeo3M`)** stitches exact `(lat, lon, observed_on)` observations globally (plus real India `Zea mays` and `Spodoptera frugiperda` slices).

## Modalities & Exact Stitching Key: `(round(lat, 4), round(lon, 4), observed_on)`

| Modality | Public Source (No Auth) | Temporal Alignment | Leakage Safeguard |
| --- | --- | --- | --- |
| **Image** (`.jpg`) | iNaturalist API v1 (`quality_grade=research|needs_id`, `photos=true`, `mappable=true`, `observed_on >= 2018-01-01`) + GBIF v1 (`StillImage`, `hasCoordinate=true`) | Exact `observed_on` date | Exact SHA-256 + `dHash64` dedup; `positional_accuracy_m <= 10,000` (flagged if larger or missing) |
| **Weather** (Causal) | NASA POWER AG API (`T2M`, `RH2M`, `PRECTOTCORR`, `WS2M`, `ALLSKY_SFC_SW_DWN`, `GWETTOP`, `GWETROOT`, `CLOUD_AMT`) + Open-Meteo ERA5-Land (`dew_point`, `ET0`, `rain_hours`, `soil_moisture_0_7`, `VPD_max`) | Strictly `[observed_on - 30d, observed_on - 1d]` (7d/14d/30d lags) | Hard assertion `max_weather_date < observed_on` |
| **Soil** (Static) | ISRIC SoilGrids 250 m WCS 2.0.1 (`EPSG:4326` global 0–30 cm: clay, silt, sand, SOC, pH, BD, CEC) | Static soil profile at `(lat, lon)` | Urban/water zero-pixel masking (`raw <= 0` flagged `soil_is_missing=True`, fold-only median imputation inside CV!) |
| **Satellite** (Causal) | Microsoft Planetary Computer STAC Sentinel-2 L2A (`[obs - 60d, obs - 1d]`) | Latest clear scene strictly `< observed_on` | Records scene count, cloud %, days-before-obs; missing values imputed inside CV fold only |
| **Text** (`all-MiniLM-L6-v2`) | Observation location/season context + `[obs - 14d, obs - 1d]` causal agro-meteorological synopsis + date-gated Europe PMC (`pub_date < observed_on`) context | Strictly `< observed_on` | Automated hard regex filter asserts `0` taxon, pathogen, disease, symptom, or fungicide tokens in `causal_text_scrubbed` |

## Cohorts & Target Honesty
- **Primary Core Benchmark (`is_foliar_pathogen` in `{0, 1}`):**
  - Positive (`1`): expert/community-georeferenced foliar maize pathogens (*Exserohilum turcicum*, *Puccinia sorghi*, *Puccinia polysora*, *Cercospora zeae-maydis*, *Bipolaris maydis*/*Cochliobolus heterostrophus*, *Physoderma maydis*).
  - Negative/Host (`0`): georeferenced *Zea mays* host observations (`2018–2025`, matched across years & global + India slices). Caveat: citizen-science *Zea mays* records represent host plants without reported pathogen diagnosis, not lab-verified negative leaf assays.
- **Auxiliary Cohorts (Kept Separate — Never Mixed Into Fungal Severity!):**
  - `corn_smut_mycosarcoma`: *Mycosarcoma maydis* / *Ustilago maydis* (distinct gall phenotype, tracked separately for multi-class/distribution tests).
  - `pest_faw_india`: real India & Tamil Nadu *Spodoptera frugiperda* records (larval/adult/damage photos, kept flagged `is_severity_label=False`).
- **Real Continuous `ZOIBHead` Evaluation (Separate from `MaizeGeo3M` occurrence):**
  - Evaluated on Purdue `CD&S` (`n=1,074` unique EXIF-GPS field photos) using green-masked spectral damage proportion `y in [0, 1]`, reporting exact Spearman correlation against human grades 1–5 (explicitly labeled as an automated spectral proxy, not hand-traced masks).

## Validation Protocol
1. **Spatial-Block `StratifiedGroupKFold` (`2° × 2°` lat/lon cells):** prevents nearby observations from the same farm/county leaking across train and test.
2. **Temporal Holdout Check:** train on earlier years, test on later years (`>= 2023` or `>= 2024`).
3. **Ablations & Baselines:** Weather/Soil/Spatial/DOY only vs. Image only vs. Causal-Text only vs. Unorthogonalized Fusion vs. `MultiModalityPHO` (parallel & hierarchical), plus `LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`.
4. **Proper Scoring Rules & Significance:** NLL, Brier, ECE (10-bin), ROC-AUC, PR-AUC, plus paired cluster bootstrap 95% CIs (`B=5,000` over `2° × 2°` spatial blocks).

## Known Limitations (Stated Upfront)
1. Citizen-science labels (`iNaturalist` / `GBIF`) verify taxon presence, **not** quantitative `1–5` ordinal severity.
2. `Zea mays` host photos include whole-plant/ear/tassel views and unexamined leaves (false negatives possible).
3. `positional_accuracy` varies across observers; weather/soil grids (`~9–50 km` / `250 m`) reflect meso-scale conditions rather than micro-canopy wetness sensors.
4. `causal_text_scrubbed` excludes pathogen names to prevent trivial label leakage; true farmer-authored pre-observation scouting logs remain an open field-collection target.
