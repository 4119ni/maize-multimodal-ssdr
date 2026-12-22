# Perambalur Field Data-Collection Protocol (Track 2 Native Multimodal Survey)

Last updated: 2026-12-22
Target Region: Perambalur District, Tamil Nadu, India (Veppanthattai, Perambalur, and Alathur blocks; `10.90–11.50°N, 78.67–79.50°E`)
Primary Crop: Maize (*Zea mays* L.)

## 1. Purpose

Publicly available maize datasets do not simultaneously link field leaf photos, verified severity ratings, exact GPS coordinates, capture timestamps, local weather, soil, satellite indices, and pre-observation agronomic text (Decision D002). This protocol defines the standardized smartphone survey needed to close the Track 2 validation gap genuinely without synthetic joins.

## 2. Sampling Design and Seasonality

- **Blocks:** Stratified across Perambalur (black cotton/clay loam), Veppanthattai (black cotton/sandy loam), and Alathur (partial red loam).
- **Target Farms:** At least 30 plots per block (90+ plots total), spaced >= 200 m apart to preserve spatial-block cross-validation independence.
- **Sowing Windows (TNAU):**
  - Rainfed primary crop: Sep–Oct (*Purattasi pattam*).
  - Irrigated secondary crops: Jun–Jul (*Aadi*), Nov–Dec (*Karthigai*), Jan–Feb (*Thai*).
- **Visits per Plot:** 4 visits aligned to growth stages: V4–V6 (seedling/early whorl), V8–VT (late vegetative/tasseling), R1–R2 (silking/blister), and R4–R5 (dough/dent).

## 3. Mandatory Observation Schema (`field_survey_manifest.csv`)

Every captured leaf photo must record:

| Column | Type | Required | Validation Rule |
| --- | --- | --- | --- |
| `obs_id` | string | Yes | Unique UUID |
| `plot_id` | string | Yes | Stable plot key for grouped CV (`GroupKFold`) |
| `block` | enum | Yes | `Perambalur`, `Veppanthattai`, `Alathur` |
| `gps_lat`, `gps_lon` | float | Yes | Must fall inside `10.90–11.50 N, 78.67–79.50 E` (EXIF retained) |
| `captured_at_utc` | ISO-8601 | Yes | Used for strict causal joins (`weather <= t-1`, `advisory < t`) |
| `cultivar` | string | Yes | e.g., `COH(M) 8`, `COH(M) 11`, `COH(M) 12`, `IMH 234`, `NK 6240`, `Other` |
| `irrigation_regime` | enum | Yes | `rainfed`, `open_well`, `tube_well`, `drip` |
| `growth_stage` | enum | Yes | `V4-V6`, `V8-VT`, `R1-R2`, `R4-R5` |
| `primary_disease` | enum | Yes | `Healthy`, `SDM`, `TLB_NCLB`, `Common_Rust`, `MLB_SCLB`, `BLSB`, `Other` |
| `severity_grade_1_5` | int | Yes | Ordinal 1–5 rubric (below); trained agronomist consensus for >= 20% double-scored subset |
| `affected_leaf_area_pct` | float | Recommended | Continuous `[0, 100]` estimated via reference chart or ImageJ/LeafByte for ZOIB head |
| `faw_damage_flag` | bool | Yes | **Mandatory confounder flag** for Fall Armyworm (*Spodoptera frugiperda*) chewing/whorl damage (peaks in Nov) |
| `image_filename` | string | Yes | Original uncropped JPEG/PNG with EXIF intact |
| `pre_obs_note` | string | Optional | Pre-diagnosis scouting note recorded **before** severity grading (zero treatment/pathogen leakage) |

## 4. Standardized 1–5 Ordinal Severity Rubric (Foliar Blights / Rust / Spot)

- **Grade 1 (Trace / Healthy):** `0%` visible lesion area (healthy) or `< 1%` isolated flecks.
- **Grade 2 (Low):** `1–5%` leaf area affected on lower leaves only.
- **Grade 3 (Moderate):** `6–20%` leaf area affected; scattered lesions reaching mid-canopy.
- **Grade 4 (High):** `21–50%` leaf area affected; coalescing lesions across mid-to-upper canopy.
- **Grade 5 (Severe):** `> 50%` leaf area necrotic/blighted; premature senescence risk.

*(For Sorghum Downy Mildew, record systemic plant incidence `infected_plants / total_plants_m` for the `BetaBinomialHead` rather than foliar percentage.)*

## 5. Photography and Quality Control

- Capture 1080p+ natural daylight photos (`>= 30 cm` distance, leaf blade occupying >= 60% of frame, neutral card or hand-free background when practical).
- Record exact **Fall Armyworm (`faw_damage_flag=True`)** separately so chewing holes are never mislabeled as fungal necrotic lesions.
- Enable smartphone Location Services so EXIF GPS + UTC timestamps survive upload; deduplicate with SHA-256 + `dHash <= 4` in Notebook 01 before splitting.

## 6. Strictly Causal External Joins (Automated via Notebook 02)

1. **Weather:** NASA POWER / ERA5 daily lags (`7d`, `14d`, `30d`) ending at `t-1` (strictly `< captured_at_utc`).
2. **Soil:** Nearest 250 m SoilGrids WCS cell (`clay`, `silt`, `sand`, `soc`, `phh2o`, `bdod`, `cec`, `0–30 cm`) validated with periodic local soil-test cards.
3. **Satellite:** Cloud-masked Sentinel-2 L2A `NDVI`/`EVI` median composite from `[t-30d, t-1d]`.
4. **Text:** Most recent IMD GKMS Perambalur bulletin with `published_at_utc < captured_at_utc`. Never attach static disease guides by class name.
