# MaizeGeo3M — Co-Located Real 3-Modality Maize Dataset (`Track 3`)

Observation-level dataset linking **real field photographs**, **causal pre-observation weather/soil/satellite features**, and **label-scrubbed contextual text** at exact `(lat, lon, observed_on)` coordinates from public APIs (2018–2025). Zero synthetic pixels, weather, or coordinates; zero cross-region joins.

## Cohorts & Label Honesty
| Cohort | Label Meaning | `is_human_severity_label` | Allowed Use |
| --- | --- | :---: | --- |
| `foliar_fungal` | iNat + non-iNat GBIF observations of *E. turcicum*, *P. sorghi*, *P. polysora*, *C. zeae-maydis*, *B. maydis*, *Physoderma maydis* | `False` | Positive class in co-located disease occurrence benchmark |
| `host_zea_mays` | Research-grade *Zea mays* observations (India + global, year-balanced `2019–2025`) | `False` | Host baseline (note: not lab-confirmed pathogen-negative leaves) |
| `corn_smut` | Research-grade *Mycosarcoma maydis* (distinct gall phenotype) | `False` | Auxiliary cohort (kept separate from foliar leaf lesions) |
| `pest_faw_india` | India *Spodoptera frugiperda* observations | `False` | Auxiliary pest slice (includes larvae/adults on non-maize hosts; never mix into fungal blight) |

## Files
- `maizegeo3m_master.csv` — complete stitched 3-modality table (tracked).
- `maizegeo3m_images_manifest.csv` — Stage 1 deduplicated image & EXIF/accuracy metadata.
- `maizegeo3m_env_stitched.csv` — Stage 2 causal NASA POWER + ERA5-Land + SoilGrids 5–15 cm + Sentinel-2 L2A 60-day metadata.
- `maizegeo3m_text_corpus.csv` — Stage 3 scrubbed pre-observation text corpus (`leakage_check_passed=True`).
- `images_sample/` — tracked 16-photo preview (`4`/cohort). Full `224×224` JPEGs and API caches live under gitignored `Data/Raw/MaizeGeo3M/`.

## Reproducible Pipeline
```bash
conda activate maize_env
python Code/scripts/maizegeo3m_01_fetch_images.py
python Code/scripts/maizegeo3m_01b_balance_years.py
python Code/scripts/maizegeo3m_02_stitch_env_apis.py
python Code/scripts/maizegeo3m_03_build_causal_text.py
python Code/scripts/run_maizegeo3m_ssdr.py
```

## Anti-Leakage Guarantees
1. Hard assertions enforce `power_max_date < observed_on`, `era5_max_date < observed_on`, and `s2_latest_date < observed_on`.
2. Hard regex gate scrubs all taxon, disease, pest, symptom, crop, and fungicide tokens from `causal_text_scrubbed` (0 hits).
3. Year-balancing (`maizegeo3m_01b_balance_years.py`) removes descending-sort year confounding across cohorts.
4. Spatial-block `2°×2°` `StratifiedGroupKFold` prevents nearby farm/county observations from straddling train and test.

## Limitations
- Citizen-science taxon records indicate occurrence, not human `1–5` ordinal severity ratings.
- `causal_text_scrubbed` is a deterministic pre-observation place/season/weather synopsis (`text_provenance=CAUSAL_PLACE_SEASON_MET_SYNOPSIS_SCRUBBED_NOT_HUMAN_NOTE`), not farmer-authored scouting logs.
- SoilGrids uses representative `5–15 cm` topsoil over a `1 km` box; weather grids span `~9–50 km`.
