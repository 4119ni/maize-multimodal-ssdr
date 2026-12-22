# `Data/` — Multimodal Dataset Inventory & Two-Track Provenance

This directory strictly enforces the **Two-Track Validation Protocol** (`Reports/PROJECT_CHARTER.md`, Decision D002) so unrelated continents or observations are never artificially joined.

## What Lives Here (All 5 Modalities)

| Modality | Path | Track | Status | Format / Notes |
| --- | --- | --- | --- | --- |
| **Spatial Grid** | [Metadata/perambalur_grid.csv](Metadata/perambalur_grid.csv) | Track 2 | Tracked in Git | Verified Perambalur bbox (`10.90–11.50°N, 78.67–79.50°E`) & 3 focus blocks (`Perambalur`, `Veppanthattai`, `Alathur`). Legacy AP `locations.csv` quarantined. |
| **Weather** | `Weather/Perambalur_NASA_POWER_daily.csv` & `Weather/perambalur_weather_causal_lags.csv` | Track 2 | Tracked in Git | REAL NASA POWER `community=AG` daily agroclimatology (`2021–2025`, 4 points, `T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `PRECTOTCORR`, `ALLSKY_SFC_SW_DWN`, `WS2M`, `GDD_10`, `VPD_kPa`, causal `.shift(1)` `7/14/30d` lags). |
| **Soil** | `Soil/perambalur_soilgrids_wcs_points.csv` & `Soil/perambalur_soilgrids_summary.csv` | Track 2 | Tracked in Git | REAL ISRIC SoilGrids 250 m WCS (`EPSG:152160`, NOT paused REST API): `clay`, `silt`, `sand`, `soc`, `phh2o`, `bdod`, `cec` across `0–5`, `5–15`, `15–30 cm` + depth-weighted `0–30 cm` summary. Raw GeoTIFFs cached in gitignored `Data/Raw/soilgrids_wcs_tiffs/`. |
| **Agronomic Text** | `text/perambalur_text_source_manifest.csv`, `text/imd_gkms_perambalur_latest.pdf/.txt`, `text/static_kb_notes.md` | Track 2 | Tracked in Git | Live IMD GKMS Perambalur English agromet advisory PDF + extracted text + strict causal pre-observation manifest (`published_at_utc < observation_at_utc`). Static disease manuals kept KB-only (`static_kb_notes.md`) to prevent target leakage. |
| **Leaf Images** | Google Drive `/content/drive/MyDrive/Nishan/Data/Image/` (`CD&S`, `Cornell_NLB`, `PlantVillage`, `PlantDoc`) | Track 1 | Off-Git (multi-GB) | Kept on Google Drive (`Nishan/`) per storage rules; NOT committed to GitHub. `Code/src/ssdr/data_pipeline.py` switches to real CD&S 515 NLS ordinal images automatically when staged on Drive or `Data/Raw/CD&S`. |
| **Satellite (Optional)** | `satellite/` (Sentinel-2 L2A `NDVI`/`EVI` via GEE) | Track 2 | Optional Blueprint | Implemented in `Colab/02_Perambalur_Env_Extraction/02_perambalur_weather_soil_satellite.ipynb` (cloud-masked for NE monsoon; requires `ee.Authenticate()`). |

## Metadata Registries (`Data/Metadata/`)
- `perambalur_grid.csv` — verified district/block anchor coordinates.
- `data_source_registry.csv` — complete provenance, track assignment, severity-label flag, and local status.
- `label_dictionary.csv` — separates true field severity targets (`CD&S` NLS 1–5, `Cornell NLB` lesion proxy) from classification-only datasets (`PlantVillage`, `PlantDoc`) and Track 2 weather risk proxies.
- `perambalur_feature_dictionary.csv` — exact units, sources, resolutions, and causal lag definitions for every weather & soil feature.
- `geospatial_join_log.csv` — documents approved regional links, quarantined Andhra Pradesh `locations.csv`, and the `FORBIDDEN_JOIN` barrier between Track 1 US/lab images and Track 2 Perambalur data.

## Re-Running the Real Data Downloader
```bash
conda activate maize_env
python Code/scripts/download_perambalur_data.py
```
