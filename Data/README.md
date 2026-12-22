# `Data/` — Real Multimodal Dataset Inventory & Two-Track Provenance

This directory strictly enforces the **Two-Track Validation Protocol** (`Reports/PROJECT_CHARTER.md`, Decision D002), backed by forensic **EXIF GPS decoding**: Drive `CD&S/Dataset_Severity/one/IMG_4253.jpg` sits at **`40.472958°N, -86.993119°W` (July 15, 2020, Purdue ACRE, Indiana, USA)**, whereas Perambalur, Tamil Nadu sits at **`11.23°N, 78.88°E`**. Unrelated continents are never joined.

## Real Data Assets (Zero Synthetic Data in Applications 1–3)

| Modality | Path | Track | Provenance & Count |
| --- | --- | --- | --- |
| **Spatial Grid** | [Metadata/perambalur_grid.csv](Metadata/perambalur_grid.csv) | Track 2 | Verified Perambalur bbox (`10.90–11.50°N, 78.67–79.50°E`) & 3 focus blocks (`Perambalur`, `Veppanthattai`, `Alathur`). Legacy AP `locations.csv` quarantined. |
| **Weather (NASA POWER)** | `Weather/Perambalur_NASA_POWER_daily.csv` & `perambalur_weather_causal_lags.csv` | Track 2 | Real daily agroclimatology (`2021–2025`, `7,304` rows, `0` missing; `T2M`, `RH2M`, `PRECTOTCORR`, `GDD_10`, `VPD`, causal `.shift(1)` lags). |
| **Reanalysis (ERA5-Land)** | `Weather/perambalur_era5_openmeteo_daily.csv` | Track 2 | Real Open-Meteo ERA5-Land daily series (`2021–2025`, `7,304` rows, `0` missing): dew point, `ET0`, precipitation hours, cloud cover, soil moisture (`0–7`, `7–28 cm`), `VPD max`, and forward 7-day leaf-wetness risk target. |
| **Soil (SoilGrids 250 m)** | `Soil/perambalur_soilgrids_wcs_points.csv` & `perambalur_soilgrids_summary.csv` | Track 2 | Real ISRIC SoilGrids 250 m WCS (`EPSG:152160`): 7 properties × 3 depths (`0–30 cm` closure `99.93–100.05%` after urban-zero masking). Raw GeoTIFFs cached in gitignored `Data/Raw/soilgrids_wcs_tiffs/`. |
| **Satellite Wetness & Cloud** | `satellite/perambalur_nasa_power_soilwet_cloud.csv` | Track 2 | Real NASA POWER `GWETTOP`, `GWETROOT`, `CLOUD_AMT`, `ALLSKY_SFC_PAR_TOT` (`2021–2025`, `7,304` rows, `0` missing). |
| **Sentinel-2 L2A STAC & NDVI** | `satellite/perambalur_sentinel2_stac_scenes.csv` & `perambalur_sentinel2_ndvi_evi_samples.csv` | Track 2 | Real Planetary Computer STAC catalog (`1,000` scenes, `2021–2025`; **`70.6%` >40% cloud**) + `64` clear `10 m` COG `NDVI`/`EVI` patches on tile `44PKT` (`16` dates, `2022–2025`). |
| **Live Agromet Advisory** | `text/imd_gkms_perambalur_latest.pdf/.txt` & `perambalur_text_source_manifest.csv` | Track 2 | Live IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`; covers Rice & Cattle — motivating crop-entity gating). |
| **Published Maize Articles** | `text/india_maize_published_articles.csv` & `text/real_articles/*.txt` | Track 2 KB | `60` real peer-reviewed Europe PMC articles (`12` × 5 topics: SDM, TLB, MLB, Common Rust/BLSB, Fall Armyworm) with DOIs, journals, years, abstracts, and automated leakage tags. |
| **Sentinel-1 RTC SAR (VV/VH/RVI)** | `satellite/perambalur_sentinel1_rtc_scenes.csv` & `perambalur_sentinel1_sar_vv_vh_timeseries.csv` | Track 2 | `229` cloud-free C-band SAR scenes (`2021–2025`) + `88` Orbit-92 `VV/VH/RVI` patch rows (`22` dates; `18` Nov scenes vs. `4` clear S2). |
| **Full-Year Sentinel-2 L2A (`44PKT`)** | `satellite/perambalur_sentinel2_44pkt_fullyear_scenes.csv` | Track 2 | `894` paginated Jan–Dec scenes (`2021–2025`; **`58.5%` >40% cloud**, `54–78%` May–Dec). |
| **iNat / GBIF GPS+UTC Audit** | [Metadata/public_gps_photo_api_audit.csv](Metadata/public_gps_photo_api_audit.csv) & `india_global_inat_gbif_maize_records.csv` | Audit | `206` real GPS+UTC records (`65` presence photos in gitignored `Data/Raw/iNat_India_Maize_BioAPI/`, `is_severity_label=False`). Proves **Perambalur=0**, **India fungal=0**. |
| **Full Real `CD&S` Archive (`1,077`)** | [Metadata/cds_all_1077_manifest.csv](Metadata/cds_all_1077_manifest.csv) + OSF `s6ru5` / Drive | Track 1 | ALL **`1,077`** real DSLR photos (`1,074` unique SHA-256, `1,073` dHash groups; `1,077/1,077` EXIF GPS verified `40.47295–40.47321°N, -86.99314–-86.99303°W` Purdue ACRE, USA). `224×224` JPEGs in gitignored `Data/Raw/CD&S_Severity_All_224/`. |
| **Real Field Leaf Photos (100 Pilot)** | [Metadata/cds_real_sample_manifest.csv](Metadata/cds_real_sample_manifest.csv) + Drive `CD&S/Dataset_Severity/{one..five}` | Track 1 | Initial `100`-photo Drive sample (`224×224` in gitignored `Data/Raw/CD&S_Severity_Sample_224/`). |

## Reproducing Live API Fetches
```bash
conda activate maize_env
python Code/scripts/download_perambalur_data.py
python Code/scripts/download_multimodal_real_apis.py
```
