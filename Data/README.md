# `Data/` Inventory & Provenance

Tracks are separated to avoid cross-region joins. All 1,077 Purdue `CD&S/Dataset_Severity` images carry EXIF GPS inside `40.472947–40.473206°N, -86.993142 to -86.993033°W` (West Lafayette, IN, USA; two dates: `2020-07-15` and `2020-07-19`). Perambalur, Tamil Nadu lies at `10.90–11.50°N, 78.67–79.50°E`. Legacy Drive `locations.csv` and `Data/Weather/NASA_POWER/*` fall in Andhra Pradesh (`15–18°N, 79–83°E`) and are quarantined.

Non-CSV samples, GeoTIFF rasters, PDFs, and text corpora are tracked directly under `Data/Image/`, `Data/Soil/tiffs/`, `Data/satellite/tiffs/`, and `Data/text/`. Bulk image archives stay in gitignored `Data/Raw/` (`218 MB`) and are reproducible with the fetcher scripts below.

| Modality | Tracked Path | Bulk Local Archive (`Data/Raw/`, gitignored) | Track | Summary |
| --- | --- | --- | --- | --- |
| Spatial grid | [Metadata/perambalur_grid.csv](Metadata/perambalur_grid.csv) | — | Track 2 | Perambalur bbox corners, town center, and 3 focus blocks (`Perambalur`, `Veppanthattai`, `Alathur`). |
| Weather (NASA POWER) | `Weather/Perambalur_NASA_POWER_daily.csv`, `perambalur_weather_causal_lags.csv` | — | Track 2 | 2021–2025 daily (`7,304` rows, 0 missing) with `.shift(1)` 7/14/30-day lags. |
| Reanalysis (ERA5-Land) | `Weather/perambalur_era5_openmeteo_daily.csv` | — | Track 2 | Open-Meteo daily (`7,304` rows, 0 missing): dew point, ET0, rain hours, cloud, soil moisture (`0–7`, `7–28 cm`), VPD max, forward 7-day leaf-wetness target. |
| Soil (SoilGrids 250 m) | `Soil/tiffs/*.tif` (`21` GeoTIFFs, `1.7 MB`), `Soil/perambalur_soilgrids_*.csv` | `soilgrids_wcs_tiffs/` | Track 2 | ISRIC WCS 2.0.1 (`EPSG:152160`): 7 properties × 3 depths; zero-valued urban/water pixels imputed with `bbox_mean`, closure `99.93–100.05%`. |
| Satellite wetness/cloud | `satellite/perambalur_nasa_power_soilwet_cloud.csv` | — | Track 2 | NASA POWER `GWETTOP`, `GWETROOT`, `CLOUD_AMT`, `ALLSKY_SFC_PAR_TOT` (`7,304` rows, 0 missing). |
| Sentinel-2 L2A & Sentinel-1 RTC | `satellite/tiffs/*.tif` (`12` GeoTIFFs + `4` PNGs, `4.0 MB`), `satellite/perambalur_sentinel{1,2}_*.csv` | — | Track 2 | `894` paginated Jan–Dec `44PKT` scenes (`58.5%` >40% cloud), `229` S1 RTC scenes, `88` Orbit-92 rows, plus `256×256` `EPSG:32644` patches over `PBL_BLK_01` (`S2 B04/B08/NDVI`, `S1 VV/VH/RVI`). |
| Agromet bulletin & DAP PDF | `text/imd_gkms_perambalur_latest.pdf/.txt`, `text/tnau_perambalur_dap_2017_18.pdf` (`124` pp., `2.49 MB`), `perambalur_text_source_manifest.csv` | — | Track 2 | Live IMD GKMS Bulletin No. `75/2026` (`18.12.2026`; Rice & Cattle) and TNAU Perambalur District Agriculture Plan (`2017–18`, static reference). |
| Literature corpus | `text/india_maize_published_articles.csv`, `text/real_articles/*.txt` | — | KB | 60 Europe PMC abstracts (`12` × 5 maize disease/pest queries) with DOIs and leakage tags. |
| CD&S NLS severity photos | `Image/CD&S_NLS_Sample/` (`25` JPEGs, 5/grade), [Metadata/cds_all_1077_manifest.csv](Metadata/cds_all_1077_manifest.csv) | `CD&S_Severity_All_224/` (`1,077`), `CD&S_Severity_Sample_224/` (`100`) | Track 1 | OSF `s6ru5` Northern Leaf Spot grades 1–5 (`1,074` unique SHA-256, `1,073` dHash64 groups). |
| Cornell NLB handheld sample | `Image/Cornell_NLB_Sample/` (`15` JPEGs, `0.6 MB`), [Metadata/cornell_nlb_handheld_sample_manifest.csv](Metadata/cornell_nlb_handheld_sample_manifest.csv) | `Cornell_NLB_Handheld_Sample/` (`50`) | Track 1 | Streamed from OSF `p67rz` (`arwmy`: `images_handheld.tar.gz`, `6000×4000`, Aug–Sep 2015, `0/50` EXIF GPS). Annotation CSVs (`7ue84`, `u6mfb`) on OSF's Google Drive provider returned HTTP `404` on 2026-12-22 (`is_severity_label=False`). |
| PlantVillage maize | `Image/PlantVillage_Maize_Sample/` (`20` JPEGs, 5/class), [Metadata/plantvillage_maize_manifest.csv](Metadata/plantvillage_maize_manifest.csv) | `PlantVillage_Maize/` (`3,852`, `57 MB`) | Track 1 | Lab disease-class pretraining only (`is_severity_label=False`; `arXiv:1511.08060`). |
| PlantDoc maize | `Image/PlantDoc_Maize_Sample/` (`15` JPEGs, 5/class), [Metadata/plantdoc_maize_manifest.csv](Metadata/plantdoc_maize_manifest.csv) | `PlantDoc_Maize/` (`376` train+test, `125 MB`) | Track 1 | Field disease-class domain-shift only (`is_severity_label=False`; `arXiv:1911.10317`). |
| Biodiversity API audit | `Image/iNat_BioAPI_Sample/` (`10` JPEGs, 5/taxon), [Metadata/public_gps_photo_api_audit.csv](Metadata/public_gps_photo_api_audit.csv), `india_global_inat_gbif_maize_records.csv` | `iNat_India_Maize_BioAPI/` (`65`, `7.8 MB`) | Audit | 206 iNaturalist/GBIF GPS+UTC presence records (`is_severity_label=False`). |
| Co-located 3-modality (`MaizeGeo3M`) | `MaizeGeo3M/maizegeo3m_master.csv` (`644` rows), `MaizeGeo3M/images_sample/` (`16` JPEGs), `MaizeGeo3M/README.md` (`2.3 MB`) | `Data/Raw/MaizeGeo3M/` (`644` JPEGs + API caches, `229 MB`) | Track 3 | Exact `(lat, lon, observed_on)` remote-stitched dataset across `266` `2°×2°` blocks (`POWER 644/644`, `ERA5 644/644`, `S2 644/644`, `SoilGrids 597/644`, `0` text-leakage hits; occurrence labels, not human severity). |

Other metadata tables: `data_source_registry.csv`, `label_dictionary.csv`, `perambalur_feature_dictionary.csv`, `geospatial_join_log.csv`.

```bash
conda activate maize_env
python Code/scripts/download_perambalur_data.py
python Code/scripts/download_multimodal_real_apis.py
python Code/scripts/download_sar_and_india_geo_apis.py
python Code/scripts/download_all_cds_osf.py
python Code/scripts/download_noncsv_data_assets.py
python Code/scripts/download_cornell_nlb_sample.py
python Code/scripts/maizegeo3m_01_fetch_images.py
python Code/scripts/maizegeo3m_01b_balance_years.py
python Code/scripts/maizegeo3m_02_stitch_env_apis.py
python Code/scripts/maizegeo3m_03_build_causal_text.py
```
