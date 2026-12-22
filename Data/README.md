# `Data/` Inventory & Provenance

Tracks are separated to avoid cross-region joins. All 1,077 Purdue `CD&S/Dataset_Severity` images carry EXIF GPS inside `40.472947–40.473206°N, -86.993142 to -86.993033°W` (West Lafayette, IN, USA; two dates: `2020-07-15` and `2020-07-19`). Perambalur, Tamil Nadu lies at `10.90–11.50°N, 78.67–79.50°E`. Legacy Drive `locations.csv` and `Data/Weather/NASA_POWER/*` fall in Andhra Pradesh (`15–18°N, 79–83°E`) and are quarantined.

| Modality | Path | Track | Summary |
| --- | --- | --- | --- |
| Spatial grid | [Metadata/perambalur_grid.csv](Metadata/perambalur_grid.csv) | Track 2 | Perambalur bbox corners, town center, and 3 focus blocks (`Perambalur`, `Veppanthattai`, `Alathur`). |
| Weather (NASA POWER) | `Weather/Perambalur_NASA_POWER_daily.csv`, `perambalur_weather_causal_lags.csv` | Track 2 | 2021–2025 daily (`7,304` rows, 0 missing) with `.shift(1)` 7/14/30-day lags. |
| Reanalysis (ERA5-Land) | `Weather/perambalur_era5_openmeteo_daily.csv` | Track 2 | Open-Meteo daily (`7,304` rows, 0 missing): dew point, ET0, rain hours, cloud, soil moisture (`0–7`, `7–28 cm`), VPD max, forward 7-day leaf-wetness target. |
| Soil (SoilGrids 250 m) | `Soil/perambalur_soilgrids_wcs_points.csv`, `perambalur_soilgrids_summary.csv` | Track 2 | ISRIC WCS 2.0.1 (`EPSG:152160`): 7 properties x 3 depths; zero-valued urban/water pixels imputed with `bbox_mean` (`is_bbox_mean_fallback`), closure `99.93–100.05%`. Raw TIFFs in gitignored `Data/Raw/soilgrids_wcs_tiffs/`. |
| Satellite wetness/cloud | `satellite/perambalur_nasa_power_soilwet_cloud.csv` | Track 2 | NASA POWER `GWETTOP`, `GWETROOT`, `CLOUD_AMT`, `ALLSKY_SFC_PAR_TOT` (`7,304` rows, 0 missing). |
| Sentinel-2 L2A | `satellite/perambalur_sentinel2_44pkt_fullyear_scenes.csv`, `perambalur_sentinel2_stac_scenes.csv`, `perambalur_sentinel2_ndvi_evi_samples.csv` | Track 2 | 894 paginated Jan–Dec `44PKT` scenes (`58.5%` >40% cloud); earlier 1,000-scene Jun–Dec snapshot; 64 clear 10 m COG NDVI/EVI patches (`16` dates, `2022–2025`). |
| Sentinel-1 RTC SAR | `satellite/perambalur_sentinel1_rtc_scenes.csv`, `perambalur_sentinel1_sar_vv_vh_timeseries.csv` | Track 2 | 229 scenes (2021–2025) and 88 Orbit-92 `VV`/`VH`/`VH-VV`/`RVI` patches (`22` dates). |
| Agromet bulletin | `text/imd_gkms_perambalur_latest.pdf/.txt`, `perambalur_text_source_manifest.csv` | Track 2 | Live IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`); covers Rice and Cattle. |
| Literature corpus | `text/india_maize_published_articles.csv`, `text/real_articles/*.txt` | KB | 60 Europe PMC abstracts (`12` x 5 maize disease/pest queries) with DOIs and leakage tags. |
| Biodiversity API audit | [Metadata/public_gps_photo_api_audit.csv](Metadata/public_gps_photo_api_audit.csv), `india_global_inat_gbif_maize_records.csv` | Audit | 206 iNaturalist/GBIF GPS+UTC presence records (`is_severity_label=False`; 65 JPEGs in gitignored `Data/Raw/iNat_India_Maize_BioAPI/`). |
| CD&S full archive | [Metadata/cds_all_1077_manifest.csv](Metadata/cds_all_1077_manifest.csv) | Track 1 | 1,077 OSF `s6ru5` NLS severity photos (`1,074` unique SHA-256, `1,073` dHash64 groups). `224x224` JPEGs in gitignored `Data/Raw/CD&S_Severity_All_224/`. |
| CD&S pilot sample | [Metadata/cds_real_sample_manifest.csv](Metadata/cds_real_sample_manifest.csv) | Track 1 | Earlier 100-photo Drive subset (`Data/Raw/CD&S_Severity_Sample_224/`). |

Other metadata tables: `data_source_registry.csv`, `label_dictionary.csv`, `perambalur_feature_dictionary.csv`, `geospatial_join_log.csv`.

```bash
conda activate maize_env
python Code/scripts/download_perambalur_data.py
python Code/scripts/download_multimodal_real_apis.py
python Code/scripts/download_sar_and_india_geo_apis.py
python Code/scripts/download_all_cds_osf.py
```
