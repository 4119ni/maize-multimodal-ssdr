# Limitations

Last updated: 2026-12-22

1. **No public geotagged Perambalur disease-severity images:** iNaturalist v1 and GBIF v1 return 0 maize/pest records in Perambalur (`place_id=32493`) and 0 fungal maize pathogen photos across India (only 15 Tamil Nadu / 95 iNat + 6 GBIF India *Spodoptera frugiperda* presence records, `is_severity_label=False`). App 2 therefore forecasts an atmospheric leaf-wetness proxy, not observed lesion severity.
2. **CD&S geographic and temporal scope:** All 1,077 OSF `s6ru5` / Drive `CD&S/Dataset_Severity` images (Northern Leaf Spot) come from one Purdue ACRE plot (`lat 40.472947–40.473206`, `lon -86.993142 to -86.993033`) on two dates (`2020-07-15`: `n=171`; `2020-07-19`: `n=906`). Pairing Purdue weather directly to CD&S only creates a 2-date indicator, so App 1 uses intra-leaf color traits and vision embeddings instead. Cross-site generalization needs an external benchmark such as Cornell NLB.
3. **Proportional-odds vs. unconstrained multiclass error:** On the 1,074 unique CD&S photos (nested 5-fold CV, 3 byte duplicates and 1 near-duplicate removed), shared-slope CLM leads QWK (`0.8692`) and MAE (`0.3296`) but trails unconstrained `LogisticRegression` (`NLL=0.7683`) and `CatBoost` (`Brier=0.4381`, `ECE=0.0511`) on multiclass NLL/Brier/ECE (`0.8134 / 0.4728 / 0.1140`).
4. **Frozen vision embeddings:** App 1 uses frozen `ResNet-18`, `EfficientNet-B0`, and `ViT-Tiny` features rather than end-to-end fine-tuning.
5. **Sentinel-1 Orbit-92 coverage:** Dominant `relative_orbit=92` COG reads yielded 22 dates mostly in 2021–2022 (`2024: 8` rows, `2025: 4` rows). Multi-orbit (ascending + descending) normalization is needed for denser temporal coverage, and SAR primarily reflects canopy moisture/biomass rather than atmospheric leaf-wetness proxies.
6. **Live IMD bulletin crop mismatch:** Bulletin No. `75/2026` (`18.12.2026`) covers Rice and Cattle, not maize. Operational text ingestion needs crop-entity filtering and strict `published_at_utc < observation_at_utc` cutoffs.
7. **Coarse weather grid:** NASA POWER (`0.5° x 0.625°`) and ERA5-Land (`~0.1°`) assign identical values to nearby blocks (e.g., `PBL_CTR` and `PBL_BLK_01`).
8. **Missing significance tests:** App 1 and App 2 report point estimates across folds/2025 test rows without paired bootstrap CIs or Diebold-Mariano p-values yet.
9. **Fall Armyworm confounding:** In South Indian field imagery, *Spodoptera frugiperda* chewing damage overlaps visually with foliar necrosis and needs an explicit `faw_present` flag.
10. **Synthetic stress tests and static KB:** Commit `85b5015` synthetic runs (`N=1,200`) exist only to test ONO vs. PHO mechanics. Static TNAU/CIMMYT guides and 16 treatment-heavy Europe PMC abstracts are kept KB-only to avoid label leakage.
