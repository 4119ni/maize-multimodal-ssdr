"""Download REAL Track 2 Perambalur environmental data (weather, soil, advisory text) and metadata registries.

Strictly enforces Two-Track scientific integrity:
- Every coordinate is asserted inside Perambalur district (10.90-11.50 N, 78.67-79.50 E).
- Legacy Andhra Pradesh (West Godavari, 16.75-17.02 N, 81.25-81.61 E) coordinates are quarantined.
- Uses ISRIC SoilGrids 250m WCS (EPSG:152160 / +proj=igh), NOT the paused REST API.
- Computes strictly causal weather rolling lag features ending at t-1 via .shift(1).
- Never joins Perambalur environmental data to US/lab Track 1 leaf images.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "project_config.yaml"
DATA_ROOT = PROJECT_ROOT / "Data"
RAW_DIR = DATA_ROOT / "Raw"
META_DIR = DATA_ROOT / "Metadata"
WEATHER_DIR = DATA_ROOT / "Weather"
SOIL_DIR = DATA_ROOT / "Soil"
SAT_DIR = DATA_ROOT / "satellite"
TEXT_DIR = DATA_ROOT / "text"

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_PARAMS = "T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN,WS2M"

WCS_BASE = "https://maps.isric.org/mapserv"
SOIL_PROPS = {
    "clay": ("%", 10.0),
    "silt": ("%", 10.0),
    "sand": ("%", 10.0),
    "soc": ("g/kg", 10.0),
    "phh2o": ("pH", 10.0),
    "bdod": ("g/cm3", 100.0),
    "cec": ("cmol(c)/kg", 10.0),
}
SOIL_DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]
DEPTH_WEIGHTS = {"0-5cm": 5.0 / 30.0, "5-15cm": 10.0 / 30.0, "15-30cm": 15.0 / 30.0}

IMD_GKMS_URL = (
    "https://imdagrimet.gov.in/Services/DistrictBulletin.php"
    "?state=Tamil+Nadu&district=Perambalur&language=English"
)

START_DATE = "2021-01-01"
END_DATE = "2025-12-31"


def ensure_dirs() -> None:
    for d in [RAW_DIR / "soilgrids_wcs_tiffs", META_DIR, WEATHER_DIR, SOIL_DIR, SAT_DIR, TEXT_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_verified_perambalur_grid(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    bbox = cfg["project"]["region"]["bbox"]
    grid_path = META_DIR / "perambalur_grid.csv"
    grid_df = pd.read_csv(grid_path)

    assert grid_df["latitude"].between(bbox["lat_min"], bbox["lat_max"]).all(), "Lat outside Perambalur bbox!"
    assert grid_df["longitude"].between(bbox["lon_min"], bbox["lon_max"]).all(), "Lon outside Perambalur bbox!"
    assert not (
        grid_df["latitude"].between(16.50, 17.50) & grid_df["longitude"].between(81.00, 82.00)
    ).any(), "Legacy AP coordinate leaked into Perambalur grid!"

    focus_points = grid_df[grid_df["type"].isin(["district_center", "block_focus"])].reset_index(drop=True)
    return grid_df, focus_points


def fetch_nasa_power_point(lat: float, lon: float, start_ymd: str, end_ymd: str, timeout: int = 60) -> pd.DataFrame:
    params = {
        "parameters": POWER_PARAMS,
        "community": "AG",
        "longitude": round(float(lon), 4),
        "latitude": round(float(lat), 4),
        "start": start_ymd.replace("-", ""),
        "end": end_ymd.replace("-", ""),
        "format": "JSON",
    }
    resp = requests.get(POWER_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    df = pd.DataFrame(payload["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.replace(-999, np.nan).replace(-999.0, np.nan)
    return df.reset_index()


def compute_causal_weather_features(df: pd.DataFrame, lag_windows: list[int]) -> pd.DataFrame:
    out = df.sort_values("date").copy().reset_index(drop=True)
    tmax_c = out["T2M_MAX"].clip(10.0, 30.0)
    tmin_c = out["T2M_MIN"].clip(10.0, 30.0)
    out["GDD_10"] = (((tmax_c + tmin_c) / 2.0) - 10.0).clip(lower=0.0)

    es = 0.6108 * np.exp((17.27 * out["T2M"]) / (out["T2M"] + 237.3))
    out["VPD_kPa"] = (es * (1.0 - (out["RH2M"].clip(0.0, 100.0) / 100.0))).clip(lower=0.0)
    out["diurnal_temp_range"] = (out["T2M_MAX"] - out["T2M_MIN"]).clip(lower=0.0)
    # Epidemiological proxy flags from regional_study_profile.md
    out["SDM_risk_day"] = ((out["T2M"].between(24.0, 26.0)) & (out["RH2M"] > 80.0)).astype(float)
    out["high_rh_day"] = (out["RH2M"] >= 75.0).astype(float)

    # Strictly causal rolling lags ending at t-1 (zero future leakage)
    for w in lag_windows:
        mp = max(1, w // 2)
        out[f"T2M_mean_{w}d_lag"] = out["T2M"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"T2M_MAX_mean_{w}d_lag"] = out["T2M_MAX"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"T2M_MIN_mean_{w}d_lag"] = out["T2M_MIN"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"RH2M_mean_{w}d_lag"] = out["RH2M"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"PRECTOT_sum_{w}d_lag"] = out["PRECTOTCORR"].shift(1).rolling(w, min_periods=mp).sum()
        out[f"VPD_mean_{w}d_lag"] = out["VPD_kPa"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"GDD_sum_{w}d_lag"] = out["GDD_10"].shift(1).rolling(w, min_periods=mp).sum()
        out[f"RAD_mean_{w}d_lag"] = out["ALLSKY_SFC_SW_DWN"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"WS2M_mean_{w}d_lag"] = out["WS2M"].shift(1).rolling(w, min_periods=mp).mean()
        out[f"SDM_risk_days_{w}d_lag"] = out["SDM_risk_day"].shift(1).rolling(w, min_periods=mp).sum()
        out[f"high_rh_days_{w}d_lag"] = out["high_rh_day"].shift(1).rolling(w, min_periods=mp).sum()

    # Forward 7-day target window [t, t+6] (computed strictly for supervised forecasting target only)
    rev_rh = out["high_rh_day"].iloc[::-1].rolling(7, min_periods=7).sum().iloc[::-1]
    rev_sdm = out["SDM_risk_day"].iloc[::-1].rolling(7, min_periods=7).sum().iloc[::-1]
    out["target_high_rh_days_next7d"] = rev_rh
    out["target_sdm_days_next7d"] = rev_sdm

    out["doy"] = out["date"].dt.dayofyear
    out["month"] = out["date"].dt.month
    out["year"] = out["date"].dt.year
    return out


def download_nasa_power(focus_points: pd.DataFrame, lag_windows: list[int]) -> pd.DataFrame:
    frames = []
    for _, row in focus_points.iterrows():
        df_pt = fetch_nasa_power_point(row["latitude"], row["longitude"], START_DATE, END_DATE)
        df_pt["point_id"] = row["point_id"]
        df_pt["block"] = row["block"]
        df_pt["latitude"] = row["latitude"]
        df_pt["longitude"] = row["longitude"]
        df_pt = compute_causal_weather_features(df_pt, lag_windows)
        frames.append(df_pt)
        n_miss = int(df_pt[POWER_PARAMS.split(",")].isna().sum().sum())
        print(f"[NASA POWER] {row['point_id']} ({row['block']}): {len(df_pt)} days | missing={n_miss}")
        time.sleep(0.4)

    weather_all = pd.concat(frames, ignore_index=True)
    raw_cols = ["date", "point_id", "block", "latitude", "longitude"] + POWER_PARAMS.split(",")
    weather_all[raw_cols].to_csv(WEATHER_DIR / "Perambalur_NASA_POWER_daily.csv", index=False)
    weather_all.to_csv(WEATHER_DIR / "perambalur_weather_causal_lags.csv", index=False)

    sigs = weather_all.groupby("point_id")["T2M"].mean().round(4).to_dict()
    print(f"[NASA POWER] Saved {len(weather_all)} rows | unique T2M grid sigs: {sigs}")
    return weather_all


def get_igh_transformer():
    from pyproj import Transformer

    try:
        return Transformer.from_crs("EPSG:4326", "EPSG:152160", always_xy=True)
    except Exception:
        igh_proj = "+proj=igh +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
        return Transformer.from_crs("EPSG:4326", igh_proj, always_xy=True)


def download_soilgrids_wcs(grid_df: pd.DataFrame, bbox: dict) -> pd.DataFrame:
    import rasterio

    tf = get_igh_transformer()
    xs, ys = tf.transform(
        [bbox["lon_min"], bbox["lon_max"], bbox["lon_min"], bbox["lon_max"]],
        [bbox["lat_min"], bbox["lat_min"], bbox["lat_max"], bbox["lat_max"]],
    )
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    tiff_dir = RAW_DIR / "soilgrids_wcs_tiffs"
    rows = []

    for prop, (unit, scale) in SOIL_PROPS.items():
        for depth in SOIL_DEPTHS:
            cov_id = f"{prop}_{depth}_mean"
            tif_path = tiff_dir / f"perambalur_{cov_id}.tif"
            if not tif_path.exists():
                params = [
                    ("map", f"/map/{prop}.map"),
                    ("SERVICE", "WCS"),
                    ("VERSION", "2.0.1"),
                    ("REQUEST", "GetCoverage"),
                    ("COVERAGEID", cov_id),
                    ("FORMAT", "GEOTIFF_INT16"),
                    ("SUBSET", f"X({x_min:.1f},{x_max:.1f})"),
                    ("SUBSET", f"Y({y_min:.1f},{y_max:.1f})"),
                    ("SUBSETTINGCRS", "http://www.opengis.net/def/crs/EPSG/0/152160"),
                    ("OUTPUTCRS", "http://www.opengis.net/def/crs/EPSG/0/152160"),
                ]
                for attempt in range(1, 4):
                    try:
                        r = requests.get(WCS_BASE, params=params, timeout=90)
                        r.raise_for_status()
                        if b"ExceptionReport" in r.content[:500] or len(r.content) < 500:
                            raise RuntimeError(f"WCS ExceptionReport: {r.text[:250]}")
                        tif_path.write_bytes(r.content)
                        break
                    except Exception as exc:
                        if attempt == 3:
                            print(f"[SoilGrids WARNING] Failed {cov_id}: {exc}")
                            tif_path = None
                        else:
                            time.sleep(2 * attempt)
            if tif_path is None or not tif_path.exists():
                continue

            with rasterio.open(tif_path) as src:
                nodata = src.nodata
                arr = src.read(1).astype(np.float64)
                valid_mask = np.ones_like(arr, dtype=bool)
                if nodata is not None:
                    valid_mask &= arr != nodata
                valid_mask &= arr > 0  # Exclude SoilGrids urban/water/masked zero pixels from bbox mean
                bbox_mean = float(np.mean(arr[valid_mask]) / scale) if valid_mask.any() else np.nan

                for _, prow in grid_df.iterrows():
                    px, py = tf.transform(prow["longitude"], prow["latitude"])
                    raw_val = float(list(src.sample([(px, py)]))[0][0])
                    if (nodata is not None and raw_val == nodata) or raw_val <= 0 or np.isnan(raw_val):
                        val = np.nan
                    else:
                        val = raw_val / scale
                    rows.append({
                        "point_id": prow["point_id"],
                        "type": prow["type"],
                        "block": prow["block"],
                        "latitude": prow["latitude"],
                        "longitude": prow["longitude"],
                        "property": prop,
                        "depth": depth,
                        "value": round(val, 4) if np.isfinite(val) else np.nan,
                        "bbox_mean": round(bbox_mean, 4) if np.isfinite(bbox_mean) else np.nan,
                        "unit": unit,
                        "source": "ISRIC_SoilGrids_250m_WCS",
                    })
            print(f"[SoilGrids WCS] {cov_id} -> {len(grid_df)} pts (bbox_mean={bbox_mean:.2f} {unit})")

    soil_df = pd.DataFrame(rows)
    if not soil_df.empty:
        soil_df.to_csv(SOIL_DIR / "perambalur_soilgrids_wcs_points.csv", index=False)

        # Build depth-weighted 0-30 cm wide summary table per point (filling urban/masked zero pixels with bbox_mean)
        soil_df["val_filled"] = soil_df["value"].fillna(soil_df["bbox_mean"])
        soil_df["w"] = soil_df["depth"].map(DEPTH_WEIGHTS)
        summary_rows = []
        for pid, grp in soil_df.groupby("point_id"):
            rec = {
                "point_id": pid,
                "type": grp["type"].iloc[0],
                "block": grp["block"].iloc[0],
                "latitude": grp["latitude"].iloc[0],
                "longitude": grp["longitude"].iloc[0],
                "is_bbox_mean_fallback": bool(grp["value"].isna().any()),
            }
            for prop, pgrp in grp.groupby("property"):
                w_sum = pgrp["w"].sum()
                rec[f"soil_{prop}_0_30cm"] = round(float((pgrp["val_filled"] * pgrp["w"]).sum() / w_sum), 4)
            # Check texture sum
            if all(k in rec for k in ("soil_clay_0_30cm", "soil_silt_0_30cm", "soil_sand_0_30cm")):
                rec["soil_texture_sum_pct"] = round(
                    rec["soil_clay_0_30cm"] + rec["soil_silt_0_30cm"] + rec["soil_sand_0_30cm"], 2
                )
            summary_rows.append(rec)
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(SOIL_DIR / "perambalur_soilgrids_summary.csv", index=False)
        print(f"[SoilGrids WCS] Saved summary ({len(summary_df)} pts) -> texture sums: {summary_df.get('soil_texture_sum_pct', pd.Series()).tolist()}")
    return soil_df


def download_imd_gkms_bulletin() -> dict:
    meta = {
        "source_id": "IMD_GKMS_PBL",
        "url": IMD_GKMS_URL,
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FAILED",
        "pdf_bytes": 0,
        "sha256": "",
        "text_chars": 0,
    }
    pdf_path = TEXT_DIR / "imd_gkms_perambalur_latest.pdf"
    txt_path = TEXT_DIR / "imd_gkms_perambalur_latest.txt"
    try:
        r = requests.get(IMD_GKMS_URL, timeout=30)
        r.raise_for_status()
        if r.content[:5] == b"%PDF-" and len(r.content) > 10000:
            pdf_path.write_bytes(r.content)
            meta["pdf_bytes"] = len(r.content)
            meta["sha256"] = hashlib.sha256(r.content).hexdigest()
            meta["status"] = "OK_PDF_DOWNLOADED"
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(pdf_path))
                extracted = "\n\n".join((p.extract_text() or "") for p in reader.pages)
                txt_path.write_text(extracted, encoding="utf-8")
                meta["text_chars"] = len(extracted)
                meta["pages"] = len(reader.pages)
                print(f"[IMD GKMS] Downloaded {len(r.content)} bytes ({len(reader.pages)} pages, {len(extracted)} chars)")
            except Exception as exc:
                print(f"[IMD GKMS] PDF saved; text extraction warning: {exc}")
        else:
            meta["status"] = f"NON_PDF_RESPONSE_{len(r.content)}B"
            print(f"[IMD GKMS] Non-PDF response ({len(r.content)} bytes)")
    except Exception as exc:
        meta["status"] = f"ERROR: {type(exc).__name__}"
        print(f"[IMD GKMS] Download warning: {exc}")

    # Text source manifest (strict causal rule separating pre-observation advisories from static manuals)
    manifest = pd.DataFrame([
        {
            "source_id": "IMD_GKMS_PBL",
            "name": "IMD GKMS Twice-Weekly Agromet Advisory Bulletin (Perambalur)",
            "url": IMD_GKMS_URL,
            "cadence": "twice_weekly",
            "causal_rule": "published_at_utc < observation_at_utc",
            "allowed_role": "predictive_pre_observation_text",
            "local_file": "Data/text/imd_gkms_perambalur_latest.txt" if txt_path.exists() else "",
            "fetch_status": meta["status"],
        },
        {
            "source_id": "TNAU_PEST_FORECAST",
            "name": "TNAU Monthly Pest Forecast / Surveillance Reports",
            "url": "https://agritech.tnau.ac.in/",
            "cadence": "monthly",
            "causal_rule": "published_at_utc < observation_at_utc",
            "allowed_role": "predictive_pre_observation_text",
            "local_file": "",
            "fetch_status": "INDEXED_MANUAL_CHECK",
        },
        {
            "source_id": "TNAU_CPG_STATIC",
            "name": "TNAU Crop Production Guide & Agritech Maize Disease Pages",
            "url": "https://agritech.tnau.ac.in/crop_protection/crop_prot_crop%20diseases_cereals_maize.html",
            "cadence": "static",
            "causal_rule": "KB_ONLY_DO_NOT_JOIN_BY_LABEL",
            "allowed_role": "static_knowledge_base_only",
            "local_file": "Data/text/static_kb_notes.md",
            "fetch_status": "KB_ONLY",
        },
    ])
    manifest.to_csv(TEXT_DIR / "perambalur_text_source_manifest.csv", index=False)

    (TEXT_DIR / "static_kb_notes.md").write_text(
        "# Static Maize Agronomic Knowledge Base (KB ONLY — DO NOT JOIN BY LABEL)\n\n"
        "Per `Reports/PROJECT_CHALLENGES_AND_SOLUTIONS.md` Challenge 7, static disease guides name "
        "pathogens and curative treatments directly. Attaching them to samples by disease label causes "
        "target leakage. Keep these summaries strictly for domain grounding, field protocols, and rubric design.\n\n"
        "- Region: Perambalur district, Tamil Nadu (Veppanthattai, Perambalur, Alathur blocks).\n"
        "- Primary sowing windows (TNAU): Rainfed Sep-Oct (Purattasi pattam); Irrigated Jun-Jul, Nov-Dec, Jan-Feb, Apr-May.\n"
        "- Verified hybrids: CO 6, COH(M) 6, COH(M) 8, COH(M) 11, COH(M) 12 (2025), IMH 234 (2025), NK 6240.\n"
        "- Locally documented diseases: Sorghum Downy Mildew (Peronosclerospora sorghi; 24-26 C, RH > 80%), "
        "Turcicum Leaf Blight (Exserohilum turcicum), Common Rust (Puccinia sorghi), Maydis Leaf Blight (Bipolaris maydis), "
        "Charcoal Rot (Macrophomina phaseolina), Banded Leaf & Sheath Blight (Rhizoctonia solani), Aspergillus ear rot.\n"
        "- Major foliar visual confounder: Fall Armyworm (Spodoptera frugiperda), peaking in November.\n",
        encoding="utf-8",
    )
    (TEXT_DIR / "imd_gkms_fetch_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_metadata_registries(
    grid_df: pd.DataFrame,
    focus_points: pd.DataFrame,
    weather_all: pd.DataFrame,
    soil_df: pd.DataFrame,
    lag_windows: list[int],
    imd_meta: dict,
) -> None:
    registry = pd.DataFrame([
        ("Data/Image/CD&S", "Track 1 - Severity Benchmark", "ordinal_1_to_5 (NLS 515 images only)", True, "primary_severity_benchmark", "Google Drive / arXiv:2110.12084 (raw images off GitHub)"),
        ("Data/Image/Cornell_NLB", "Track 1 - Proxy Severity Benchmark", "lesion_vector_proxy (18,222 img / 105,705 lesions)", True, "proxy_severity_benchmark", "Google Drive / BMC Res Notes 11:440"),
        ("Data/Image/PlantVillage-Dataset-master", "Track 1 - Pretrain Only", "disease_class_only (3,852 maize)", False, "classification_pretrain_only_NOT_severity", "Google Drive / arXiv:1511.08060"),
        ("Data/Image/PlantDoc-Dataset-master", "Track 1 - Field Robustness Only", "disease_class_only", False, "domain_shift_robustness_only_NOT_severity", "Google Drive / arXiv:1911.10317"),
        ("Data/Weather/Perambalur_NASA_POWER_daily.csv", "Track 2 - Perambalur Real Weather", "daily_agroclimatology (2021-2025)", False, "track2_env_baseline_and_risk_modeling", f"DOWNLOADED LOCAL ({len(weather_all)} rows)"),
        ("Data/Soil/perambalur_soilgrids_wcs_points.csv", "Track 2 - Perambalur Real Soil", "soil_properties_0_30cm_250m", False, "track2_env_baseline_and_risk_modeling", f"DOWNLOADED LOCAL ({len(soil_df)} rows)"),
        ("Data/satellite/Sentinel2_L2A", "Track 2 - Perambalur Canopy Indices", "NDVI_EVI_cloud_masked", False, "optional_gee_export_notebook02", "Requires ee.Authenticate()"),
        ("Data/Weather/ERA5_Land", "Track 2 - Perambalur Reanalysis", "hourly_reanalysis_0.1deg", False, "optional_cds_export_notebook02", "Requires ~/.cdsapirc"),
        ("Data/text/imd_gkms_perambalur_latest.txt", "Track 2 - Pre-Observation Advisory", "agromet_bulletin_text", False, "track2_pre_observation_text", imd_meta["status"]),
        ("Data/Metadata/locations.csv (legacy Drive)", "Quarantined - Wrong Region", "west_godavari_ap_16.75_17.02N", False, "QUARANTINED_DO_NOT_USE", "Decision D001"),
    ], columns=["rel_path", "track", "target_type", "is_severity_label", "allowed_use", "local_status"])
    registry.to_csv(META_DIR / "data_source_registry.csv", index=False)

    labels = pd.DataFrame([
        ("CD&S_NLS", "Northern Leaf Spot severity grades 1-5", "ordinal_1_to_5", True, "515 field images; use CumulativeLinkHead"),
        ("CD&S_NLB_GLS", "Northern Leaf Blight / Gray Leaf Spot identity", "disease_class_only", False, "Exclude from ordinal severity head"),
        ("Cornell_NLB", "Lesion line-annotation vectors", "lesion_vector_proxy", True, "105,705 annotations across 18,222 images"),
        ("PlantVillage_Maize", "4 maize disease/healthy classes", "disease_class_only", False, "Pretraining only; never fabricate severity"),
        ("PlantDoc_Maize", "Field maize disease classes", "disease_class_only", False, "Domain-shift robustness only"),
        ("Track2_HighRH_Next7d", "Days in [t, t+6] with RH2M >= 75% (m=7)", "overdispersed_count_0_to_7", False, "Real Perambalur epidemiological risk proxy (NOT observed severity)"),
        ("Track2_RiskGrade_Next7d", "Ordinalized 5-level next-7d fungal-risk grade", "ordinal_0_to_4_risk_proxy", False, "Real Perambalur weather risk proxy (NOT observed severity)"),
    ], columns=["dataset_or_target", "description", "target_type", "is_field_severity_label", "notes"])
    labels.to_csv(META_DIR / "label_dictionary.csv", index=False)

    feat_rows = [
        ("T2M", "C", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "Mean 2m air temperature"),
        ("T2M_MAX", "C", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "Daily max 2m air temperature"),
        ("T2M_MIN", "C", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "Daily min 2m air temperature"),
        ("RH2M", "%", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "Relative humidity at 2m"),
        ("PRECTOTCORR", "mm/day", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "Bias-corrected precipitation"),
        ("ALLSKY_SFC_SW_DWN", "MJ/m2/day", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "All-sky downward solar irradiance"),
        ("WS2M", "m/s", "NASA_POWER", "daily_0.5x0.625deg", "Track 2 real", "Wind speed at 2m"),
        ("GDD_10", "C-day", "Derived", "daily", "Track 2 real", "Maize GDD (base 10 C, cap 30 C)"),
        ("VPD_kPa", "kPa", "Derived", "daily", "Track 2 real", "Tetens vapor pressure deficit"),
        ("diurnal_temp_range", "C", "Derived", "daily", "Track 2 real", "T2M_MAX - T2M_MIN"),
        ("SDM_risk_day", "0/1", "Derived", "daily", "Track 2 real", "24<=T2M<=26 C and RH2M>80%"),
        ("high_rh_day", "0/1", "Derived", "daily", "Track 2 real", "RH2M >= 75% fungal-conducive humidity day"),
    ]
    for w in lag_windows:
        for nm, unit, desc in [
            (f"T2M_mean_{w}d_lag", "C", f"Causal {w}d lagged mean T2M (ending t-1)"),
            (f"RH2M_mean_{w}d_lag", "%", f"Causal {w}d lagged mean RH2M (ending t-1)"),
            (f"PRECTOT_sum_{w}d_lag", "mm", f"Causal {w}d lagged rainfall sum (ending t-1)"),
            (f"VPD_mean_{w}d_lag", "kPa", f"Causal {w}d lagged mean VPD (ending t-1)"),
            (f"GDD_sum_{w}d_lag", "C-day", f"Causal {w}d lagged cumulative GDD_10 (ending t-1)"),
            (f"RAD_mean_{w}d_lag", "MJ/m2/day", f"Causal {w}d lagged mean solar irradiance (ending t-1)"),
            (f"WS2M_mean_{w}d_lag", "m/s", f"Causal {w}d lagged mean wind speed (ending t-1)"),
            (f"SDM_risk_days_{w}d_lag", "days", f"Causal {w}d lagged count of SDM-favorable days (ending t-1)"),
            (f"high_rh_days_{w}d_lag", "days", f"Causal {w}d lagged count of RH>=75% days (ending t-1)"),
        ]:
            feat_rows.append((nm, unit, "Derived_Causal_Lag", f"rolling_{w}d_shift1", "Strictly causal (no leak)", desc))
    for prop, (unit, _) in SOIL_PROPS.items():
        feat_rows.append((f"soil_{prop}_0_30cm", unit, "ISRIC_SoilGrids_250m_WCS", "250m_depth_weighted", "Track 2 real static", f"Depth-weighted 0-30 cm mean {prop}"))
    pd.DataFrame(feat_rows, columns=["feature", "unit", "source", "resolution", "leakage_status", "description"]).to_csv(
        META_DIR / "perambalur_feature_dictionary.csv", index=False
    )

    join_log = pd.DataFrame([
        {
            "artifact": "Data/Metadata/perambalur_grid.csv",
            "rows": len(grid_df),
            "lat_range": f"{grid_df['latitude'].min():.4f}..{grid_df['latitude'].max():.4f}",
            "lon_range": f"{grid_df['longitude'].min():.4f}..{grid_df['longitude'].max():.4f}",
            "linkage_class": "Regional Contextual (Perambalur Verified)",
            "status": "APPROVED_PERAMBALUR",
            "notes": "Verified Perambalur bbox (10.90-11.50 N, 78.67-79.50 E).",
        },
        {
            "artifact": "Data/Weather/Perambalur_NASA_POWER_daily.csv",
            "rows": len(weather_all),
            "lat_range": f"{focus_points['latitude'].min():.4f}..{focus_points['latitude'].max():.4f}",
            "lon_range": f"{focus_points['longitude'].min():.4f}..{focus_points['longitude'].max():.4f}",
            "linkage_class": "Spatial-Temporal (Perambalur Blocks 2021-2025)",
            "status": "APPROVED_TRACK2_REAL",
            "notes": "NASA POWER AG community daily series; causal lags shifted by 1 day.",
        },
        {
            "artifact": "Data/Soil/perambalur_soilgrids_wcs_points.csv",
            "rows": len(soil_df),
            "lat_range": f"{grid_df['latitude'].min():.4f}..{grid_df['latitude'].max():.4f}",
            "lon_range": f"{grid_df['longitude'].min():.4f}..{grid_df['longitude'].max():.4f}",
            "linkage_class": "Spatial (Perambalur SoilGrids 250m WCS)",
            "status": "APPROVED_TRACK2_REAL" if not soil_df.empty else "PENDING_WCS",
            "notes": "ISRIC WCS 2.0.1 EPSG:152160 bypassing paused REST API.",
        },
        {
            "artifact": "Data/text/imd_gkms_perambalur_latest.txt",
            "rows": 1 if imd_meta["text_chars"] > 0 else 0,
            "lat_range": "district-level",
            "lon_range": "district-level",
            "linkage_class": "Regional Contextual (Time-Stamped Advisory)",
            "status": imd_meta["status"],
            "notes": "Live IMD GKMS Perambalur bulletin; causal rule published_at < observation_at.",
        },
        {
            "artifact": "Legacy_Drive: Data/Metadata/locations.csv & Data/satellite/locations.csv",
            "rows": -1,
            "lat_range": "16.7500..17.0200",
            "lon_range": "81.2500..81.6100",
            "linkage_class": "Unlinked (Wrong State - West Godavari AP)",
            "status": "QUARANTINED_WRONG_REGION",
            "notes": "Blocked per Decision D001; never used in Perambalur pipeline.",
        },
        {
            "artifact": "Track1_Images <-> Track2_Perambalur_Weather_Soil_Satellite",
            "rows": 0,
            "lat_range": "US/Lab vs 10.90..11.50",
            "lon_range": "US/Lab vs 78.67..79.50",
            "linkage_class": "Unlinked",
            "status": "FORBIDDEN_JOIN",
            "notes": "Decision D002 Two-Track Protocol: never join unrelated continents/observations.",
        },
    ])
    join_log.to_csv(META_DIR / "geospatial_join_log.csv", index=False)
    print("[METADATA] Wrote registry, label dictionary, feature dictionary, and geospatial join log.")


def main() -> None:
    ensure_dirs()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    lag_windows = cfg.get("training", {}).get("weather_lag_windows_days", [7, 14, 30])
    bbox = cfg["project"]["region"]["bbox"]

    grid_df, focus_points = load_verified_perambalur_grid(cfg)
    cached_lags = WEATHER_DIR / "perambalur_weather_causal_lags.csv"
    if cached_lags.exists() and (WEATHER_DIR / "Perambalur_NASA_POWER_daily.csv").exists():
        weather_all = pd.read_csv(cached_lags)
        print(f"[NASA POWER] Using cached real download ({len(weather_all)} rows)")
    else:
        weather_all = download_nasa_power(focus_points, lag_windows)
    soil_df = download_soilgrids_wcs(grid_df, bbox)
    cached_meta = TEXT_DIR / "imd_gkms_fetch_meta.json"
    if cached_meta.exists() and (TEXT_DIR / "imd_gkms_perambalur_latest.txt").exists():
        imd_meta = json.loads(cached_meta.read_text(encoding="utf-8"))
        print(f"[IMD GKMS] Using cached real bulletin ({imd_meta['status']}, {imd_meta['text_chars']} chars)")
    else:
        imd_meta = download_imd_gkms_bulletin()
    write_metadata_registries(grid_df, focus_points, weather_all, soil_df, lag_windows, imd_meta)
    print("DONE: Track 2 Perambalur real data download complete.")


if __name__ == "__main__":
    main()
