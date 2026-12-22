"""Fetch REAL India (Perambalur) multi-API environmental, satellite, and published article datasets.

Zero fake data, zero API keys required:
1. Open-Meteo ERA5-Land Historical API (2021-2025, 4 Perambalur blocks):
   temperature, dew point, RH, rain, rain hours, ET0, cloud cover, VPD max,
   and root-zone soil moisture (0-7 cm, 7-28 cm) -> causal .shift(1) lags.
2. Microsoft Planetary Computer STAC (Sentinel-2 L2A catalog over Perambalur 2021-2025):
   real scene metadata (acquisition timestamp, cloud cover, tile, solar zenith,
   asset URLs) + real NDVI/EVI pixel extraction for sample clear scenes via COG range read!
3. NASA POWER Satellite Surface & Soil-Wetness indicators (GWETTOP, GWETROOT, CLOUD_AMT,
   ALLSKY_SFC_PAR_TOT) across 2021-2025.
4. Europe PMC Open-Access REST API: real published peer-reviewed articles on Indian /
   Tamil Nadu maize diseases (Downy Mildew, Turcicum/Northern Leaf Blight, Maydis/Southern
   Leaf Blight, Common Rust, Fall Armyworm) stored with real DOIs, journals, years,
   authors, PMCIDs, and full abstracts in Data/text/real_articles/.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Data"
META_DIR = DATA_ROOT / "Metadata"
WEATHER_DIR = DATA_ROOT / "Weather"
SAT_DIR = DATA_ROOT / "satellite"
TEXT_DIR = DATA_ROOT / "text"
ARTICLES_DIR = TEXT_DIR / "real_articles"

for d in [WEATHER_DIR, SAT_DIR, ARTICLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

START_DATE = "2021-01-01"
END_DATE = "2025-12-31"
PBL_BBOX = [78.67, 10.90, 79.50, 11.50]  # [lon_min, lat_min, lon_max, lat_max]


def load_focus_points() -> pd.DataFrame:
    df = pd.read_csv(META_DIR / "perambalur_grid.csv")
    assert df["latitude"].between(10.90, 11.50).all()
    assert df["longitude"].between(78.67, 79.50).all()
    return df[df["type"].isin(["district_center", "block_focus"])].reset_index(drop=True)


def fetch_openmeteo_era5(focus: pd.DataFrame) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    daily_vars = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "dew_point_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "precipitation_hours",
        "et0_fao_evapotranspiration",
        "cloud_cover_mean",
        "soil_moisture_0_to_7cm_mean",
        "soil_moisture_7_to_28cm_mean",
        "vapour_pressure_deficit_max",
        "shortwave_radiation_sum",
        "wind_speed_10m_mean",
    ]
    frames = []
    for _, row in focus.iterrows():
        params = {
            "latitude": round(float(row["latitude"]), 4),
            "longitude": round(float(row["longitude"]), 4),
            "start_date": START_DATE,
            "end_date": END_DATE,
            "daily": ",".join(daily_vars),
            "timezone": "Asia/Kolkata",
        }
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        payload = r.json()
        df = pd.DataFrame(payload["daily"])
        df = df.rename(columns={"time": "date"})
        df["date"] = pd.to_datetime(df["date"])
        df["point_id"] = row["point_id"]
        df["block"] = row["block"]
        df["latitude"] = row["latitude"]
        df["longitude"] = row["longitude"]
        df["era5_grid_lat"] = payload.get("latitude")
        df["era5_grid_lon"] = payload.get("longitude")
        df["era5_elev_m"] = payload.get("elevation")

        # Dew-point depression (T - Tdew <= 3 C strongly favors nocturnal leaf wetness / dew)
        df["dew_point_depression"] = df["temperature_2m_mean"] - df["dew_point_2m_mean"]
        df["leaf_wetness_proxy_day"] = (
            (df["dew_point_depression"] <= 4.0)
            | (df["relative_humidity_2m_mean"] >= 80.0)
            | (df["precipitation_hours"] >= 3.0)
        ).astype(float)
        # Water balance proxy
        df["water_balance_mm"] = df["precipitation_sum"] - df["et0_fao_evapotranspiration"]

        # Strictly causal lags ending at t-1 via shift(1)
        df = df.sort_values("date").reset_index(drop=True)
        for w in [7, 14, 30]:
            mp = max(1, w // 2)
            df[f"era5_tmean_{w}d_lag"] = df["temperature_2m_mean"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_rh_{w}d_lag"] = df["relative_humidity_2m_mean"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_dpd_{w}d_lag"] = df["dew_point_depression"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_rain_sum_{w}d_lag"] = df["precipitation_sum"].shift(1).rolling(w, min_periods=mp).sum()
            df[f"era5_rain_hrs_{w}d_lag"] = df["precipitation_hours"].shift(1).rolling(w, min_periods=mp).sum()
            df[f"era5_et0_sum_{w}d_lag"] = df["et0_fao_evapotranspiration"].shift(1).rolling(w, min_periods=mp).sum()
            df[f"era5_cloud_{w}d_lag"] = df["cloud_cover_mean"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_sm0_7_{w}d_lag"] = df["soil_moisture_0_to_7cm_mean"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_sm7_28_{w}d_lag"] = df["soil_moisture_7_to_28cm_mean"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_vpdmax_{w}d_lag"] = df["vapour_pressure_deficit_max"].shift(1).rolling(w, min_periods=mp).mean()
            df[f"era5_wet_days_{w}d_lag"] = df["leaf_wetness_proxy_day"].shift(1).rolling(w, min_periods=mp).sum()

        # Forward 7-day real physical leaf-wetness/fungal-conducive count target [t, t+6]
        df["target_leaf_wet_days_next7d"] = (
            df["leaf_wetness_proxy_day"].iloc[::-1].rolling(7, min_periods=7).sum().iloc[::-1]
        )
        df["doy"] = df["date"].dt.dayofyear
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
        frames.append(df)
        print(
            f"[Open-Meteo ERA5-Land] {row['point_id']} ({row['block']}): {len(df)} days "
            f"| grid=({payload.get('latitude'):.3f},{payload.get('longitude'):.3f}) "
            f"| missing={int(df[daily_vars].isna().sum().sum())}"
        )
        time.sleep(0.5)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(WEATHER_DIR / "perambalur_era5_openmeteo_daily.csv", index=False)
    print(f"[Open-Meteo ERA5-Land] Saved {len(out)} rows -> Data/Weather/perambalur_era5_openmeteo_daily.csv")
    return out


def fetch_nasa_power_satellite_soil(focus: pd.DataFrame) -> pd.DataFrame:
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params_str = "GWETTOP,GWETROOT,CLOUD_AMT,ALLSKY_SFC_PAR_TOT"
    frames = []
    for _, row in focus.iterrows():
        params = {
            "parameters": params_str,
            "community": "AG",
            "longitude": round(float(row["longitude"]), 4),
            "latitude": round(float(row["latitude"]), 4),
            "start": START_DATE.replace("-", ""),
            "end": END_DATE.replace("-", ""),
            "format": "JSON",
        }
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        df = pd.DataFrame(r.json()["properties"]["parameter"])
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df.index.name = "date"
        df = df.replace(-999, np.nan).replace(-999.0, np.nan).reset_index()
        df["point_id"] = row["point_id"]
        df["block"] = row["block"]
        frames.append(df)
        print(f"[NASA POWER Sat/SoilWet] {row['point_id']}: {len(df)} days | missing={int(df[params_str.split(',')].isna().sum().sum())}")
        time.sleep(0.4)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(SAT_DIR / "perambalur_nasa_power_soilwet_cloud.csv", index=False)
    return out


def fetch_sentinel2_stac_and_ndvi(focus: pd.DataFrame) -> pd.DataFrame:
    """Query Microsoft Planetary Computer STAC for real Sentinel-2 L2A scenes over Perambalur."""
    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    all_rows = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        body = {
            "collections": ["sentinel-2-l2a"],
            "bbox": PBL_BBOX,
            "datetime": f"{yr}-01-01T00:00:00Z/{yr}-12-31T23:59:59Z",
            "limit": 200,
        }
        try:
            r = requests.post(stac_url, json=body, timeout=45)
            r.raise_for_status()
            feats = r.json().get("features", [])
            for ft in feats:
                props = ft.get("properties", {})
                all_rows.append({
                    "scene_id": ft.get("id", ""),
                    "datetime_utc": props.get("datetime", ""),
                    "date": str(props.get("datetime", ""))[:10],
                    "year": yr,
                    "mgrs_tile": props.get("s2:mgrs_tile", ""),
                    "cloud_cover_pct": props.get("eo:cloud_cover", np.nan),
                    "veg_pct": props.get("s2:vegetation_percentage", np.nan),
                    "not_veg_pct": props.get("s2:not_vegetated_percentage", np.nan),
                    "high_proba_clouds_pct": props.get("s2:high_proba_clouds_percentage", np.nan),
                    "nodata_pct": props.get("s2:nodata_pixel_percentage", np.nan),
                    "mean_solar_zenith": props.get("s2:mean_solar_zenith", np.nan),
                })
            print(f"[Sentinel-2 STAC] {yr}: {len(feats)} scenes over Perambalur bbox")
        except Exception as exc:
            print(f"[Sentinel-2 STAC WARNING] {yr}: {exc}")

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values("datetime_utc").drop_duplicates("scene_id").reset_index(drop=True)
        df.to_csv(SAT_DIR / "perambalur_sentinel2_stac_scenes.csv", index=False)
        # Also sample real 10m NDVI & EVI for Perambalur focus points on 1 clear scene per season (if SAS signing works)
        try:
            import rasterio
            from pyproj import Transformer

            clear = df[(df["cloud_cover_pct"] < 15) & (df["nodata_pct"] < 30)].copy()
            clear["month"] = pd.to_datetime(clear["date"]).dt.month
            # Pick up to 12 clear monthly scenes spanning 2024-2025
            sub = clear[clear["year"].isin([2024, 2025])].groupby(["year", "month"]).first().reset_index().head(12)
            ndvi_rows = []
            for _, srow in sub.iterrows():
                sid = srow["scene_id"]
                item = requests.get(f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/{sid}", timeout=20).json()
                sign_r = requests.get(
                    "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
                    params={"href": item["assets"]["B04"]["href"]},
                    timeout=20,
                )
                if sign_r.status_code != 200:
                    continue
                b04_url = sign_r.json()["href"]
                b08_url = requests.get(
                    "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
                    params={"href": item["assets"]["B08"]["href"]},
                    timeout=20,
                ).json()["href"]
                b02_url = requests.get(
                    "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
                    params={"href": item["assets"]["B02"]["href"]},
                    timeout=20,
                ).json()["href"]
                scl_url = requests.get(
                    "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
                    params={"href": item["assets"]["SCL"]["href"]},
                    timeout=20,
                ).json()["href"]

                with rasterio.open(b04_url) as r4, rasterio.open(b08_url) as r8, rasterio.open(b02_url) as r2, rasterio.open(scl_url) as rscl:
                    tf = Transformer.from_crs("EPSG:4326", r4.crs, always_xy=True)
                    tf_scl = Transformer.from_crs("EPSG:4326", rscl.crs, always_xy=True)
                    for _, prow in focus.iterrows():
                        x, y = tf.transform(prow["longitude"], prow["latitude"])
                        if not (r4.bounds.left <= x <= r4.bounds.right and r4.bounds.bottom <= y <= r4.bounds.top):
                            continue
                        xs, ys = tf_scl.transform(prow["longitude"], prow["latitude"])
                        scl_val = int(list(rscl.sample([(xs, ys)]))[0][0])
                        # Read 5x5 pixel window (50m x 50m patch) around block coordinate for noise reduction
                        row_i, col_i = r4.index(x, y)
                        win = rasterio.windows.Window(max(0, col_i - 2), max(0, row_i - 2), 5, 5)
                        red = r4.read(1, window=win).astype(float) * 0.0001
                        nir = r8.read(1, window=win).astype(float) * 0.0001
                        blue = r2.read(1, window=win).astype(float) * 0.0001
                        valid = (red > 0) & (nir > 0)
                        if not valid.any():
                            continue
                        ndvi = (nir[valid] - red[valid]) / (nir[valid] + red[valid] + 1e-6)
                        evi = 2.5 * (nir[valid] - red[valid]) / (nir[valid] + 6.0 * red[valid] - 7.5 * blue[valid] + 1.0 + 1e-6)
                        ndvi_rows.append({
                            "scene_id": sid,
                            "date": srow["date"],
                            "point_id": prow["point_id"],
                            "block": prow["block"],
                            "cloud_cover_pct": srow["cloud_cover_pct"],
                            "scl_center": scl_val,
                            "is_clear_land": scl_val in (4, 5, 6, 7),
                            "ndvi_50m_mean": round(float(np.clip(ndvi.mean(), -1.0, 1.0)), 4),
                            "evi_50m_mean": round(float(np.clip(evi.mean(), -1.0, 1.0)), 4),
                            "source": "Sentinel2_L2A_PlanetaryComputer_COG",
                        })
                print(f"[Sentinel-2 NDVI] Sampled {sid} ({srow['date']}, cloud={srow['cloud_cover_pct']:.1f}%)")
            if ndvi_rows:
                ndf = pd.DataFrame(ndvi_rows)
                ndf.to_csv(SAT_DIR / "perambalur_sentinel2_ndvi_evi_samples.csv", index=False)
                print(f"[Sentinel-2 NDVI] Saved {len(ndf)} real 10m-COG pixel-patch samples!")
        except Exception as exc:
            print(f"[Sentinel-2 NDVI WARNING] Sample COG read skipped: {exc}")
    return df


def fetch_europepmc_india_maize_articles(max_articles: int = 60) -> pd.DataFrame:
    """Fetch REAL peer-reviewed published articles on Indian/Tamil Nadu maize diseases from Europe PMC."""
    queries = [
        ("SDM_downy_mildew", '(maize OR corn) ("downy mildew" OR "Peronosclerospora sorghi") AND (India OR "Tamil Nadu")'),
        ("TLB_northern_blight", '(maize OR corn) ("northern leaf blight" OR "turcicum" OR "Exserohilum turcicum") AND India'),
        ("MLB_southern_blight", '(maize OR corn) ("maydis leaf blight" OR "southern corn leaf blight" OR "Bipolaris maydis") AND India'),
        ("common_rust_and_blsb", '(maize OR corn) ("common rust" OR "Puccinia sorghi" OR "banded leaf and sheath blight" OR "Rhizoctonia solani") AND India'),
        ("fall_armyworm_india", '(maize OR corn) ("fall armyworm" OR "Spodoptera frugiperda") AND ("Tamil Nadu" OR "South India" OR Perambalur)'),
    ]
    seen_ids = set()
    rows = []
    per_q = max(1, max_articles // len(queries))
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    for topic, q in queries:
        r = requests.get(
            url,
            params={"query": q, "format": "json", "pageSize": per_q + 5, "resultType": "core", "sort": "CITED desc"},
            timeout=30,
        )
        r.raise_for_status()
        results = r.json().get("resultList", {}).get("result", [])
        kept = 0
        for rec in results:
            pid = rec.get("id") or rec.get("pmid") or rec.get("doi")
            abstract = (rec.get("abstractText") or "").strip()
            title = (rec.get("title") or "").strip()
            if not pid or pid in seen_ids or len(abstract) < 120:
                continue
            seen_ids.add(pid)
            clean_abs = re.sub(r"<[^>]+>", " ", abstract)
            clean_abs = re.sub(r"\s+", " ", clean_abs).strip()
            row = {
                "article_id": str(pid),
                "topic_query": topic,
                "title": title,
                "authors": rec.get("authorString", ""),
                "journal": (rec.get("journalInfo", {}).get("journal", {}).get("title") or rec.get("journalTitle") or ""),
                "pub_year": rec.get("pubYear", ""),
                "pub_date": rec.get("firstPublicationDate", ""),
                "doi": rec.get("doi", ""),
                "pmid": rec.get("pmid", ""),
                "pmcid": rec.get("pmcid", ""),
                "is_open_access": rec.get("isOpenAccess", ""),
                "cited_by_count": rec.get("citedByCount", 0),
                "abstract": clean_abs,
                "source_api": "EuropePMC_REST_v6.9",
                "leakage_role": "KB_AND_NLP_INDEX_ONLY_DO_NOT_JOIN_BY_LABEL",
            }
            rows.append(row)
            # Save individual real article text file for transparent inspection
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(pid))[:40]
            (ARTICLES_DIR / f"{topic}__{safe_id}.txt").write_text(
                f"TITLE: {title}\nAUTHORS: {row['authors']}\nJOURNAL: {row['journal']} ({row['pub_year']})\n"
                f"DOI: {row['doi']}\nPMCID: {row['pmcid']}\nTOPIC: {topic}\nOPEN_ACCESS: {row['is_open_access']}\n"
                f"SOURCE: Europe PMC REST API (fetched {datetime.now(timezone.utc).date()})\n\n"
                f"ABSTRACT:\n{clean_abs}\n",
                encoding="utf-8",
            )
            kept += 1
            if kept >= per_q:
                break
        print(f"[Europe PMC] {topic}: saved {kept} real peer-reviewed articles")
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    df.to_csv(TEXT_DIR / "india_maize_published_articles.csv", index=False)
    print(f"[Europe PMC] Total real published articles saved: {len(df)} -> Data/text/india_maize_published_articles.csv")
    return df


def main() -> None:
    focus = load_focus_points()
    fetch_openmeteo_era5(focus)
    fetch_nasa_power_satellite_soil(focus)
    fetch_sentinel2_stac_and_ndvi(focus)
    fetch_europepmc_india_maize_articles(max_articles=60)
    print("DONE: All real ERA5/Open-Meteo, satellite/Sentinel-2, and published article datasets downloaded.")


if __name__ == "__main__":
    main()
