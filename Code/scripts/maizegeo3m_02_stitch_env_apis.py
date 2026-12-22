"""MaizeGeo3M Stage 2: Stitch causal weather, soil, and Sentinel-2 metadata onto exact (lat, lon, observed_on).

Sources (no auth required):
  - NASA POWER AG API: [obs - 30d, obs - 1d] daily weather + GWETTOP/GWETROOT/CLOUD_AMT
  - Open-Meteo ERA5-Land Archive API: [obs - 30d, obs - 1d] dew point, rain hrs, ET0, soil moisture, VPD max
  - ISRIC SoilGrids 250 m WCS 2.0.1 (Interrupted Goode Homolosine): 5-15 cm topsoil (7 properties)
  - Microsoft Planetary Computer STAC Sentinel-2 L2A: [obs - 60d, obs - 1d] scene & cloud availability

Hard assertions enforce max_weather_date < observed_on and latest_s2_date < observed_on.
Disk caches live under gitignored Data/Raw/MaizeGeo3M/cache_*.
"""

from __future__ import annotations

import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Data" / "MaizeGeo3M"
CACHE = ROOT / "Data" / "Raw" / "MaizeGeo3M"
C_POWER = CACHE / "cache_power"
C_ERA5 = CACHE / "cache_era5"
C_SOIL = CACHE / "cache_soil"
C_S2 = CACHE / "cache_s2"
for d in [C_POWER, C_ERA5, C_SOIL, C_S2]:
    d.mkdir(parents=True, exist_ok=True)

IN_CSV = BASE / "maizegeo3m_images_manifest.csv"
OUT_CSV = BASE / "maizegeo3m_env_stitched.csv"

POWER_PARAMS = "T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,WS2M,ALLSKY_SFC_SW_DWN,GWETTOP,GWETROOT,CLOUD_AMT"
SOIL_PROPS = {
    "clay": 10.0, "silt": 10.0, "sand": 10.0,
    "soc": 10.0, "phh2o": 10.0, "bdod": 100.0, "cec": 10.0,
}
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

# Read exact Interrupted Goode Homolosine CRS from existing verified Perambalur GeoTIFF
with rasterio.open(ROOT / "Data" / "Soil" / "tiffs" / "perambalur_clay_0-5cm_mean.tif") as _ds:
    IGH_CRS = _ds.crs
_TO_IGH = Transformer.from_crs("EPSG:4326", IGH_CRS, always_xy=True)


def _vpd_kpa(t_c: float, rh_pct: float) -> float:
    es = 0.6108 * math.exp((17.27 * t_c) / (t_c + 237.3))
    return max(0.0, es * (1.0 - max(0.0, min(100.0, rh_pct)) / 100.0))


def _clean_power_val(v) -> float:
    if v is None:
        return np.nan
    fv = float(v)
    return np.nan if fv <= -900.0 else fv


def fetch_power_for_row(lat: float, lon: float, obs_str: str) -> dict:
    obs_d = date.fromisoformat(obs_str)
    end_d = obs_d - timedelta(days=1)
    start_d = obs_d - timedelta(days=30)
    key = f"{round(lat, 2):.2f}_{round(lon, 2):.2f}_{obs_str}"
    cp = C_POWER / f"{key}.json"
    if cp.exists():
        js = json.loads(cp.read_text(encoding="utf-8"))
    else:
        url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        params = {
            "parameters": POWER_PARAMS, "community": "AG",
            "longitude": round(lon, 4), "latitude": round(lat, 4),
            "start": start_d.strftime("%Y%m%d"), "end": end_d.strftime("%Y%m%d"),
            "format": "JSON",
        }
        js = {}
        for a in range(4):
            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code == 429:
                    time.sleep(2.0 * (a + 1))
                    continue
                r.raise_for_status()
                js = r.json()
                cp.write_text(json.dumps(js), encoding="utf-8")
                break
            except Exception:
                time.sleep(1.2 * (a + 1))
        if not js:
            return {"power_ok": False, "power_max_date": ""}

    param = js.get("properties", {}).get("parameter", {})
    t2m = param.get("T2M", {})
    dates = sorted(t2m.keys())
    if not dates:
        return {"power_ok": False, "power_max_date": ""}
    max_dt = f"{dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:8]}"
    assert max_dt < obs_str, f"Causal violation NASA POWER: {max_dt} >= {obs_str}"

    def arr(p, n=30):
        vals = [_clean_power_val(param.get(p, {}).get(dt)) for dt in dates[-n:]]
        return np.array(vals, dtype=np.float64)

    def smean(a):
        return round(float(np.nanmean(a)), 4) if np.isfinite(a).any() else np.nan

    def ssum(a):
        return round(float(np.nansum(a)), 4) if np.isfinite(a).any() else np.nan

    t7, rh7 = arr("T2M", 7), arr("RH2M", 7)
    t14, rh14 = arr("T2M", 14), arr("RH2M", 14)
    vpd7 = np.array([_vpd_kpa(t, h) if np.isfinite(t) and np.isfinite(h) else np.nan for t, h in zip(t7, rh7)])
    sdm14 = float(np.nansum((t14 >= 20.0) & (t14 <= 28.0) & (rh14 >= 80.0)))
    return {
        "power_ok": True,
        "power_max_date": max_dt,
        "p_t2m_7d": smean(t7),
        "p_t2m_14d": smean(t14),
        "p_t2m_30d": smean(arr("T2M", 30)),
        "p_rh_7d": smean(rh7),
        "p_rh_14d": smean(rh14),
        "p_rh_30d": smean(arr("RH2M", 30)),
        "p_rain_7d": ssum(arr("PRECTOTCORR", 7)),
        "p_rain_14d": ssum(arr("PRECTOTCORR", 14)),
        "p_rain_30d": ssum(arr("PRECTOTCORR", 30)),
        "p_ws2m_7d": smean(arr("WS2M", 7)),
        "p_rad_7d": smean(arr("ALLSKY_SFC_SW_DWN", 7)),
        "p_vpd_7d": smean(vpd7),
        "p_gwettop_7d": smean(arr("GWETTOP", 7)),
        "p_gwetroot_30d": smean(arr("GWETROOT", 30)),
        "p_cloud_7d": smean(arr("CLOUD_AMT", 7)),
        "p_fungal_days_14d": sdm14,
    }


def fetch_era5_for_row(lat: float, lon: float, obs_str: str) -> dict:
    obs_d = date.fromisoformat(obs_str)
    end_d = obs_d - timedelta(days=1)
    start_d = obs_d - timedelta(days=30)
    key = f"{round(lat, 2):.2f}_{round(lon, 2):.2f}_{obs_str}"
    cp = C_ERA5 / f"{key}.json"
    if cp.exists():
        js = json.loads(cp.read_text(encoding="utf-8"))
    else:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": round(lat, 4), "longitude": round(lon, 4),
            "start_date": start_d.isoformat(), "end_date": end_d.isoformat(),
            "daily": ",".join([
                "temperature_2m_mean", "dew_point_2m_mean", "relative_humidity_2m_mean",
                "precipitation_sum", "precipitation_hours", "et0_fao_evapotranspiration",
                "cloud_cover_mean", "soil_moisture_0_to_7cm_mean", "vapour_pressure_deficit_max",
            ]),
            "timezone": "UTC",
        }
        js = {}
        for a in range(5):
            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code == 429:
                    time.sleep(3.0 * (a + 1))
                    continue
                r.raise_for_status()
                js = r.json()
                cp.write_text(json.dumps(js), encoding="utf-8")
                break
            except Exception:
                time.sleep(1.5 * (a + 1))
        if not js:
            return {"era5_ok": False, "era5_max_date": ""}

    d = js.get("daily", {})
    times = d.get("time", [])
    if not times:
        return {"era5_ok": False, "era5_max_date": ""}
    max_dt = str(times[-1])[:10]
    assert max_dt < obs_str, f"Causal violation ERA5: {max_dt} >= {obs_str}"

    def arr(k, n=30):
        vals = d.get(k, [])[-n:]
        return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

    def smean(a):
        return round(float(np.nanmean(a)), 4) if np.isfinite(a).any() else np.nan

    def ssum(a):
        return round(float(np.nansum(a)), 4) if np.isfinite(a).any() else np.nan

    t14 = arr("temperature_2m_mean", 14)
    dp14 = arr("dew_point_2m_mean", 14)
    rh14 = arr("relative_humidity_2m_mean", 14)
    rh_hrs14 = arr("precipitation_hours", 14)
    dpd14 = t14 - dp14
    lw14 = float(np.nansum((dpd14 <= 4.0) | (rh14 >= 80.0) | (rh_hrs14 >= 3.0)))
    return {
        "era5_ok": True,
        "era5_max_date": max_dt,
        "e_dpd_7d": smean(dpd14[-7:]),
        "e_dpd_14d": smean(dpd14),
        "e_rain_hrs_7d": ssum(rh_hrs14[-7:]),
        "e_et0_sum_7d": ssum(arr("et0_fao_evapotranspiration", 7)),
        "e_cloud_7d": smean(arr("cloud_cover_mean", 7)),
        "e_sm0_7_7d": smean(arr("soil_moisture_0_to_7cm_mean", 7)),
        "e_sm0_7_30d": smean(arr("soil_moisture_0_to_7cm_mean", 30)),
        "e_vpdmax_7d": smean(arr("vapour_pressure_deficit_max", 7)),
        "e_leaf_wet_days_14d": lw14,
    }


def fetch_soil_for_point(lat: float, lon: float) -> dict:
    # Cache at ~0.02 deg (~2 km) to avoid duplicate WCS fetches inside same farm/town
    key = f"{round(lat / 0.02) * 0.02:.2f}_{round(lon / 0.02) * 0.02:.2f}"
    cp = C_SOIL / f"{key}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))

    x, y = _TO_IGH.transform(lon, lat)
    out = {"soil_ok": True, "soil_missing_props": 0}
    for prop, scale in SOIL_PROPS.items():
        url = f"https://maps.isric.org/mapserv?map=/map/{prop}.map"
        params = {
            "SERVICE": "WCS", "VERSION": "2.0.1", "REQUEST": "GetCoverage",
            "COVERAGEID": f"{prop}_5-15cm_mean", "FORMAT": "GEOTIFF_INT16",
            "SUBSET": [f"X({x - 500:.0f},{x + 500:.0f})", f"Y({y - 500:.0f},{y + 500:.0f})"],
        }
        val = np.nan
        for a in range(3):
            try:
                r = requests.get(url, params=params, timeout=25)
                if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                    with rasterio.open(io.BytesIO(r.content)) as ds:
                        arr = ds.read(1)
                    valid = arr[arr > 0]
                    if valid.size:
                        val = round(float(valid.mean()) / scale, 4)
                    break
            except Exception:
                time.sleep(1.0 * (a + 1))
        if not np.isfinite(val):
            out["soil_missing_props"] += 1
            out[f"soil_{prop}_5_15cm"] = None
        else:
            out[f"soil_{prop}_5_15cm"] = val
    out["soil_ok"] = out["soil_missing_props"] == 0
    cp.write_text(json.dumps(out), encoding="utf-8")
    return out


def fetch_s2_meta_for_row(lat: float, lon: float, obs_str: str) -> dict:
    obs_d = date.fromisoformat(obs_str)
    end_d = obs_d - timedelta(days=1)
    start_d = obs_d - timedelta(days=60)
    key = f"{round(lat, 2):.2f}_{round(lon, 2):.2f}_{obs_str}"
    cp = C_S2 / f"{key}.json"
    if cp.exists():
        js = json.loads(cp.read_text(encoding="utf-8"))
    else:
        body = {
            "collections": ["sentinel-2-l2a"],
            "bbox": [round(lon - 0.01, 4), round(lat - 0.01, 4), round(lon + 0.01, 4), round(lat + 0.01, 4)],
            "datetime": f"{start_d.isoformat()}T00:00:00Z/{end_d.isoformat()}T23:59:59Z",
            "limit": 30,
        }
        js = {}
        for a in range(3):
            try:
                r = requests.post(STAC_URL, json=body, timeout=25)
                if r.status_code == 429:
                    time.sleep(2.0 * (a + 1))
                    continue
                r.raise_for_status()
                js = r.json()
                cp.write_text(json.dumps(js), encoding="utf-8")
                break
            except Exception:
                time.sleep(1.0 * (a + 1))
        if not js:
            return {"s2_ok": False, "s2_scenes_60d": 0}

    feats = js.get("features", [])
    if not feats:
        return {"s2_ok": True, "s2_scenes_60d": 0, "s2_clear_lt20_60d": 0, "s2_cloud_mean_60d": np.nan, "s2_latest_date": "", "s2_days_before_obs": np.nan}
    dates_clouds = []
    for ft in feats:
        p = ft.get("properties", {})
        dt = str(p.get("datetime", ""))[:10]
        cc = p.get("eo:cloud_cover", np.nan)
        if dt:
            assert dt < obs_str, f"Causal violation Sentinel-2: {dt} >= {obs_str}"
            dates_clouds.append((dt, float(cc) if cc is not None else np.nan))
    dates_clouds.sort()
    latest_dt, latest_cc = dates_clouds[-1]
    clouds = np.array([c for _, c in dates_clouds], dtype=np.float64)
    return {
        "s2_ok": True,
        "s2_scenes_60d": len(dates_clouds),
        "s2_clear_lt20_60d": int(np.nansum(clouds < 20.0)),
        "s2_cloud_mean_60d": round(float(np.nanmean(clouds)), 2) if np.isfinite(clouds).any() else np.nan,
        "s2_latest_date": latest_dt,
        "s2_latest_cloud_pct": round(float(latest_cc), 2) if np.isfinite(latest_cc) else np.nan,
        "s2_days_before_obs": int((obs_d - date.fromisoformat(latest_dt)).days),
    }


def _stitch_group(args) -> list[dict]:
    sid, lat, lon, obs_str, fetch_soil = args
    p = fetch_power_for_row(lat, lon, obs_str)
    e = fetch_era5_for_row(lat, lon, obs_str)
    s2 = fetch_s2_meta_for_row(lat, lon, obs_str)
    so = fetch_soil_for_point(lat, lon) if fetch_soil else {}
    return [{"sample_id": sid, **p, **e, **s2, **so}]


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(IN_CSV)
    print(f"Stitching exact causal env APIs for {len(df)} MaizeGeo3M records...")

    # Phase A: NASA POWER + ERA5 + S2 (fast, cached per 0.01 deg x date)
    tasks_met = [(r["sample_id"], float(r["lat"]), float(r["lon"]), str(r["observed_on"]), False) for _, r in df.iterrows()]
    met_rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_stitch_group, t) for t in tasks_met]
        for i, fut in enumerate(as_completed(futs), 1):
            met_rows.extend(fut.result())
            if i % 50 == 0 or i == len(futs):
                print(f"  POWER+ERA5+S2: {i}/{len(futs)} ({time.time()-t0:.1f}s)")
    met_df = pd.DataFrame(met_rows)

    # Phase B: SoilGrids 250 m WCS 5-15 cm (deduped by ~0.02 deg cell)
    uniq_soil = df[["lat", "lon"]].copy()
    uniq_soil["skey"] = [f"{round(la / 0.02) * 0.02:.2f}_{round(lo / 0.02) * 0.02:.2f}" for la, lo in zip(uniq_soil["lat"], uniq_soil["lon"])]
    uniq_cells = uniq_soil.drop_duplicates("skey")
    print(f"Fetching SoilGrids 5-15 cm WCS for {len(uniq_cells)} unique ~2 km cells...")
    soil_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_soil_for_point, float(r["lat"]), float(r["lon"])): r["skey"] for _, r in uniq_cells.iterrows()}
        for i, fut in enumerate(as_completed(futs), 1):
            soil_map[futs[fut]] = fut.result()
            if i % 50 == 0 or i == len(futs):
                print(f"  SoilGrids: {i}/{len(futs)} ({time.time()-t0:.1f}s)")
    soil_df = pd.DataFrame([{"skey": k, **v} for k, v in soil_map.items()])

    df["skey"] = uniq_soil["skey"].values
    out = df.merge(met_df, on="sample_id", how="left").merge(soil_df, on="skey", how="left").drop(columns=["skey"])
    out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(out)} stitched rows x {out.shape[1]} cols -> {OUT_CSV.relative_to(ROOT)} in {time.time()-t0:.1f}s")
    print(f"  POWER OK: {int(out['power_ok'].fillna(False).sum())}/{len(out)}")
    print(f"  ERA5 OK : {int(out['era5_ok'].fillna(False).sum())}/{len(out)}")
    print(f"  Soil OK : {int(out['soil_ok'].fillna(False).sum())}/{len(out)}")
    print(f"  S2 OK   : {int(out['s2_ok'].fillna(False).sum())}/{len(out)} | with >=1 scene in 60d: {int((out['s2_scenes_60d'].fillna(0) > 0).sum())}")


if __name__ == "__main__":
    main()
