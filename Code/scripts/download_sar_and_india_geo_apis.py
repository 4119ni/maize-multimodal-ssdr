"""Fetch REAL Sentinel-1 SAR (VV/VH), full-year paginated Sentinel-2 L2A (44PKT), and iNaturalist/GBIF GPS+UTC records.

100% zero-auth live public APIs — ZERO fake data, ZERO fabricated severity grades:
1. Microsoft Planetary Computer STAC `sentinel-1-rtc` (2021-2025, Perambalur bbox, full pagination):
   - Cloud-penetrating C-band VV/VH radar backscatter (dB), VH/VV cross-ratio, and Radar Vegetation Index (RVI).
   - Directly covers Perambalur's cloudy NE monsoon (Oct-Dec) when optical Sentinel-2 is blocked.
2. Microsoft Planetary Computer STAC `sentinel-2-l2a` (2021-2025, tile 44PKT, full 12-month pagination):
   - Fixes the earlier 200-scene/year Jun-Dec cap for a true Jan-Dec optical-vs-SAR comparison.
3. iNaturalist API v1 + GBIF API v1 (real GPS+UTC-tagged observations & CC photos):
   - Audits exact public counts for Perambalur, Tamil Nadu, India, and Global maize pathogens & FAW.
   - Downloads real Indian Fall Armyworm + real global TLB/Rust reference photos to gitignored Data/Raw/
     with `is_severity_label=False` (presence records only — NEVER inventing 1-5 severity grades).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "Data" / "Metadata"
SAT = ROOT / "Data" / "satellite"
RAW_INAT = ROOT / "Data" / "Raw" / "iNat_India_Maize_BioAPI"

for d in [META, SAT, RAW_INAT]:
    d.mkdir(parents=True, exist_ok=True)

PBL_BBOX = [78.67, 10.90, 79.50, 11.50]
TN_BBOX = [76.23, 8.07, 80.35, 13.56]
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"


def load_focus_points() -> pd.DataFrame:
    df = pd.read_csv(META / "perambalur_grid.csv")
    return df[df["type"].isin(["district_center", "block_focus"])].reset_index(drop=True)


def stac_search_all(body: dict, max_pages: int = 12) -> list[dict]:
    feats: list[dict] = []
    url = STAC_URL
    payload = dict(body)
    for page in range(max_pages):
        r = requests.post(url, json=payload, timeout=45)
        r.raise_for_status()
        js = r.json()
        feats.extend(js.get("features", []))
        nxt = next((lk for lk in js.get("links", []) if lk.get("rel") == "next"), None)
        if not nxt:
            break
        if nxt.get("method", "GET").upper() == "POST" and nxt.get("body"):
            payload = nxt["body"]
            url = nxt["href"]
        else:
            # Handle GET next token link
            gr = requests.get(nxt["href"], timeout=45)
            gr.raise_for_status()
            gjs = gr.json()
            feats.extend(gjs.get("features", []))
            nxt2 = next((lk for lk in gjs.get("links", []) if lk.get("rel") == "next"), None)
            if not nxt2 or page >= max_pages - 1:
                break
            url = nxt2["href"]
            payload = nxt2.get("body", {})
            continue
    return feats


def fetch_sentinel1_sar(focus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== [1/3] Fetching Sentinel-1 RTC (VV/VH SAR) 2021-2025 over Perambalur ===")
    all_rows = []
    raw_items = {}
    for yr in [2021, 2022, 2023, 2024, 2025]:
        body = {
            "collections": ["sentinel-1-rtc"],
            "bbox": PBL_BBOX,
            "datetime": f"{yr}-01-01T00:00:00Z/{yr}-12-31T23:59:59Z",
            "limit": 200,
        }
        feats = stac_search_all(body, max_pages=4)
        for ft in feats:
            p = ft.get("properties", {})
            sid = ft.get("id", "")
            raw_items[sid] = ft
            all_rows.append({
                "scene_id": sid,
                "datetime_utc": p.get("datetime", ""),
                "date": str(p.get("datetime", ""))[:10],
                "year": yr,
                "month": int(str(p.get("datetime", "2021-01"))[5:7]),
                "orbit_state": p.get("sat:orbit_state", ""),
                "relative_orbit": p.get("sat:relative_orbit", np.nan),
                "platform": p.get("platform", ""),
                "instrument_mode": p.get("sar:instrument_mode", ""),
                "polarizations": ",".join(p.get("sar:polarizations", [])),
                "has_vv": "vv" in ft.get("assets", {}),
                "has_vh": "vh" in ft.get("assets", {}),
            })
        print(f"  S1-RTC {yr}: {len(feats)} scenes")

    cat = pd.DataFrame(all_rows).drop_duplicates("scene_id").sort_values("datetime_utc").reset_index(drop=True)
    cat.to_csv(SAT / "perambalur_sentinel1_rtc_scenes.csv", index=False)
    print(f"Saved {len(cat)} Sentinel-1 RTC scenes -> Data/satellite/perambalur_sentinel1_rtc_scenes.csv")

    # Sample consistent orbit track (most common relative orbit covering all 4 blocks) across 2021-2025
    # Pick 1 scene per month from 2021-01 to 2025-12 (~60 scenes) so VV/VH curves are uniform & fast!
    valid_cat = cat[cat["has_vv"] & cat["has_vh"]].copy()
    if not valid_cat.empty:
        dom_orbit = valid_cat["relative_orbit"].value_counts().index[0]
        print(f"  Sampling dominant relative_orbit={dom_orbit} (1 scene/month across 2021-2025)...")
        sub_orb = valid_cat[valid_cat["relative_orbit"] == dom_orbit].copy()
        sub_orb["ym"] = sub_orb["date"].str[:7]
        sampled = sub_orb.groupby("ym").first().reset_index().sort_values("date")
    else:
        sampled = pd.DataFrame()

    sar_rows = []
    if not sampled.empty:
        import rasterio
        from pyproj import Transformer

        for i, srow in sampled.iterrows():
            sid = srow["scene_id"]
            ft = raw_items.get(sid)
            if not ft:
                continue
            try:
                vv_href = ft["assets"]["vv"]["href"]
                vh_href = ft["assets"]["vh"]["href"]
                vv_url = requests.get(SAS_URL, params={"href": vv_href}, timeout=20).json()["href"]
                vh_url = requests.get(SAS_URL, params={"href": vh_href}, timeout=20).json()["href"]
                with rasterio.open(vv_url) as rvv, rasterio.open(vh_url) as rvh:
                    tf = Transformer.from_crs("EPSG:4326", rvv.crs, always_xy=True)
                    for _, prow in focus.iterrows():
                        x, y = tf.transform(prow["longitude"], prow["latitude"])
                        if not (rvv.bounds.left <= x <= rvv.bounds.right and rvv.bounds.bottom <= y <= rvv.bounds.top):
                            continue
                        ri, ci = rvv.index(x, y)
                        win = rasterio.windows.Window(max(0, ci - 2), max(0, ri - 2), 5, 5)
                        vv_arr = rvv.read(1, window=win).astype(np.float64)
                        vh_arr = rvh.read(1, window=win).astype(np.float64)
                        ok = np.isfinite(vv_arr) & np.isfinite(vh_arr) & (vv_arr > 0) & (vh_arr > 0)
                        if not ok.any():
                            continue
                        vv_lin = float(vv_arr[ok].mean())
                        vh_lin = float(vh_arr[ok].mean())
                        vv_db = float(10.0 * np.log10(vv_lin))
                        vh_db = float(10.0 * np.log10(vh_lin))
                        rvi = float(4.0 * vh_lin / (vv_lin + vh_lin + 1e-12))
                        sar_rows.append({
                            "scene_id": sid,
                            "date": srow["date"],
                            "year": int(srow["year"]),
                            "month": int(srow["month"]),
                            "point_id": prow["point_id"],
                            "block": prow["block"],
                            "orbit_state": srow["orbit_state"],
                            "relative_orbit": srow["relative_orbit"],
                            "vv_lin_50m": round(vv_lin, 6),
                            "vh_lin_50m": round(vh_lin, 6),
                            "vv_db_50m": round(vv_db, 3),
                            "vh_db_50m": round(vh_db, 3),
                            "vh_vv_db_ratio": round(vh_db - vv_db, 3),
                            "rvi_50m": round(rvi, 4),
                            "source": "Sentinel1_RTC_PlanetaryComputer_COG",
                        })
                if (len(sar_rows) // 4) % 10 == 0:
                    print(f"  SAR progress: {srow['date']} ({len(sar_rows)} rows)")
            except Exception as exc:
                print(f"  SKIP SAR {sid}: {exc}")

    sar_df = pd.DataFrame(sar_rows)
    if not sar_df.empty:
        sar_df = sar_df.sort_values(["date", "point_id"]).reset_index(drop=True)
        sar_df.to_csv(SAT / "perambalur_sentinel1_sar_vv_vh_timeseries.csv", index=False)
        print(f"Saved {len(sar_df)} real Sentinel-1 VV/VH/RVI rows across {sar_df['date'].nunique()} dates!")
    return cat, sar_df


def fetch_sentinel2_fullyear_44pkt() -> pd.DataFrame:
    print("\n=== [2/3] Fetching FULL-YEAR (Jan-Dec 2021-2025) Sentinel-2 L2A tile 44PKT ===")
    rows = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        body = {
            "collections": ["sentinel-2-l2a"],
            "bbox": PBL_BBOX,
            "datetime": f"{yr}-01-01T00:00:00Z/{yr}-12-31T23:59:59Z",
            "query": {"s2:mgrs_tile": {"eq": "44PKT"}},
            "limit": 200,
        }
        feats = stac_search_all(body, max_pages=5)
        for ft in feats:
            p = ft.get("properties", {})
            dt = str(p.get("datetime", ""))
            rows.append({
                "scene_id": ft.get("id", ""),
                "date": dt[:10],
                "year": yr,
                "month": int(dt[5:7]) if len(dt) >= 7 else 0,
                "mgrs_tile": p.get("s2:mgrs_tile", ""),
                "cloud_cover_pct": p.get("eo:cloud_cover", np.nan),
                "nodata_pct": p.get("s2:nodata_pixel_percentage", np.nan),
                "veg_pct": p.get("s2:vegetation_percentage", np.nan),
            })
        print(f"  S2-44PKT {yr}: {len(feats)} scenes")
    df = pd.DataFrame(rows).drop_duplicates("scene_id").sort_values("date").reset_index(drop=True)
    df.to_csv(SAT / "perambalur_sentinel2_44pkt_fullyear_scenes.csv", index=False)
    if not df.empty:
        print(f"Saved {len(df)} full-year 44PKT scenes | months={sorted(df['month'].unique())} | >40% cloud={100*(df['cloud_cover_pct']>40).mean():.1f}%")
    return df


def fetch_inat_and_gbif() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [3/3] Auditing & Fetching Real GPS+UTC Observations (iNaturalist & GBIF) ===")
    audit_rows = []
    rec_rows = []

    inat_specs = [
        ("Perambalur_32493", "Spodoptera frugiperda", {"taxon_name": "Spodoptera frugiperda", "place_id": 32493, "photos": "true"}),
        ("Perambalur_32493", "Zea mays", {"taxon_name": "Zea mays", "place_id": 32493, "photos": "true"}),
        ("TamilNadu_6842", "Spodoptera frugiperda", {"taxon_name": "Spodoptera frugiperda", "place_id": 6842, "photos": "true"}),
        ("TamilNadu_6842", "Zea mays", {"taxon_name": "Zea mays", "place_id": 6842, "photos": "true"}),
        ("TamilNadu_6842", "Exserohilum turcicum", {"taxon_name": "Exserohilum turcicum", "place_id": 6842, "photos": "true"}),
        ("TamilNadu_6842", "Puccinia sorghi", {"taxon_name": "Puccinia sorghi", "place_id": 6842, "photos": "true"}),
        ("India", "Spodoptera frugiperda", {"taxon_name": "Spodoptera frugiperda", "place_id": 6681, "photos": "true"}),
        ("India", "Exserohilum turcicum", {"taxon_name": "Exserohilum turcicum", "place_id": 6681, "photos": "true"}),
        ("India", "Puccinia sorghi", {"taxon_name": "Puccinia sorghi", "place_id": 6681, "photos": "true"}),
        ("India", "Bipolaris maydis", {"taxon_name": "Bipolaris maydis", "place_id": 6681, "photos": "true"}),
        ("India", "Peronosclerospora sorghi", {"taxon_name": "Peronosclerospora sorghi", "place_id": 6681, "photos": "true"}),
        ("Global", "Exserohilum turcicum", {"taxon_name": "Exserohilum turcicum", "photos": "true"}),
        ("Global", "Puccinia sorghi", {"taxon_name": "Puccinia sorghi", "photos": "true"}),
        ("Global", "Bipolaris maydis", {"taxon_name": "Bipolaris maydis", "photos": "true"}),
    ]

    seen_obs = set()
    for scope, taxon, params in inat_specs:
        q = {**params, "per_page": 100}
        r = requests.get("https://api.inaturalist.org/v1/observations", params=q, timeout=25)
        tot = r.json().get("total_results", 0) if r.status_code == 200 else -1
        results = r.json().get("results", []) if r.status_code == 200 else []
        audit_rows.append({"api": "iNaturalist_v1", "scope": scope, "taxon": taxon, "total_with_photos": tot, "is_severity_label": False})
        print(f"  iNat {scope:16s} | {taxon:25s} | total={tot}")
        for ob in results:
            oid = f"inat_{ob.get('id')}"
            loc = ob.get("location")
            if not loc or "," not in loc or oid in seen_obs:
                continue
            lat, lon = [float(v) for v in loc.split(",")[:2]]
            photos = ob.get("photos") or []
            if not photos:
                continue
            purl = (photos[0].get("url") or "").replace("square", "medium")
            seen_obs.add(oid)
            rec_rows.append({
                "record_id": oid,
                "source_api": "iNaturalist_v1",
                "scope": scope,
                "taxon": taxon,
                "observed_on": ob.get("observed_on", ""),
                "time_observed_at_utc": ob.get("time_observed_at", ""),
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "place_guess": (ob.get("place_guess") or "")[:100],
                "quality_grade": ob.get("quality_grade", ""),
                "license_code": photos[0].get("license_code", ""),
                "geoprivacy": ob.get("geoprivacy", "") or "open",
                "photo_url": purl,
                "is_severity_label": False,
                "faw_present": taxon == "Spodoptera frugiperda",
            })
        time.sleep(0.25)

    # Also GBIF India occurrences with coordinates + StillImage
    for taxon in ["Spodoptera frugiperda", "Zea mays", "Exserohilum turcicum", "Peronosclerospora sorghi", "Puccinia sorghi", "Bipolaris maydis"]:
        rg = requests.get(
            "https://api.gbif.org/v1/occurrence/search",
            params={"scientificName": taxon, "country": "IN", "hasCoordinate": "true", "mediaType": "StillImage", "limit": 50},
            timeout=25,
        )
        cnt = rg.json().get("count", 0) if rg.status_code == 200 else -1
        audit_rows.append({"api": "GBIF_v1", "scope": "India", "taxon": taxon, "total_with_photos": cnt, "is_severity_label": False})
        print(f"  GBIF India           | {taxon:25s} | count={cnt}")
        if rg.status_code == 200 and taxon != "Zea mays":
            for oc in rg.json().get("results", []):
                oid = f"gbif_{oc.get('key')}"
                lat, lon = oc.get("decimalLatitude"), oc.get("decimalLongitude")
                media = oc.get("media") or []
                purl = next((m.get("identifier", "") for m in media if str(m.get("type", "")).lower().startswith("still")), "")
                if lat is None or lon is None or not purl or oid in seen_obs:
                    continue
                seen_obs.add(oid)
                rec_rows.append({
                    "record_id": oid,
                    "source_api": "GBIF_v1",
                    "scope": "India",
                    "taxon": taxon,
                    "observed_on": str(oc.get("eventDate", ""))[:10],
                    "time_observed_at_utc": str(oc.get("eventDate", "")),
                    "latitude": round(float(lat), 5),
                    "longitude": round(float(lon), 5),
                    "place_guess": str(oc.get("stateProvince", "") or oc.get("locality", ""))[:100],
                    "quality_grade": str(oc.get("basisOfRecord", "")),
                    "license_code": str(oc.get("license", "")),
                    "geoprivacy": "open",
                    "photo_url": purl,
                    "is_severity_label": False,
                    "faw_present": taxon == "Spodoptera frugiperda",
                })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(META / "public_gps_photo_api_audit.csv", index=False)

    rec_df = pd.DataFrame(rec_rows)
    # Download real sample photos for Indian Fall Armyworm + Global TLB/Rust (up to 40 India FAW + 20 TLB/Rust)
    dl_targets = []
    if not rec_df.empty:
        india_faw = rec_df[(rec_df["scope"].isin(["India", "TamilNadu_6842", "Perambalur_32493"])) & (rec_df["taxon"] == "Spodoptera frugiperda") & (rec_df["photo_url"].str.startswith("http"))].head(45)
        glob_fung = rec_df[(rec_df["taxon"].isin(["Exserohilum turcicum", "Puccinia sorghi", "Bipolaris maydis"])) & (rec_df["photo_url"].str.startswith("http"))].head(20)
        dl_targets = pd.concat([india_faw, glob_fung], ignore_index=True)

    local_paths = {}
    def dl_one(row):
        rid = row["record_id"]
        sub = RAW_INAT / row["taxon"].replace(" ", "_")
        sub.mkdir(parents=True, exist_ok=True)
        out = sub / f"{rid}.jpg"
        if out.exists() and out.stat().st_size > 2000:
            return rid, str(out.relative_to(ROOT))
        try:
            rr = requests.get(row["photo_url"], timeout=20, headers={"User-Agent": "MaizeSSDRResearch/1.0"})
            if rr.status_code == 200 and rr.content[:2] == b"\xff\xd8":
                out.write_bytes(rr.content)
                return rid, str(out.relative_to(ROOT))
        except Exception:
            pass
        return rid, ""

    if len(dl_targets) > 0:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(dl_one, r) for _, r in dl_targets.iterrows()]
            for fu in as_completed(futs):
                rid, lp = fu.result()
                if lp:
                    local_paths[rid] = lp
        rec_df["local_photo_path"] = rec_df["record_id"].map(local_paths).fillna("")
        print(f"Downloaded {len(local_paths)} real GPS+UTC-tagged photos -> Data/Raw/iNat_India_Maize_BioAPI/")
    else:
        rec_df["local_photo_path"] = ""

    rec_df.to_csv(META / "india_global_inat_gbif_maize_records.csv", index=False)
    print(f"Saved {len(rec_df)} real GPS+UTC records -> Data/Metadata/india_global_inat_gbif_maize_records.csv")
    return audit_df, rec_df


def main() -> None:
    t0 = time.time()
    focus = load_focus_points()
    fetch_sentinel1_sar(focus)
    fetch_sentinel2_fullyear_44pkt()
    fetch_inat_and_gbif()
    print(f"\nDONE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
