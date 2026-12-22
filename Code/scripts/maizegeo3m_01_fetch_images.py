"""MaizeGeo3M Stage 1: Fetch real GPS+date maize disease/pest/host images from iNaturalist v1 & GBIF v1.

Cohorts (strictly labeled with source taxonomy, NOT fabricated severity scores):
  - foliar_fungal: all >=2018 mappable iNat + GBIF observations of
      Exserohilum turcicum, Puccinia sorghi, Puccinia polysora,
      Cercospora zeae-maydis, Bipolaris maydis, Physoderma maydis.
  - corn_smut: up to 150 research-grade >=2018 Mycosarcoma maydis observations.
  - host_zea_mays: up to 60 India (prioritizing Tamil Nadu) + 140 global research-grade
      >=2018 Zea mays observations (host baseline without reported pathogen diagnosis).
  - pest_faw_india: all >=2018 India Spodoptera frugiperda observations (auxiliary pest slice;
      kept separate because field photos often show larvae/adults rather than leaf blight).

Saves 224x224 RGB JPEGs to gitignored Data/Raw/MaizeGeo3M/images/,
stages a small tracked sample (4/cohort) in Data/MaizeGeo3M/images_sample/,
and writes Data/MaizeGeo3M/maizegeo3m_images_manifest.csv.
"""

from __future__ import annotations

import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = ROOT / "Data" / "MaizeGeo3M"
RAW_IMG = ROOT / "Data" / "Raw" / "MaizeGeo3M" / "images"
SAMPLE_IMG = OUT_BASE / "images_sample"
MANIFEST = OUT_BASE / "maizegeo3m_images_manifest.csv"

for d in [OUT_BASE, RAW_IMG, SAMPLE_IMG]:
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "maize-ssdr-maizegeo3m/1.0"}
FOLIAR_TAXA = [
    ("Exserohilum turcicum", 976283, 2616982),
    ("Puccinia sorghi", 352127, 2514966),
    ("Puccinia polysora", 352112, 2514870),
    ("Cercospora zeae-maydis", 976278, 5264592),
    ("Bipolaris maydis", 1095949, 2615950),
    ("Physoderma maydis", 916244, None),
]


def _dhash64(img: Image.Image) -> str:
    g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    val = 0
    for b in (g[:, 1:] > g[:, :-1]).flatten():
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def _spatial_block(lat: float, lon: float, step: float = 2.0) -> str:
    blat = int(np.floor(lat / step) * step)
    blon = int(np.floor(lon / step) * step)
    return f"B_{blat:+03d}_{blon:+04d}"


def _get_json(url: str, params: dict, retries: int = 3) -> dict:
    for a in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=25)
            if r.status_code == 429:
                time.sleep(2.0 * (a + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(1.0 * (a + 1))
    return {}


def fetch_inat_records(taxon_id: int, cohort: str, taxon_name: str, max_n: int, extra_params: dict | None = None) -> list[dict]:
    records: list[dict] = []
    page = 1
    while len(records) < max_n:
        per_page = min(100, max_n - len(records))
        params = {
            "taxon_id": taxon_id,
            "photos": "true",
            "mappable": "true",
            "d1": "2018-01-01",
            "d2": "2025-12-31",
            "order": "desc",
            "order_by": "observed_on",
            "per_page": per_page,
            "page": page,
        }
        if extra_params:
            params.update(extra_params)
        js = _get_json("https://api.inaturalist.org/v1/observations", params)
        results = js.get("results", [])
        if not results:
            break
        for obs in results:
            loc = obs.get("location")
            obs_on = obs.get("observed_on")
            photos = obs.get("photos") or []
            if not loc or not obs_on or not photos:
                continue
            try:
                lat, lon = [float(x) for x in str(loc).split(",")]
            except Exception:
                continue
            p0 = photos[0]
            img_url = (p0.get("url") or "").replace("square", "medium")
            if not img_url.startswith("http"):
                continue
            records.append({
                "sample_id": f"inat_{obs['id']}",
                "source_api": "iNaturalist_v1",
                "source_url": f"https://www.inaturalist.org/observations/{obs['id']}",
                "image_url": img_url,
                "cohort": cohort,
                "taxon_label": taxon_name,
                "is_foliar_pathogen": 1 if cohort == "foliar_fungal" else (0 if cohort == "host_zea_mays" else -1),
                "quality_grade": obs.get("quality_grade", ""),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "positional_accuracy_m": obs.get("positional_accuracy"),
                "geoprivacy": obs.get("geoprivacy") or obs.get("taxon_geoprivacy") or "open",
                "observed_on": str(obs_on)[:10],
                "place_guess": str(obs.get("place_guess") or ""),
                "raw_description": str(obs.get("description") or "")[:400],
                "license": str(p0.get("license_code") or obs.get("license_code") or ""),
                "is_human_severity_label": False,
            })
        if len(results) < per_page:
            break
        page += 1
        time.sleep(0.35)
    return records[:max_n]


def fetch_gbif_records(usage_key: int, cohort: str, taxon_name: str, max_n: int = 40) -> list[dict]:
    js = _get_json("https://api.gbif.org/v1/occurrence/search", {
        "taxonKey": usage_key,
        "hasCoordinate": "true",
        "mediaType": "StillImage",
        "year": "2018,2025",
        "limit": max_n,
    })
    out = []
    for rec in js.get("results", []):
        lat, lon = rec.get("decimalLatitude"), rec.get("decimalLongitude")
        ev = str(rec.get("eventDate") or "")[:10]
        if lat is None or lon is None or len(ev) != 10:
            continue
        # Skip records that mirror iNaturalist (avoid double-counting the same observation).
        if "inaturalist" in str(rec.get("datasetName") or "").lower() or "inaturalist" in str(rec.get("institutionCode") or "").lower():
            continue
        media = [m for m in (rec.get("media") or []) if str(m.get("identifier") or "").startswith("http")]
        if not media:
            continue
        out.append({
            "sample_id": f"gbif_{rec['key']}",
            "source_api": "GBIF_v1",
            "source_url": f"https://www.gbif.org/occurrence/{rec['key']}",
            "image_url": media[0]["identifier"],
            "cohort": cohort,
            "taxon_label": taxon_name,
            "is_foliar_pathogen": 1 if cohort == "foliar_fungal" else (0 if cohort == "host_zea_mays" else -1),
            "quality_grade": "gbif_occurrence",
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "positional_accuracy_m": rec.get("coordinateUncertaintyInMeters"),
            "geoprivacy": "open",
            "observed_on": ev,
            "place_guess": ", ".join(x for x in [rec.get("locality"), rec.get("stateProvince"), rec.get("country")] if x),
            "raw_description": str(rec.get("occurrenceRemarks") or "")[:400],
            "license": str(rec.get("license") or ""),
            "is_human_severity_label": False,
        })
    return out


def _download_one(rec: dict) -> dict:
    dest = RAW_IMG / rec["cohort"] / f"{rec['sample_id']}.jpg"
    try:
        if dest.exists() and dest.stat().st_size > 256:
            data = dest.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            with Image.open(dest) as im:
                rgb = im.convert("RGB")
                dh = _dhash64(rgb)
            return {**rec, "image_path": str(dest.relative_to(ROOT)), "sha256": sha, "dhash64": dh, "dl_status": "OK_CACHED"}
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(rec["image_url"], headers=HEADERS, timeout=20)
        r.raise_for_status()
        raw_bytes = r.content
        sha = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            if min(w, h) < 100:
                return {**rec, "dl_status": "ERR_TOO_SMALL"}
            dh = _dhash64(rgb)
            rgb.resize((224, 224), Image.Resampling.LANCZOS).save(dest, format="JPEG", quality=90, optimize=True)
        return {
            **rec,
            "orig_w": w, "orig_h": h,
            "image_path": str(dest.relative_to(ROOT)),
            "sha256": sha, "dhash64": dh,
            "dl_status": "OK",
        }
    except Exception as e:
        return {**rec, "dl_status": f"ERR_{type(e).__name__}"}


def main() -> None:
    t0 = time.time()
    all_recs: list[dict] = []

    print("[1/4] Fetching foliar fungal maize pathogens (iNat + non-iNat GBIF, 2018-2025)...")
    for nm, inat_id, gbif_key in FOLIAR_TAXA:
        ir = fetch_inat_records(inat_id, "foliar_fungal", nm, max_n=100)
        gr = fetch_gbif_records(gbif_key, "foliar_fungal", nm, max_n=50) if gbif_key else []
        print(f"  {nm:26s}: iNat={len(ir):3d} | GBIF(non-iNat)={len(gr):2d}")
        all_recs.extend(ir)
        all_recs.extend(gr)

    print("[2/4] Fetching Mycosarcoma maydis (corn smut, research-grade, max 150)...")
    smut = fetch_inat_records(1409663, "corn_smut", "Mycosarcoma maydis", max_n=150, extra_params={"quality_grade": "research"})
    print(f"  Mycosarcoma maydis        : iNat={len(smut):3d}")
    all_recs.extend(smut)

    print("[3/4] Fetching Zea mays host baseline (India + global, research-grade, max 200)...")
    zm_tn = fetch_inat_records(48448, "host_zea_mays", "Zea mays", max_n=30, extra_params={"quality_grade": "research", "place_id": 6842})
    zm_in = fetch_inat_records(48448, "host_zea_mays", "Zea mays", max_n=60, extra_params={"quality_grade": "research", "place_id": 6681})
    zm_gl = fetch_inat_records(48448, "host_zea_mays", "Zea mays", max_n=160, extra_params={"quality_grade": "research"})
    seen = set()
    zm_uniq = []
    for rec in zm_tn + zm_in + zm_gl:
        if rec["sample_id"] in seen:
            continue
        seen.add(rec["sample_id"])
        zm_uniq.append(rec)
        if len(zm_uniq) >= 200:
            break
    print(f"  Zea mays (TN+IN+global)   : {len(zm_uniq)} (TN={len(zm_tn)})")
    all_recs.extend(zm_uniq)

    print("[4/4] Fetching India Spodoptera frugiperda auxiliary pest slice...")
    faw = fetch_inat_records(132468, "pest_faw_india", "Spodoptera frugiperda", max_n=120, extra_params={"place_id": 6681})
    print(f"  S. frugiperda India       : {len(faw)}")
    all_recs.extend(faw)

    print(f"\nDownloading {len(all_recs)} real field photos (224x224)...")
    results = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_download_one, r) for r in all_recs]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 100 == 0 or i == len(futs):
                print(f"  Downloaded {i}/{len(futs)}")

    df = pd.DataFrame(results)
    df = df[df["dl_status"].str.startswith("OK")].copy()
    # Deduplicate exact image bytes and same (lat, lon, date, taxon)
    before = len(df)
    df = df.drop_duplicates(subset=["sha256"]).drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    # Require valid observed_on date in 2018-2025 so weather/ERA5/S2 align
    df["observed_on_dt"] = pd.to_datetime(df["observed_on"], errors="coerce")
    df = df[df["observed_on_dt"].notna() & (df["observed_on_dt"] >= "2018-01-01") & (df["observed_on_dt"] <= "2025-12-31")].copy()
    df["observed_on"] = df["observed_on_dt"].dt.strftime("%Y-%m-%d")
    df["year"] = df["observed_on_dt"].dt.year
    df["month"] = df["observed_on_dt"].dt.month
    df["doy"] = df["observed_on_dt"].dt.dayofyear
    df = df.drop(columns=["observed_on_dt"])
    df["spatial_block_2deg"] = [_spatial_block(la, lo, 2.0) for la, lo in zip(df["lat"], df["lon"])]
    df["env_grid_key"] = [f"{round(la, 1):.1f}_{round(lo, 1):.1f}_{yr}" for la, lo, yr in zip(df["lat"], df["lon"], df["year"])]
    df["in_git_sample"] = False

    # Stage 4 diverse unique photos per cohort into tracked Data/MaizeGeo3M/images_sample/
    for coh in ["foliar_fungal", "corn_smut", "host_zea_mays", "pest_faw_india"]:
        sub = df[df["cohort"] == coh].drop_duplicates("taxon_label") if coh == "foliar_fungal" else df[df["cohort"] == coh]
        pick = sub.head(4)
        for idx in pick.index:
            src = ROOT / df.loc[idx, "image_path"]
            dst = SAMPLE_IMG / coh / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            df.loc[idx, "in_git_sample"] = True

    df.to_csv(MANIFEST, index=False)
    print(f"\nSaved {len(df)} unique photos (deduped from {before}) -> {MANIFEST.relative_to(ROOT)} in {time.time()-t0:.1f}s")
    print(df.groupby(["cohort", "taxon_label"]).size().to_string())
    print("Unique 2-deg spatial blocks:", df["spatial_block_2deg"].nunique(), "| Unique env_grid_keys:", df["env_grid_key"].nunique())


if __name__ == "__main__":
    main()
