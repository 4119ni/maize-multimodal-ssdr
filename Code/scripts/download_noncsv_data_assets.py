"""Fetch and stage real non-CSV data assets aligned with existing Data/ schemas.

Downloads:
  1. PlantVillage maize (3,852 lab images; Track 1 pretrain only, not severity)
     -> full archive in gitignored Data/Raw/PlantVillage_Maize/
     -> 5 verified samples/class in tracked Data/Image/PlantVillage_Maize_Sample/
     -> manifest Data/Metadata/plantvillage_maize_manifest.csv
  2. PlantDoc maize (376 field images train/test; Track 1 domain-shift only)
     -> full archive in gitignored Data/Raw/PlantDoc_Maize/
     -> 5 verified samples/class in tracked Data/Image/PlantDoc_Maize_Sample/
     -> manifest Data/Metadata/plantdoc_maize_manifest.csv
  3. Curated tracked samples of existing local real archives:
     -> Data/Image/CD&S_NLS_Sample/ (5 unique EXIF-verified photos/grade)
     -> Data/Image/iNat_BioAPI_Sample/ (5 valid photos/taxon)
     -> Data/Soil/tiffs/ (21 ISRIC SoilGrids 250 m GeoTIFFs)
  4. Sentinel-2 L2A (44PKT) & Sentinel-1 RTC (Orbit 92) 256x256 GeoTIFF patches
     centered on PBL_BLK_01 (11.2342 N, 78.8810 E)
     -> Data/satellite/tiffs/ + perambalur_sentinel{1,2}_tiff_manifest.csv
  5. Official TNAU Perambalur District Agriculture Plan PDF
     -> Data/text/tnau_perambalur_dap_2017_18.pdf + metadata JSON

Does not alter any existing metric files or join Track 1 US imagery with Track 2 India data.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests
from PIL import Image, ImageOps
from pypdf import PdfReader
from pyproj import Transformer
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
RAW = DATA / "Raw"
META = DATA / "Metadata"
IMG = DATA / "Image"
SOIL_TIFFS = DATA / "Soil" / "tiffs"
SAT = DATA / "satellite"
SAT_TIFFS = SAT / "tiffs"
TEXT = DATA / "text"

for d in [RAW, META, IMG, SOIL_TIFFS, SAT_TIFFS, TEXT]:
    d.mkdir(parents=True, exist_ok=True)

GH_HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "maize-ssdr-fetcher"}
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
PBL_BLK_01_LAT, PBL_BLK_01_LON = 11.2342, 78.8810

PV_CLASSES = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "gray_leaf_spot",
    "Corn_(maize)___Common_rust_": "common_rust",
    "Corn_(maize)___Northern_Leaf_Blight": "northern_leaf_blight",
    "Corn_(maize)___healthy": "healthy",
}
PD_CLASSES = {
    "Corn Gray leaf spot": "gray_leaf_spot",
    "Corn leaf blight": "northern_leaf_blight",
    "Corn rust leaf": "common_rust",
}


def compute_dhash64(img: Image.Image) -> str:
    g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def _dms_to_deg(v) -> float:
    return float(v[0]) + float(v[1]) / 60.0 + float(v[2]) / 3600.0


def extract_exif(img: Image.Image) -> tuple[bool, float | None, float | None, str]:
    try:
        ex = img.getexif()
        dt = str(ex.get(306, "") or "")
        gps = ex.get_ifd(34853)
        if gps and 2 in gps and 4 in gps:
            lat = _dms_to_deg(gps[2]) * (-1.0 if str(gps.get(1, "N")) == "S" else 1.0)
            lon = _dms_to_deg(gps[4]) * (-1.0 if str(gps.get(3, "E")) == "W" else 1.0)
            return True, round(lat, 6), round(lon, 6), dt
        return False, None, None, dt
    except Exception:
        return False, None, None, ""


def http_get_bytes(url: str, retries: int = 3, timeout: int = 30) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "maize-ssdr-fetcher"})
            r.raise_for_status()
            return r.content
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def _save_resized_jpeg(src: Path, dst: Path, max_side: int = 512, quality: int = 88) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        im.save(dst, format="JPEG", quality=quality, optimize=True)


def _download_github_image(task: dict) -> dict:
    dest: Path = task["dest"]
    raw_url: str = task["raw_url"]
    try:
        if dest.exists() and dest.stat().st_size > 256:
            data = dest.read_bytes()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = http_get_bytes(raw_url, retries=3, timeout=30)
            dest.write_bytes(data)

        sha256 = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            has_gps, lat, lon, dt = extract_exif(im)
            rgb = im.convert("RGB")
            dhash = compute_dhash64(rgb)
        return {
            **task["meta"],
            "orig_w": w,
            "orig_h": h,
            "orig_size_bytes": len(data),
            "has_exif_gps": has_gps,
            "exif_lat": lat,
            "exif_lon": lon,
            "exif_datetime": dt,
            "local_raw_path": str(dest.relative_to(ROOT)),
            "sha256_orig": sha256,
            "dhash64_hex": dhash,
            "status": "OK",
        }
    except Exception as e:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return {**task["meta"], "status": f"ERR: {type(e).__name__}: {str(e)[:80]}"}


def fetch_plantvillage_maize() -> pd.DataFrame:
    print("[1/5] Fetching PlantVillage maize subset (Track 1 pretrain only, not severity)")
    # Query per-class git tree SHAs because the top-level recursive tree truncates >1000-file folders.
    resp = requests.get(
        "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color",
        headers=GH_HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    folder_shas = {item["name"]: item["sha"] for item in resp.json() if item["name"] in PV_CLASSES}

    tasks = []
    for gh_folder, slug in PV_CLASSES.items():
        tree_resp = requests.get(
            f"https://api.github.com/repos/spMohanty/PlantVillage-Dataset/git/trees/{folder_shas[gh_folder]}",
            headers=GH_HEADERS,
            timeout=30,
        )
        tree_resp.raise_for_status()
        tjs = tree_resp.json()
        assert not tjs.get("truncated"), f"PlantVillage folder {gh_folder} truncated"
        for entry in tjs["tree"]:
            if entry["type"] != "blob":
                continue
            fname = entry["path"]
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            rel_gh = f"raw/color/{gh_folder}/{fname}"
            raw_url = f"https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/{quote(rel_gh, safe='/')}"
            dest = RAW / "PlantVillage_Maize" / slug / fname
            tasks.append({
                "dest": dest,
                "raw_url": raw_url,
                "meta": {
                    "class_name": slug,
                    "split": "all",
                    "orig_filename": fname,
                    "track": "Track 1 - Pretrain Only",
                    "is_severity_label": False,
                    "source": "GitHub_spMohanty_PlantVillage_arXiv1511.08060",
                    "source_url": raw_url,
                },
            })

    rows = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_download_github_image, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 500 == 0 or i == len(futs):
                print(f"  PlantVillage: {i}/{len(futs)}")

    df = pd.DataFrame(rows).sort_values(["class_name", "orig_filename"]).reset_index(drop=True)
    ok_df = df[df["status"] == "OK"].copy()

    # Copy 5 unique real images per class into Git-tracked Data/Image/PlantVillage_Maize_Sample/
    sample_dir = IMG / "PlantVillage_Maize_Sample"
    sample_paths = set()
    for slug in PV_CLASSES.values():
        sub = ok_df[ok_df["class_name"] == slug].drop_duplicates("sha256_orig").head(5)
        for _, r in sub.iterrows():
            src = ROOT / r["local_raw_path"]
            dst = sample_dir / slug / Path(r["orig_filename"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            sample_paths.add(r["local_raw_path"])

    df["in_git_sample"] = df["local_raw_path"].isin(sample_paths) if "local_raw_path" in df.columns else False
    out_csv = META / "plantvillage_maize_manifest.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved {len(ok_df)}/{len(df)} OK -> {out_csv.relative_to(ROOT)} (sample={len(sample_paths)})")
    return df


def fetch_plantdoc_maize() -> pd.DataFrame:
    print("[2/5] Fetching PlantDoc maize subset (Track 1 field domain-shift only, not severity)")
    tree_resp = requests.get(
        "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/git/trees/master?recursive=1",
        headers=GH_HEADERS,
        timeout=30,
    )
    tree_resp.raise_for_status()
    tjs = tree_resp.json()
    assert not tjs.get("truncated"), "PlantDoc tree truncated"

    tasks = []
    for entry in tjs["tree"]:
        if entry["type"] != "blob":
            continue
        parts = entry["path"].split("/")
        if len(parts) != 3 or parts[0] not in ("train", "test") or parts[1] not in PD_CLASSES:
            continue
        split, gh_cls, fname = parts
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        slug = PD_CLASSES[gh_cls]
        raw_url = f"https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/{quote(entry['path'], safe='/')}"
        dest = RAW / "PlantDoc_Maize" / split / slug / fname
        tasks.append({
            "dest": dest,
            "raw_url": raw_url,
            "meta": {
                "class_name": slug,
                "split": split,
                "orig_filename": fname,
                "track": "Track 1 - Field Domain-Shift Only",
                "is_severity_label": False,
                "source": "GitHub_pratikkayal_PlantDoc_arXiv1911.10317",
                "source_url": raw_url,
            },
        })

    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_download_github_image, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 100 == 0 or i == len(futs):
                print(f"  PlantDoc: {i}/{len(futs)}")

    df = pd.DataFrame(rows).sort_values(["split", "class_name", "orig_filename"]).reset_index(drop=True)
    ok_df = df[df["status"] == "OK"].copy()

    sample_dir = IMG / "PlantDoc_Maize_Sample"
    sample_paths = set()
    for slug in PD_CLASSES.values():
        sub = (
            ok_df[(ok_df["class_name"] == slug) & (ok_df["split"] == "train")]
            .drop_duplicates("sha256_orig")
            .head(5)
        )
        for idx, (_, r) in enumerate(sub.iterrows(), 1):
            src = ROOT / r["local_raw_path"]
            safe_stem = Path(r["orig_filename"]).stem[:48].replace(" ", "_")
            dst = sample_dir / slug / f"{idx:02d}_{safe_stem}.jpg"
            _save_resized_jpeg(src, dst, max_side=512, quality=86)
            sample_paths.add(r["local_raw_path"])

    df["in_git_sample"] = df["local_raw_path"].isin(sample_paths) if "local_raw_path" in df.columns else False
    out_csv = META / "plantdoc_maize_manifest.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved {len(ok_df)}/{len(df)} OK -> {out_csv.relative_to(ROOT)} (sample={len(sample_paths)})")
    return df


def stage_existing_local_assets() -> None:
    print("[3/5] Staging curated tracked samples from existing local Data/Raw/ archives")
    # 1. CD&S NLS severity sample (5 unique EXIF-GPS verified photos per grade 1..5)
    cds_df = pd.read_csv(META / "cds_all_1077_manifest.csv")
    cds_sample_dir = IMG / "CD&S_NLS_Sample"
    cds_count = 0
    for cls in ["one", "two", "three", "four", "five"]:
        sub = cds_df[(cds_df["class_name"] == cls) & (cds_df["has_exif_gps"])].drop_duplicates("sha256_orig").head(5)
        for _, r in sub.iterrows():
            src = ROOT / r["local_224_path"]
            if src.exists():
                dst = cds_sample_dir / cls / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                cds_count += 1
    print(f"  CD&S_NLS_Sample: {cds_count} JPEGs")

    # 2. iNat BioAPI sample (5 valid JPEGs per taxon, resized max-side 512px)
    inat_raw = RAW / "iNat_India_Maize_BioAPI"
    inat_sample_dir = IMG / "iNat_BioAPI_Sample"
    inat_count = 0
    for taxon_dir in sorted(p for p in inat_raw.iterdir() if p.is_dir()):
        imgs = sorted(p for p in taxon_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:5]
        for src in imgs:
            try:
                _save_resized_jpeg(src, inat_sample_dir / taxon_dir.name / f"{src.stem}.jpg", max_side=512, quality=86)
                inat_count += 1
            except Exception:
                continue
    print(f"  iNat_BioAPI_Sample: {inat_count} JPEGs")

    # 3. SoilGrids 250 m WCS GeoTIFFs (all 21 files, ~1.7 MB total)
    sg_raw = RAW / "soilgrids_wcs_tiffs"
    tiffs = sorted(sg_raw.glob("*.tif"))
    for src in tiffs:
        shutil.copy2(src, SOIL_TIFFS / src.name)
    print(f"  Data/Soil/tiffs: {len(tiffs)} GeoTIFFs")


def _sign_url(href: str) -> str:
    r = requests.get(PC_SAS, params={"href": href}, timeout=30)
    r.raise_for_status()
    return r.json()["href"]


def _crop_window(src: rasterio.DatasetReader, lat: float, lon: float, size: int = 256) -> tuple[np.ndarray, rasterio.Affine]:
    tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    x, y = tr.transform(lon, lat)
    row_c, col_c = src.index(x, y)
    half = size // 2
    col_off = int(np.clip(col_c - half, 0, src.width - size))
    row_off = int(np.clip(row_c - half, 0, src.height - size))
    win = Window(col_off, row_off, size, size)
    arr = src.read(1, window=win)
    win_tf = src.window_transform(win)
    return arr, win_tf


def _write_tiff(path: Path, arr: np.ndarray, crs, transform, nodata=None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": arr.dtype,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "tiled": False,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)
    valid = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr[arr > 0]
    if nodata is not None and not np.issubdtype(arr.dtype, np.floating):
        valid = arr[arr != nodata]
    b = rasterio.transform.array_bounds(arr.shape[0], arr.shape[1], transform)
    return {
        "crs": str(crs),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "bounds": f"{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f}",
        "nodata_pct": round(100.0 * (1.0 - valid.size / arr.size), 2),
        "valid_min": round(float(valid.min()), 4) if valid.size else None,
        "valid_mean": round(float(valid.mean()), 4) if valid.size else None,
        "valid_max": round(float(valid.max()), 4) if valid.size else None,
        "size_bytes": int(path.stat().st_size),
    }


def fetch_satellite_tiffs() -> None:
    print("[4/5] Fetching Sentinel-2 L2A & Sentinel-1 RTC 256x256 GeoTIFF patches over PBL_BLK_01")
    # Pick 2 lowest-cloud Sentinel-2 scenes from distinct years in existing catalog
    s2_df = pd.read_csv(SAT / "perambalur_sentinel2_ndvi_evi_samples.csv")
    s2_scenes = (
        s2_df[["scene_id", "date", "cloud_cover_pct", "mgrs_tile"]]
        .drop_duplicates("scene_id")
        .assign(year=lambda d: d["date"].str[:4])
        .sort_values("cloud_cover_pct")
        .groupby("year", as_index=False)
        .first()
        .sort_values("date")
        .head(2)
    )
    s2_rows = []
    for _, sc in s2_scenes.iterrows():
        sid, dt = sc["scene_id"], sc["date"]
        item = requests.get(f"{PC_STAC}/collections/sentinel-2-l2a/items/{sid}", timeout=30).json()
        b04_url = _sign_url(item["assets"]["B04"]["href"])
        b08_url = _sign_url(item["assets"]["B08"]["href"])
        with rasterio.open(b04_url) as s4, rasterio.open(b08_url) as s8:
            red, tf = _crop_window(s4, PBL_BLK_01_LAT, PBL_BLK_01_LON, size=256)
            nir, _ = _crop_window(s8, PBL_BLK_01_LAT, PBL_BLK_01_LON, size=256)
            crs = s4.crs
        # S2 L2A PB>=04.00 uses +1000 offset; clamp reflectance >= 0 before NDVI.
        red_f = red.astype(np.float32)
        nir_f = nir.astype(np.float32)
        if np.median(red_f[red_f > 0]) > 1000:
            red_f = np.clip((red_f - 1000.0) / 10000.0, 0.0, 1.5)
            nir_f = np.clip((nir_f - 1000.0) / 10000.0, 0.0, 1.5)
        else:
            red_f = np.clip(red_f / 10000.0, 0.0, 1.5)
            nir_f = np.clip(nir_f / 10000.0, 0.0, 1.5)
        ndvi = np.where((nir_f + red_f) > 1e-4, (nir_f - red_f) / (nir_f + red_f), np.nan).astype(np.float32)
        ndvi = np.clip(ndvi, -1.0, 1.0)

        for band_name, arr, nd in [("B04", red.astype(np.uint16), 0), ("B08", nir.astype(np.uint16), 0), ("NDVI", ndvi, np.nan)]:
            out_p = SAT_TIFFS / f"s2_{dt}_{sc['mgrs_tile']}_{band_name}.tif"
            stats = _write_tiff(out_p, arr, crs, tf, nodata=nd)
            s2_rows.append({
                "scene_id": sid, "date": dt, "mgrs_tile": sc["mgrs_tile"],
                "cloud_cover_pct": sc["cloud_cover_pct"], "band": band_name,
                "local_path": str(out_p.relative_to(ROOT)),
                "source": "Sentinel2_L2A_PlanetaryComputer_COG", **stats,
            })

        fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=140)
        im = ax.imshow(ndvi, cmap="YlGn", vmin=-0.1, vmax=0.75)
        ax.set_title(f"S2 NDVI {dt} (cloud {sc['cloud_cover_pct']:.2f}%)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(SAT_TIFFS / f"s2_{dt}_{sc['mgrs_tile']}_NDVI_preview.png")
        plt.close(fig)
        print(f"  S2 {dt} ({sc['mgrs_tile']}, cloud={sc['cloud_cover_pct']}%): NDVI mean={np.nanmean(ndvi):.3f}")

    pd.DataFrame(s2_rows).to_csv(SAT / "perambalur_sentinel2_tiff_manifest.csv", index=False)

    # Pick 1 monsoon (Nov) and 1 dry/pre-monsoon (Mar or Aug) Sentinel-1 RTC Orbit-92 scenes
    s1_df = pd.read_csv(SAT / "perambalur_sentinel1_sar_vv_vh_timeseries.csv")
    s1_uniq = s1_df[["scene_id", "date", "month", "orbit_state", "relative_orbit"]].drop_duplicates("scene_id")
    nov_sc = s1_uniq[s1_uniq["month"] == 11].sort_values("date", ascending=False).head(1)
    dry_sc = s1_uniq[s1_uniq["month"].isin([3, 4, 8])].sort_values("date", ascending=False).head(1)
    s1_scenes = pd.concat([dry_sc, nov_sc]).drop_duplicates("scene_id").sort_values("date")

    s1_rows = []
    for _, sc in s1_scenes.iterrows():
        sid, dt = sc["scene_id"], sc["date"]
        item = requests.get(f"{PC_STAC}/collections/sentinel-1-rtc/items/{sid}", timeout=30).json()
        vv_url = _sign_url(item["assets"]["vv"]["href"])
        vh_url = _sign_url(item["assets"]["vh"]["href"])
        with rasterio.open(vv_url) as svv, rasterio.open(vh_url) as svh:
            vv, tf = _crop_window(svv, PBL_BLK_01_LAT, PBL_BLK_01_LON, size=256)
            vh, _ = _crop_window(svh, PBL_BLK_01_LAT, PBL_BLK_01_LON, size=256)
            crs = svv.crs
        vv_f = np.where((vv > 0) & np.isfinite(vv), vv, np.nan).astype(np.float32)
        vh_f = np.where((vh > 0) & np.isfinite(vh), vh, np.nan).astype(np.float32)
        rvi = np.where((vv_f + vh_f) > 1e-6, (4.0 * vh_f) / (vv_f + vh_f), np.nan).astype(np.float32)
        rvi = np.clip(rvi, 0.0, 2.0)

        for band_name, arr in [("VV", vv_f), ("VH", vh_f), ("RVI", rvi)]:
            out_p = SAT_TIFFS / f"s1_{dt}_orb{int(sc['relative_orbit'])}_{band_name}.tif"
            stats = _write_tiff(out_p, arr, crs, tf, nodata=np.nan)
            s1_rows.append({
                "scene_id": sid, "date": dt, "month": int(sc["month"]),
                "orbit_state": sc["orbit_state"], "relative_orbit": int(sc["relative_orbit"]),
                "band": band_name, "local_path": str(out_p.relative_to(ROOT)),
                "source": "Sentinel1_RTC_PlanetaryComputer_COG", **stats,
            })

        fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=140)
        im = ax.imshow(rvi, cmap="viridis", vmin=0.0, vmax=1.2)
        ax.set_title(f"S1 RVI {dt} (orb {int(sc['relative_orbit'])})")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(SAT_TIFFS / f"s1_{dt}_orb{int(sc['relative_orbit'])}_RVI_preview.png")
        plt.close(fig)
        print(f"  S1 {dt} (orb {int(sc['relative_orbit'])}): RVI mean={np.nanmean(rvi):.3f}")

    pd.DataFrame(s1_rows).to_csv(SAT / "perambalur_sentinel1_tiff_manifest.csv", index=False)


def fetch_tnau_dap_pdf() -> None:
    print("[5/5] Downloading official TNAU Perambalur District Agriculture Plan PDF")
    url = "https://agritech.tnau.ac.in/govt_schemes_services/pdf/NADP/15.%20Perambalur%20DAP%20final%20Report%202017-18.pdf"
    dest = TEXT / "tnau_perambalur_dap_2017_18.pdf"
    data = http_get_bytes(url, retries=3, timeout=60)
    assert data[:5] == b"%PDF-", "Downloaded TNAU file does not start with %PDF-"
    assert len(data) > 100_000, f"TNAU PDF unexpectedly small ({len(data)} bytes)"
    dest.write_bytes(data)

    reader = PdfReader(str(dest))
    first_text = (reader.pages[0].extract_text() or "").strip()[:1000]
    meta = {
        "source_id": "TNAU_DAP_PERAMBALUR_2017_18",
        "url": url,
        "local_pdf": str(dest.relative_to(ROOT)),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "page_count": len(reader.pages),
        "page1_excerpt": first_text,
        "leakage_role": "STATIC_REGIONAL_REFERENCE_ONLY_DO_NOT_JOIN_BY_LABEL",
    }
    (TEXT / "tnau_perambalur_dap_2017_18_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    man_path = TEXT / "perambalur_text_source_manifest.csv"
    man_df = pd.read_csv(man_path)
    man_df = man_df[man_df["source_id"] != "TNAU_DAP_PERAMBALUR_2017_18"].copy()
    man_df = pd.concat([man_df, pd.DataFrame([{
        "source_id": "TNAU_DAP_PERAMBALUR_2017_18",
        "name": "TNAU District Agriculture Plan: Perambalur District (2017-18)",
        "url": url,
        "cadence": "static_report",
        "causal_rule": "static_reference_only",
        "allowed_role": "regional_domain_reference_NOT_sample_text",
        "local_file": str(dest.relative_to(ROOT)),
        "fetch_status": "OK_PDF_DOWNLOADED",
    }])], ignore_index=True)
    man_df.to_csv(man_path, index=False)
    print(f"  Saved {dest.relative_to(ROOT)} ({len(data)/1e6:.2f} MB, {len(reader.pages)} pages)")


def main() -> None:
    t0 = time.time()
    fetch_plantvillage_maize()
    fetch_plantdoc_maize()
    stage_existing_local_assets()
    fetch_satellite_tiffs()
    fetch_tnau_dap_pdf()
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
