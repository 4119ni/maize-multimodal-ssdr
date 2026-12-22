"""Download ALL 1,077 real CD&S/Dataset_Severity field maize photos via OSF REST API v2 (https://osf.io/s6ru5/).

Why OSF API instead of Drive CLI:
- Zero Drive shared-project rate-limit throttling.
- Same official Purdue CD&S archive (Ahmad et al. 2021, arXiv:2110.12084; 1,077 NLS severity photos).
- Streams each original JPEG in memory, extracts exact EXIF GPS (lat, lon) + DateTime + Make/Model,
  computes exact SHA-256 of the raw bytes and perceptual dHash64 for leakage-free deduplication,
  saves ONLY the 224x224 RGB JPEG to gitignored Data/Raw/CD&S_Severity_All_224/ (~20 MB total!),
  and writes the complete tracked manifest to Data/Metadata/cds_all_1077_manifest.csv.
- Resumable: skips any image already saved cleanly locally.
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
OUT_DIR = ROOT / "Data" / "Raw" / "CD&S_Severity_All_224"
META_CSV = ROOT / "Data" / "Metadata" / "cds_all_1077_manifest.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
META_CSV.parent.mkdir(parents=True, exist_ok=True)

OSF_FOLDERS = {
    "one": (1, "https://api.osf.io/v2/nodes/s6ru5/files/osfstorage/61070c39904bff01039b2f1a/"),
    "two": (2, "https://api.osf.io/v2/nodes/s6ru5/files/osfstorage/61070c3bb2d3320118ffb21d/"),
    "three": (3, "https://api.osf.io/v2/nodes/s6ru5/files/osfstorage/61070c3d7c8354011582417c/"),
    "four": (4, "https://api.osf.io/v2/nodes/s6ru5/files/osfstorage/61070c40904bff01049b3a4f/"),
    "five": (5, "https://api.osf.io/v2/nodes/s6ru5/files/osfstorage/61070c42904bff01049b3a56/"),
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


def list_osf_folder(url: str) -> list[dict]:
    items = []
    nxt = f"{url}?page[size]=100"
    while nxt:
        r = requests.get(nxt, timeout=30)
        r.raise_for_status()
        js = r.json()
        for d in js.get("data", []):
            a = d.get("attributes", {})
            if a.get("kind") == "file":
                items.append({
                    "osf_id": d.get("id", ""),
                    "name": a.get("name", ""),
                    "size": int(a.get("size") or 0),
                    "sha256_osf": (a.get("extra", {}).get("hashes", {}) or {}).get("sha256", ""),
                    "download_url": d.get("links", {}).get("download", ""),
                })
        nxt = (js.get("links") or {}).get("next")
    return items


def fetch_one(task: dict) -> dict | None:
    cls_name = task["class_name"]
    grade_1_5 = task["grade_1_5"]
    fname = task["name"]
    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    dest = OUT_DIR / cls_name / Path(fname).with_suffix(".jpg").name
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Retry transient HTTP errors up to 4 times
    raw = None
    for attempt in range(4):
        try:
            r = requests.get(task["download_url"], timeout=60)
            r.raise_for_status()
            raw = r.content
            break
        except Exception:
            if attempt == 3:
                return None
            time.sleep(1.5 * (attempt + 1))

    sha_orig = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(io.BytesIO(raw))
        orig_w, orig_h = im.size
        has_gps, lat, lon, dt = extract_exif(im)
        im = ImageOps.exif_transpose(im).convert("RGB")
        dhash = compute_dhash64(im)
        im_224 = im.resize((224, 224), Image.Resampling.BICUBIC)
        im_224.save(dest, format="JPEG", quality=92)
    except Exception:
        return None

    return {
        "class_name": cls_name,
        "grade_1_5": grade_1_5,
        "grade_0_4": grade_1_5 - 1,
        "osf_id": task["osf_id"],
        "orig_filename": fname,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "orig_size_bytes": len(raw),
        "has_exif_gps": has_gps,
        "exif_lat": lat,
        "exif_lon": lon,
        "exif_datetime": dt,
        "local_224_path": str(dest.relative_to(ROOT)),
        "sha256_orig": sha_orig,
        "dhash64_hex": dhash,
        "source": "OSF_s6ru5_CDS_Purdue_Dataset_Severity",
    }


def main() -> None:
    t0 = time.time()
    tasks = []
    for cls_name, (g, url) in OSF_FOLDERS.items():
        files = list_osf_folder(url)
        print(f"OSF Dataset_Severity/{cls_name} (grade {g}): {len(files)} files")
        for f in files:
            tasks.append({**f, "class_name": cls_name, "grade_1_5": g})
    print(f"Total OSF CD&S severity images queued: {len(tasks)}")

    # Support resuming existing manifest entries if file already on disk
    existing = {}
    if META_CSV.exists():
        edf = pd.read_csv(META_CSV)
        for _, row in edf.iterrows():
            lp = ROOT / str(row["local_224_path"])
            if lp.exists() and lp.stat().st_size > 500:
                existing[(row["class_name"], row["orig_filename"])] = row.to_dict()
        print(f"Resuming: {len(existing)} already downloaded locally.")

    todo = [t for t in tasks if (t["class_name"], t["name"]) not in existing]
    rows = list(existing.values())
    failed = 0
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(fetch_one, t) for t in todo]
            for idx, fu in enumerate(as_completed(futs), 1):
                res = fu.result()
                if res:
                    rows.append(res)
                else:
                    failed += 1
                if idx % 100 == 0 or idx == len(todo):
                    pd.DataFrame(rows).to_csv(META_CSV, index=False)
                    print(f"  Progress: {len(rows)}/{len(tasks)} saved (failed={failed}, {time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows).sort_values(["grade_1_5", "orig_filename"]).reset_index(drop=True)
    df.to_csv(META_CSV, index=False)
    print(
        f"\nDONE in {time.time()-t0:.1f}s! Saved {len(df)} photos -> {META_CSV}\n"
        f"  Unique SHA-256: {df['sha256_orig'].nunique()} | Unique dHash64: {df['dhash64_hex'].nunique()}\n"
        f"  EXIF GPS present: {int(df['has_exif_gps'].sum())}/{len(df)}\n"
        f"  Lat range: [{df['exif_lat'].min()}, {df['exif_lat'].max()}] | Lon range: [{df['exif_lon'].min()}, {df['exif_lon'].max()}]\n"
        f"  Class counts: {df['grade_1_5'].value_counts().sort_index().to_dict()}\n"
        f"  Failed: {failed}"
    )


if __name__ == "__main__":
    main()
