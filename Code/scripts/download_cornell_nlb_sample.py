"""Stream a sample of Cornell NLB handheld field images from OSF p67rz (arwmy).

Reads images_handheld.tar.gz incrementally over HTTPS so only the requested number
of frames are transferred (full archive is 10.2 GB). Annotation CSVs (7ue84, u6mfb)
reference OSF's Google Drive provider, which returned HTTP 404 via Waterbutler on
2026-12-22, so is_severity_label is recorded as False until paired annotations are
available.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "Data" / "Raw" / "Cornell_NLB_Handheld_Sample"
GIT_DIR = ROOT / "Data" / "Image" / "Cornell_NLB_Sample"
META_CSV = ROOT / "Data" / "Metadata" / "cornell_nlb_handheld_sample_manifest.csv"
ARWMY_URL = "https://osf.io/download/arwmy/"


def _dms(v) -> float:
    return float(v[0]) + float(v[1]) / 60.0 + float(v[2]) / 3600.0


def compute_dhash64(im: Image.Image) -> str:
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    val = 0
    for b in (g[:, 1:] > g[:, :-1]).flatten():
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--git-sample", type=int, default=15)
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GIT_DIR.mkdir(parents=True, exist_ok=True)
    META_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    with requests.get(ARWMY_URL, stream=True, timeout=(20, 60), allow_redirects=True) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if not member.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_bytes = fobj.read()
                sha = hashlib.sha256(raw_bytes).hexdigest()
                fname = Path(member.name).name
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    ex = im.getexif()
                    dt = str(ex.get(306, "") or "")
                    gps = ex.get_ifd(34853)
                    has_gps = bool(gps and 2 in gps and 4 in gps)
                    lat = round(_dms(gps[2]) * (-1 if str(gps.get(1, "N")) == "S" else 1), 6) if has_gps else None
                    lon = round(_dms(gps[4]) * (-1 if str(gps.get(3, "E")) == "W" else 1), 6) if has_gps else None
                    im_r = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = im_r.size
                    dh = compute_dhash64(im_r)
                    out_raw = RAW_DIR / Path(fname).with_suffix(".jpg").name
                    im_r.resize((224, 224), Image.Resampling.LANCZOS).save(out_raw, format="JPEG", quality=92)
                    in_git = len(rows) < args.git_sample
                    if in_git:
                        im_git = im_r.copy()
                        im_git.thumbnail((512, 512), Image.Resampling.LANCZOS)
                        im_git.save(GIT_DIR / Path(fname).with_suffix(".jpg").name, format="JPEG", quality=85, optimize=True)
                rows.append({
                    "orig_filename": fname,
                    "tar_path": member.name,
                    "orig_w": w, "orig_h": h, "orig_size_bytes": len(raw_bytes),
                    "has_exif_gps": has_gps, "exif_lat": lat, "exif_lon": lon, "exif_datetime": dt,
                    "local_224_path": str(out_raw.relative_to(ROOT)),
                    "in_git_sample": in_git,
                    "sha256_orig": sha, "dhash64_hex": dh,
                    "track": "Track 1 - Cornell NLB Cross-Site Sample (US)",
                    "is_severity_label": False,
                    "source": "OSF_p67rz_arwmy_Cornell_NLB_Handheld_BMC2018",
                })
                if len(rows) % 10 == 0 or len(rows) >= args.n:
                    print(f"  Streamed {len(rows)}/{args.n} ({time.time() - t0:.1f}s)")
                if len(rows) >= args.n:
                    break

    pd.DataFrame(rows).to_csv(META_CSV, index=False)
    print(f"Saved {len(rows)} entries -> {META_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
