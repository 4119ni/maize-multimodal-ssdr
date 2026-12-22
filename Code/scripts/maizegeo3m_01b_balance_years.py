"""Supplement MaizeGeo3M with year-balanced 2019-2023 Zea mays and Mycosarcoma maydis records.

Stage 1 sorted iNaturalist descending by observed_on, which packed host_zea_mays and
corn_smut into 2024-2025 while foliar_fungal spanned 2018-2025. Without year matching,
a model could exploit calendar year as a shortcut. This script adds up to 20 research-grade
records per year (2019-2023) for both cohorts into maizegeo3m_images_manifest.csv.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from scripts.maizegeo3m_01_fetch_images import (
    MANIFEST,
    SAMPLE_IMG,
    _download_one,
    _spatial_block,
    fetch_inat_records,
)


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(MANIFEST)
    existing_ids = set(df["sample_id"].tolist())
    existing_shas = set(df["sha256"].tolist())

    # Target per-year matching counts aligned with foliar_fungal (2019-2023)
    new_recs = []
    for yr in [2019, 2020, 2021, 2022, 2023]:
        for cohort, taxon_name, tid, cap in [
            ("host_zea_mays", "Zea mays", 48448, 22),
            ("corn_smut", "Mycosarcoma maydis", 1409663, 18),
        ]:
            cur_n = int(((df["cohort"] == cohort) & (df["year"] == yr)).sum())
            need = max(0, cap - cur_n)
            if need == 0:
                continue
            extra = {
                "quality_grade": "research",
                "d1": f"{yr}-01-01",
                "d2": f"{yr}-12-31",
                "order_by": "id",
            }
            got = fetch_inat_records(tid, cohort, taxon_name, max_n=need + 10, extra_params=extra)
            kept = [r for r in got if r["sample_id"] not in existing_ids][:need]
            new_recs.extend(kept)
            print(f"  {yr} {cohort:15s}: have={cur_n:2d}, fetched={len(kept):2d}")
            time.sleep(0.3)

    if not new_recs:
        print("Already balanced; nothing to add.")
        return

    print(f"Downloading {len(new_recs)} year-balancing photos...")
    dl_rows = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_download_one, r) for r in new_recs]
        for i, fut in enumerate(as_completed(futs), 1):
            dl_rows.append(fut.result())
            if i % 50 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)}")

    ndf = pd.DataFrame(dl_rows)
    ndf = ndf[ndf["dl_status"].str.startswith("OK")].copy()
    ndf = ndf[~ndf["sha256"].isin(existing_shas)].drop_duplicates("sha256").drop_duplicates("sample_id").copy()
    dt = pd.to_datetime(ndf["observed_on"], errors="coerce")
    ndf = ndf[dt.notna() & (dt >= "2018-01-01") & (dt <= "2025-12-31")].copy()
    dt = pd.to_datetime(ndf["observed_on"])
    ndf["observed_on"] = dt.dt.strftime("%Y-%m-%d")
    ndf["year"] = dt.dt.year
    ndf["month"] = dt.dt.month
    ndf["doy"] = dt.dt.dayofyear
    ndf["spatial_block_2deg"] = [_spatial_block(la, lo, 2.0) for la, lo in zip(ndf["lat"], ndf["lon"])]
    ndf["env_grid_key"] = [f"{round(la, 1):.1f}_{round(lo, 1):.1f}_{yr}" for la, lo, yr in zip(ndf["lat"], ndf["lon"], ndf["year"])]
    ndf["in_git_sample"] = False

    merged = pd.concat([df, ndf], ignore_index=True).drop_duplicates("sample_id").drop_duplicates("sha256").reset_index(drop=True)
    merged.to_csv(MANIFEST, index=False)
    print(f"Updated {MANIFEST.relative_to(ROOT)}: {len(df)} -> {len(merged)} unique photos in {time.time()-t0:.1f}s")
    print(pd.crosstab(merged["year"], merged["cohort"]))


if __name__ == "__main__":
    main()
