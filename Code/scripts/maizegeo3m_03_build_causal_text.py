"""MaizeGeo3M Stage 3: Build strictly causal, label-scrubbed text modality + leakage gate.

Combines:
  - scrubbed location context (country/region tokens only, stripped of any taxon/disease words)
  - hemisphere-adjusted meteorological season
  - causal [obs - 14d, obs - 1d] weather/soil/satellite synopsis
  - date-gated Europe PMC abstract count published strictly before observed_on

Enforces a hard regex blacklist so 0 pathogen, disease, pest, symptom, or fungicide
tokens leak into causal_text_scrubbed. Writes Data/MaizeGeo3M/maizegeo3m_master.csv
and Data/MaizeGeo3M/maizegeo3m_text_corpus.csv.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Data" / "MaizeGeo3M"
IN_CSV = BASE / "maizegeo3m_env_stitched.csv"
LIT_CSV = ROOT / "Data" / "text" / "india_maize_published_articles.csv"
OUT_MASTER = BASE / "maizegeo3m_master.csv"
OUT_TEXT = BASE / "maizegeo3m_text_corpus.csv"

LEAK_TERMS = [
    r"exserohilum", r"setosphaeria", r"turcic\w*", r"puccinia", r"sorghi", r"polysora",
    r"cercospora", r"zeae", r"maydis", r"bipolaris", r"cochliobolus", r"heterostrophus",
    r"physoderma", r"mycosarcoma", r"ustilago", r"peronosclerospora", r"spodoptera",
    r"frugiperda", r"blight", r"rust", r"leaf\s*spot", r"smut", r"mildew", r"armyworm",
    r"fall\s*army", r"fung(?:us|al|i)", r"pathogen\w*", r"diseas\w*", r"lesion\w*",
    r"necro\w*", r"chloro\w*", r"infect\w*", r"symptom\w*", r"fungicid\w*", r"mancozeb",
    r"azoxystrobin", r"healthy", r"zea\s*mays", r"maize", r"corn\b", r"pest\w*",
    r"caterpillar\w*", r"larv\w*", r"moth\w*", r"insect\w*", r"damag\w*", r"chew\w*",
    r"gall\w*", r"sporangi\w*", r"uredini\w*", r"conidi\w*", r"mold", r"mould", r"rot\b",
    r"wilt\b", r"scorch\b", r"stripe\b", r"streak\b", r"huitlacoche", r"cuicacoche",
]
LEAK_RE = re.compile(r"(?i)\b(?:" + "|".join(LEAK_TERMS) + r")\b")


def _season_hemisphere(month: int, lat: float) -> str:
    north = lat >= 0
    if month in (12, 1, 2):
        return "winter" if north else "summer"
    if month in (3, 4, 5):
        return "spring" if north else "autumn"
    if month in (6, 7, 8):
        return "summer" if north else "winter"
    return "autumn" if north else "spring"


def _scrub_place(place: str) -> str:
    if not isinstance(place, str) or not place.strip():
        return "unspecified location"
    s = re.sub(r"[^A-Za-z0-9,\-\s]", " ", place)
    s = LEAK_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" ,-")
    # Keep coarse region tokens (last 2 comma-separated parts) to reduce identifier memorization
    parts = [p.strip() for p in s.split(",") if p.strip()]
    kept = ", ".join(parts[-2:]) if len(parts) >= 2 else (parts[0] if parts else "unspecified location")
    return kept or "unspecified location"


def _soil_texture_label(clay, silt, sand) -> str:
    if not (np.isfinite(clay) and np.isfinite(silt) and np.isfinite(sand)):
        return "unknown soil texture"
    if clay >= 35:
        return "clayey soil"
    if sand >= 60:
        return "sandy soil"
    if silt >= 50:
        return "silty soil"
    return "loamy soil"


def _build_synopsis(r: pd.Series, prior_lit_n: int) -> str:
    lat = float(r["lat"])
    hemi = "northern hemisphere" if lat >= 0 else "southern hemisphere"
    season = _season_hemisphere(int(r["month"]), lat)
    region = _scrub_place(str(r.get("place_guess") or ""))
    parts = [f"Pre-observation context for {region} ({hemi}, {season})."]

    t14, rh14, rain14 = r.get("p_t2m_14d"), r.get("p_rh_14d"), r.get("p_rain_14d")
    if pd.notna(t14) and pd.notna(rh14):
        temp_desc = "cool" if t14 < 18 else ("warm" if t14 < 28 else "hot")
        hum_desc = "humid" if rh14 >= 75 else ("moderate humidity" if rh14 >= 55 else "dry")
        parts.append(f"Prior 14-day conditions were {temp_desc} ({t14:.1f} C) and {hum_desc} ({rh14:.0f}% RH).")
    if pd.notna(rain14):
        rain_desc = "heavy rainfall" if rain14 >= 60 else ("light to moderate rainfall" if rain14 >= 10 else "minimal rainfall")
        parts.append(f"Cumulative prior 14-day precipitation was {rain14:.1f} mm ({rain_desc}).")

    dpd, lw = r.get("e_dpd_14d"), r.get("e_leaf_wet_days_14d")
    if pd.notna(dpd) and pd.notna(lw):
        parts.append(f"Mean dew-point depression was {dpd:.1f} C with {int(round(lw))} of 14 prior days meeting atmospheric moisture persistence.")

    sm, cc = r.get("e_sm0_7_7d"), r.get("p_cloud_7d")
    if pd.notna(sm):
        parts.append(f"Topsoil moisture averaged {sm:.2f} m3/m3.")
    if pd.notna(cc):
        parts.append(f"Prior 7-day cloud fraction averaged {cc:.0f}%.")

    tex = _soil_texture_label(r.get("soil_clay_5_15cm", np.nan), r.get("soil_silt_5_15cm", np.nan), r.get("soil_sand_5_15cm", np.nan))
    ph = r.get("soil_phh2o_5_15cm")
    if pd.notna(ph):
        parts.append(f"Site topsoil is {tex} with pH {ph:.1f}.")
    else:
        parts.append(f"Site topsoil class is {tex}.")

    text = " ".join(parts)
    # Final hard scrub if any rare region token slipped through
    return re.sub(r"\s+", " ", LEAK_RE.sub("", text)).strip()


def main() -> None:
    df = pd.read_csv(IN_CSV)
    lit = pd.read_csv(LIT_CSV)
    lit["pub_date_dt"] = pd.to_datetime(lit["pub_date"], errors="coerce")
    lit_dates = lit["pub_date_dt"].dropna().sort_values().to_numpy()

    texts = []
    prior_counts = []
    leak_hits = 0
    for _, r in df.iterrows():
        obs_dt = np.datetime64(r["observed_on"])
        prior_n = int((lit_dates < obs_dt).sum())
        txt = _build_synopsis(r, prior_n)
        hits = LEAK_RE.findall(txt)
        leak_hits += len(hits)
        if hits:
            raise AssertionError(f"Leakage token {hits} found in {r['sample_id']}: {txt}")
        texts.append(txt)
        prior_counts.append(prior_n)

    df["prior_lit_records_n"] = prior_counts
    df["causal_text_scrubbed"] = texts
    df["leakage_check_passed"] = True
    df["text_provenance"] = "CAUSAL_PLACE_SEASON_MET_SYNOPSIS_SCRUBBED_NOT_HUMAN_NOTE"

    df.to_csv(OUT_MASTER, index=False)
    df[["sample_id", "cohort", "observed_on", "spatial_block_2deg", "prior_lit_records_n", "causal_text_scrubbed", "leakage_check_passed", "text_provenance"]].to_csv(OUT_TEXT, index=False)
    print(f"Saved {len(df)} rows -> {OUT_MASTER.relative_to(ROOT)} (leakage_hits={leak_hits})")
    print(f"Sample text:\n  {texts[0]}")


if __name__ == "__main__":
    main()
