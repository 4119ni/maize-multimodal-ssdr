"""Generate Notebook 05 summarizing the real-data SSDR applications.

Outputs:
  Colab/05_Real_India_Maize_Application/05_real_india_maize_ssdr_application.ipynb
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbformat.validator import normalize

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "Colab" / "05_Real_India_Maize_Application"
NB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = NB_DIR / "05_real_india_maize_ssdr_application.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3 (maize_env)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"name": "05_real_india_maize_ssdr_application.ipynb", "provenance": []},
    }

    nb.cells = [
        md("""
# 05 - Maize Multimodal SSDR: Real-Data Walkthrough

Inspects saved outputs from the three decoupled pipelines in `Code/scripts/`:

| Pipeline | Data | Scope |
| --- | --- | --- |
| App 1 | Purdue `CD&S/Dataset_Severity` (OSF `s6ru5`; Northern Leaf Spot grades 1-5) | `n=100` pilot and full `n=1,074` unique archive (`40.472947-40.473206 N, -86.993142 to -86.993033 W`, dates `2020-07-15` and `2020-07-19`) |
| App 2 | Perambalur 4-API (`NASA POWER`, `ERA5-Land`, `NASA SoilWet/Cloud/PAR`, `SoilGrids 250 m WCS`) + Sentinel-1/2 | `2021-2025` weather/soil series forecasting a 7-day leaf-wetness risk proxy (not field severity) |
| App 3 | 60 Europe PMC maize-disease abstracts + IMD GKMS Bulletin No. `75/2026` + iNaturalist/GBIF audit | `all-MiniLM-L6-v2` retrieval, keyword leakage screening, presence-only API counts |

Notes on fixes applied during development:
- Drive `CD&S/Dataset_Severity` uses word folder names (`one..five`).
- Legacy Drive `locations.csv` and `NASA_POWER/*` point to Andhra Pradesh and are quarantined.
- ISRIC SoilGrids WCS returns `0` for urban/water nodata; `raw_val <= 0` is imputed to `bbox_mean` with `is_bbox_mean_fallback`.
- Tree baselines run in `Code/baselines/_tree_worker.py` to avoid macOS `libomp` crashes when importing `torch` alongside `xgboost`/`lightgbm`/`catboost`.
- App 1's initial 60/20/20 MLP pinched CLM thresholds and predicted only G1/G5; fixed with wider initial cutpoints `[-1.8, -0.6, 0.6, 1.8]`, PCA + L2 proportional-odds regression, and grouped 5-fold CV.
        """),

        code("""
import json, platform, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

cwd = Path.cwd().resolve()
ROOT = next((p for p in [cwd, *cwd.parents] if (p / "Code" / "src" / "ssdr").exists()), cwd)
if str(ROOT / "Code" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code" / "src"))

DATA = ROOT / "Data"
METRICS = ROOT / "Experiments" / "metrics"
PREDS = ROOT / "Experiments" / "predictions"
FIGS = ROOT / "Experiments" / "figures"

print(f"Python {platform.python_version()} ({platform.machine()}) | root={ROOT}")
for rel in [
    "Data/Metadata/perambalur_grid.csv",
    "Data/Metadata/cds_real_sample_manifest.csv",
    "Data/Metadata/cds_all_1077_manifest.csv",
    "Data/Weather/Perambalur_NASA_POWER_daily.csv",
    "Data/Weather/perambalur_era5_openmeteo_daily.csv",
    "Data/Soil/perambalur_soilgrids_summary.csv",
    "Data/satellite/perambalur_sentinel2_44pkt_fullyear_scenes.csv",
    "Data/satellite/perambalur_sentinel1_rtc_scenes.csv",
    "Data/text/india_maize_published_articles.csv",
    "Data/text/imd_gkms_perambalur_latest.txt",
]:
    p = ROOT / rel
    status = f"{p.stat().st_size/1024:.1f} KB" if p.exists() else "MISSING"
    print(f"  {rel:60s} {status}")
"""),

        md("""
## 1. Coordinate & Soil Closure Checks

Confirms `perambalur_grid.csv` stays inside `10.90-11.50 N, 78.67-79.50 E`, inspects `0-30 cm` SoilGrids texture sums after urban-zero masking, and checks the 100-photo CD&S pilot manifest.
        """),

        code("""
grid = pd.read_csv(DATA / "Metadata" / "perambalur_grid.csv")
soil = pd.read_csv(DATA / "Soil" / "perambalur_soilgrids_summary.csv")
cds = pd.read_csv(DATA / "Metadata" / "cds_real_sample_manifest.csv")

assert grid["latitude"].between(10.90, 11.50).all()
assert grid["longitude"].between(78.67, 79.50).all()
print(grid[["point_id", "block", "type", "latitude", "longitude", "agro_climatic_zone_kvk"]].to_string(index=False))

print("\\nSoilGrids 0-30 cm depth-weighted summary:")
print(soil[["point_id", "block", "is_bbox_mean_fallback", "soil_clay_0_30cm", "soil_silt_0_30cm",
            "soil_sand_0_30cm", "soil_phh2o_0_30cm", "soil_soc_0_30cm", "soil_texture_sum_pct"]].to_string(index=False))

print(f"\\nCD&S pilot: n={len(cds)}, unique_sha256={cds['sha256_orig'].nunique()}, unique_dhash={cds['dhash64_hex'].nunique()}, exif_gps={int(cds['has_exif_gps'].sum())}/{len(cds)}")
"""),

        md("""
## 2. App 1: Purdue CD&S Pilot (`n=100`, 5-Fold Group CV)

Combines RGB/HSV leaf traits (excess green, green fraction, chlorotic fraction, necrotic fraction) via cubic B-splines with frozen `ResNet-18`, `EfficientNet-B0`, and `ViT-Tiny` embeddings through `PostHocOrthogonalizer` and `CumulativeLinkHead`.
        """),

        code("""
app1_sum = json.loads((METRICS / "app1_real_cds_summary.json").read_text())
app1_models = pd.read_csv(METRICS / "app1_real_cds_all_models.csv")
app1_preds = pd.read_csv(PREDS / "app1_real_cds_test_predictions.csv")

print(app1_sum["provenance"])
print("CV:", app1_sum["cv_scheme"])
print(f"PHO residual={app1_sum['max_pho_residual']:.2e} | inv_err={app1_sum['max_pho_invariance_err']:.2e}")
print("Variance share (%):", app1_sum["variance_attribution_pct"])
print("\\nMean pixel traits by grade:")
print(app1_preds.groupby("grade_1_5")[["exg_mean", "chlorotic_frac", "necrotic_frac", "pred_mean_grade_1_5"]].mean().round(4))

fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), dpi=130)
for g in range(1, 6):
    sub = cds[cds["grade_1_5"] == g]
    p = ROOT / sub.iloc[0]["local_224_path"]
    if p.exists():
        axes[g - 1].imshow(Image.open(p).convert("RGB"))
    axes[g - 1].set_title(f"G{g} ({sub.iloc[0]['orig_filename']})", fontsize=8.5)
    axes[g - 1].axis("off")
fig.suptitle("CD&S Dataset_Severity samples (NLS grades 1-5)", fontsize=10.5)
plt.tight_layout()
plt.show()
"""),

        code("""
display_cols = ["model", "nll", "rps", "brier", "ece", "qwk", "acc", "mae"]
print(app1_models[display_cols].sort_values("qwk", ascending=False).to_string(index=False))
print("\\nPredicted grade counts (MM PHO + TS):", app1_preds["pred_grade_1_5"].value_counts().sort_index().to_dict())
print("\\nHighest epistemic variance leaves:")
print(app1_preds.sort_values("epistemic_var", ascending=False)[
    ["orig_filename", "grade_1_5", "pred_grade_1_5", "pred_mean_grade_1_5", "aleatoric_var", "epistemic_var", "abs_err"]
].head(5).to_string(index=False))

fig_a1 = Image.open(FIGS / "fig_app1_real_cds_all_models.png")
plt.figure(figsize=(13.5, 8.8), dpi=130)
plt.imshow(fig_a1)
plt.axis("off")
plt.tight_layout()
plt.show()
"""),

        md("""
### Quick `PostHocOrthogonalizer` Check on CD&S Leaf Traits

Verifies that projecting a correlated score orthogonal to `[1, X]` drives `max |X^T eta_perp|` near zero while keeping total predictions intact.
        """),

        code("""
import torch
from ssdr import BSplineBasis, PostHocOrthogonalizer

c_vals = app1_preds[["chlorotic_frac", "necrotic_frac"]].to_numpy(dtype=np.float32)
c_z = (c_vals - c_vals.mean(axis=0)) / (c_vals.std(axis=0) + 1e-6)
B_chl, _ = BSplineBasis(n_basis=6, degree=3).fit_transform(c_z[:, 0])
B_nec, _ = BSplineBasis(n_basis=6, degree=3).fit_transform(c_z[:, 1])
X_real = torch.tensor(np.hstack([np.ones((len(c_z), 1)), c_z, B_chl, B_nec]), dtype=torch.float32)

torch.manual_seed(42)
eta_raw = torch.tensor(c_z[:, 1:2] * 1.4, dtype=torch.float32) + 0.5 * torch.randn(len(c_z), 1)
pho = PostHocOrthogonalizer(n_struct=X_real.shape[1], n_params=1, ridge_eps=1e-8)
pho.update(X_real, eta_raw)
pho.solve()
eta_tot, _, eta_perp = pho.decompose(X_real, torch.zeros(X_real.shape[1]), eta_raw)
print(f"X shape: {tuple(X_real.shape)}")
print(f"Before PHO max |X^T eta_raw|:  {float((X_real.T @ eta_raw).abs().max()):.4f}")
print(f"After  PHO max |X^T eta_perp|: {float((X_real.T @ eta_perp.unsqueeze(-1)).abs().max()):.2e}")
print(f"Reconstruction max abs err:    {float((eta_raw.squeeze(-1) - eta_tot).abs().max()):.2e}")
"""),

        md("""
## 3. App 2: Perambalur 4-API Leaf-Wetness Risk (2021-2025)

Merges NASA POWER AG, Open-Meteo ERA5-Land, NASA POWER `GWETTOP`/`GWETROOT`/`CLOUD_AMT`/`PAR`, and SoilGrids 250 m WCS. Split: train `2021-2023`, val `2024`, test `2025`. Target counts future 7-day days with `T - Tdew <= 4 C`, `RH >= 80%`, or `rain >= 3 h` (atmospheric proxy, not field disease). Note: the initial 1,000-scene Sentinel-2 snapshot capped each year at 200 scenes (mostly Jun-Dec); Section 5 shows the full paginated Jan-Dec `44PKT` catalog.
        """),

        code("""
nasa = pd.read_csv(DATA / "Weather" / "Perambalur_NASA_POWER_daily.csv", parse_dates=["date"])
era5 = pd.read_csv(DATA / "Weather" / "perambalur_era5_openmeteo_daily.csv", parse_dates=["date"])
s2_cat = pd.read_csv(DATA / "satellite" / "perambalur_sentinel2_stac_scenes.csv", parse_dates=["date"])
s2_ndvi = pd.read_csv(DATA / "satellite" / "perambalur_sentinel2_ndvi_evi_samples.csv", parse_dates=["date"])

print(f"NASA POWER: {len(nasa)} rows, missing={int(nasa.isna().sum().sum())}, {nasa['date'].min().date()}..{nasa['date'].max().date()}")
print("ERA5-Land target 0..7 counts:", era5["target_leaf_wet_days_next7d"].dropna().astype(int).value_counts().sort_index().to_dict())
print(f"S2 Jun-Dec snapshot: {len(s2_cat)} scenes, >40% cloud={100*(s2_cat['cloud_cover_pct']>40).mean():.1f}%")
print(f"S2 44PKT clear patches: {len(s2_ndvi)} across {s2_ndvi['date'].nunique()} dates")
print(s2_ndvi.groupby("date")[["cloud_cover_pct", "ndvi_50m_mean", "evi_50m_mean"]].mean().round(3).to_string())
"""),

        code("""
app2_sum = json.loads((METRICS / "app2_real_perambalur_summary.json").read_text())
app2_ord = pd.read_csv(METRICS / "app2_real_perambalur_ordinal_metrics.csv")
app2_cnt = pd.read_csv(METRICS / "app2_real_perambalur_count_metrics.csv")
app2_pred = pd.read_csv(PREDS / "app2_real_perambalur_2025_predictions.csv", parse_dates=["date"])

print(f"Merged N={app2_sum['n_total']}, features={app2_sum['n_features']}, train={app2_sum['n_train_2021_2023']}, val={app2_sum['n_val_2024']}, test={app2_sum['n_test_2025']}")
print("\\nCount 0-7 (2025 test):")
print(app2_cnt.sort_values("crps_bb").to_string(index=False))
print("\\nOrdinal 0-4 (2025 test):")
print(app2_ord.sort_values("nll").to_string(index=False))

std_tot = np.sqrt(np.clip(app2_pred["aleatoric_var"] + app2_pred["epistemic_var"], 0, None))
lo90 = np.clip(app2_pred["pred_wet_days_bb_mean"] - 1.64 * std_tot, 0, 7)
hi90 = np.clip(app2_pred["pred_wet_days_bb_mean"] + 1.64 * std_tot, 0, 7)
cov90 = float(((app2_pred["y_wet_days_true"] >= lo90) & (app2_pred["y_wet_days_true"] <= hi90)).mean())
print(f"\\nBeta-Binomial 90% band empirical coverage (2025): {100*cov90:.1f}%")

fig_a2 = Image.open(FIGS / "fig_app2_real_perambalur_multiapi.png")
plt.figure(figsize=(13.5, 8.6), dpi=130)
plt.imshow(fig_a2)
plt.axis("off")
plt.tight_layout()
plt.show()
"""),

        md("""
## 4. App 3: Europe PMC Corpus & Live IMD Bulletin

Indexes 60 maize-disease Europe PMC abstracts and IMD GKMS Perambalur Bulletin No. `75/2026` (`18.12.2026`, Rice and Cattle) with `sentence-transformers/all-MiniLM-L6-v2` and tags treatment-heavy abstracts as `STATIC_RESEARCH_KB_ONLY`.
        """),

        code("""
app3_sum = json.loads((METRICS / "app3_real_nlp_summary.json").read_text())
app3_arts = pd.read_csv(METRICS / "app3_real_nlp_indexed_articles.csv")
imd_txt = (DATA / "text" / "imd_gkms_perambalur_latest.txt").read_text(encoding="utf-8")

print(f"Encoder: {app3_sum['encoder']} | articles={app3_sum['n_published_articles']}")
print("Topics:", app3_sum["topic_counts"])
print("Leakage flags:", app3_sum["leakage_class_counts"])
print("\\nTop-2 retrieval hits:")
for q, hits in app3_sum["top_semantic_retrieval"].items():
    print(f"\\n  {q}")
    for h in hits[:2]:
        print(f"    [{h['cosine_sim']:.3f}] ({h['pub_year']}) {h['title']}")

print("\\nIMD bulletin excerpt:")
print(imd_txt.strip()[:600])

fig_a3 = Image.open(FIGS / "fig_app3_real_nlp_corpus.png")
plt.figure(figsize=(14.0, 4.4), dpi=130)
plt.imshow(fig_a3)
plt.axis("off")
plt.tight_layout()
plt.show()
"""),

        md("""
## 5. Sentinel-1 SAR vs. Full-Year Sentinel-2, iNat/GBIF Audit & Full CD&S (`1,074` Unique, Nested CV)
        """),

        code("""
sar_sum_p = METRICS / "app2_sar_fusion_summary.json"
if sar_sum_p.exists():
    ss = json.loads(sar_sum_p.read_text())
    ab = ss["ablation"]
    print(f"S1-RTC: {ss['n_s1_rtc_scenes_2021_2025']} scenes, {ss['n_s1_sar_patch_rows']} rows ({ss['n_s1_sar_dates']} dates)")
    print(f"S2 44PKT Jan-Dec: {ss['n_s2_44pkt_fullyear_scenes']} scenes, >40% cloud={ss['s2_44pkt_pct_cloudy_gt40']}%, <20% clear={ss['s2_44pkt_pct_clear_lt20']}%")
    print(f"SAR ablation SSDR BB CRPS: {ab['NoSAR_4API']['count_ssdr_bb_5seed']['crps_bb']:.4f} -> {ab['WithSAR_5API']['count_ssdr_bb_5seed']['crps_bb']:.4f}")
    print(f"SAR ablation SSDR CLM NLL: {ab['NoSAR_4API']['ordinal_ssdr_5seed_ts']['nll']:.4f} -> {ab['WithSAR_5API']['ordinal_ssdr_5seed_ts']['nll']:.4f}")
    fig_s = Image.open(FIGS / "fig_app2_sentinel1_sar_vs_optical.png")
    plt.figure(figsize=(13.8, 8.6), dpi=130)
    plt.imshow(fig_s)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

bio_p = DATA / "Metadata" / "public_gps_photo_api_audit.csv"
if bio_p.exists():
    print("\\niNaturalist / GBIF presence-only audit:")
    print(pd.read_csv(bio_p).to_string(index=False))

c1077_p = METRICS / "app1_real_cds_1077_summary.json"
if c1077_p.exists():
    cs = json.loads(c1077_p.read_text())
    print(f"\\nCD&S full archive: n={cs['n_sha256_unique']} unique, {cs['n_dhash_groups']} dHash groups, EXIF GPS {cs['exif_gps_present']}/{cs['n_sha256_unique']}")
    print("GPS bounds:", cs["exif_lat_range"], cs["exif_lon_range"])
    print("MM_LeafColor+Fused3_PHO_NestedTS:", cs["mm_fused3_metrics"], f"PHO res={cs['max_pho_residual_mm_fused3']:.2e}")
    print(pd.read_csv(METRICS / "app1_real_cds_1077_all_models.csv").sort_values("qwk", ascending=False).to_string(index=False))
    fig_c = Image.open(FIGS / "fig_app1_real_cds_1077_nested.png")
    plt.figure(figsize=(13.8, 8.8), dpi=130)
    plt.imshow(fig_c)
    plt.axis("off")
    plt.tight_layout()
    plt.show()
"""),

        md("""
## 6. Next Steps

- Paired bootstrap CIs and Diebold-Mariano tests on saved CSV predictions.
- Add `Cornell NLB` (US) for cross-site validation and `ZOIBHead` evaluation on real lesion proportions.
- Leave-one-date-out CD&S check (`2020-07-15` vs. `2020-07-19`) and optional T4 fine-tuning.
- Multi-orbit Sentinel-1 SAR (ascending + descending) to fill sparse 2024-2025 Orbit-92 gaps.
        """),
    ]

    _, nb = normalize(nb)
    return nb


def main() -> None:
    nb = build_notebook()
    nbf.validate(nb)
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
