"""Build self-contained interactive HTML Decision Dashboard from 100% REAL saved outputs.

Reads strictly from:
  - Experiments/metrics/app1_real_cds_summary.json & app1_real_cds_all_models.csv
  - Experiments/predictions/app1_real_cds_test_predictions.csv
  - Experiments/metrics/app2_real_perambalur_summary.json, ordinal/count CSVs
  - Experiments/predictions/app2_real_perambalur_2025_predictions.csv
  - Experiments/metrics/app3_real_nlp_summary.json & app3_real_nlp_indexed_articles.csv
  - Data/Metadata/perambalur_grid.csv, Data/Soil/perambalur_soilgrids_summary.csv
  - Data/satellite/perambalur_sentinel2_ndvi_evi_samples.csv
  - Data/text/imd_gkms_perambalur_latest.txt
  - Experiments/figures/fig_app*.png + Overleaf/figures/fig_perambalur_study_grid.png

Outputs:
  - Experiments/perambalur_maize_decision_dashboard.html (single portable file)
"""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "Experiments" / "metrics"
PREDS = ROOT / "Experiments" / "predictions"
FIGS = ROOT / "Experiments" / "figures"
OUT_HTML = ROOT / "Experiments" / "perambalur_maize_decision_dashboard.html"


def img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def df_to_html_table(df: pd.DataFrame, highlight_substr: str = "") -> str:
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        first = str(row.iloc[0])
        cls = ' class="highlight"' if highlight_substr and highlight_substr in first else ""
        tds = "".join(
            f"<td>{'—' if pd.isna(v) else html.escape(str(v))}</td>" for v in row.tolist()
        )
        rows_html.append(f"<tr{cls}>{tds}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"


def main() -> None:
    app1_sum = json.loads((METRICS / "app1_real_cds_summary.json").read_text(encoding="utf-8"))
    app1_models = pd.read_csv(METRICS / "app1_real_cds_all_models.csv")
    app1_preds = pd.read_csv(PREDS / "app1_real_cds_test_predictions.csv")

    app2_sum = json.loads((METRICS / "app2_real_perambalur_summary.json").read_text(encoding="utf-8"))
    app2_ord = pd.read_csv(METRICS / "app2_real_perambalur_ordinal_metrics.csv")
    app2_cnt = pd.read_csv(METRICS / "app2_real_perambalur_count_metrics.csv")
    app2_preds = pd.read_csv(PREDS / "app2_real_perambalur_2025_predictions.csv")

    app3_sum = json.loads((METRICS / "app3_real_nlp_summary.json").read_text(encoding="utf-8"))
    app3_arts = pd.read_csv(METRICS / "app3_real_nlp_indexed_articles.csv")

    grid_df = pd.read_csv(ROOT / "Data" / "Metadata" / "perambalur_grid.csv")
    soil_df = pd.read_csv(ROOT / "Data" / "Soil" / "perambalur_soilgrids_summary.csv")
    s2_ndvi_path = ROOT / "Data" / "satellite" / "perambalur_sentinel2_ndvi_evi_samples.csv"
    s2_ndvi = pd.read_csv(s2_ndvi_path) if s2_ndvi_path.exists() else pd.DataFrame()
    imd_txt = (ROOT / "Data" / "text" / "imd_gkms_perambalur_latest.txt").read_text(encoding="utf-8")

    # Optional upgraded real-data outputs (loaded automatically once downloaded/run!)
    cds_1077_sum_p = METRICS / "app1_real_cds_1077_summary.json"
    cds_1077_sum = json.loads(cds_1077_sum_p.read_text(encoding="utf-8")) if cds_1077_sum_p.exists() else None
    cds_1077_models_p = METRICS / "app1_real_cds_1077_all_models.csv"
    cds_1077_models = pd.read_csv(cds_1077_models_p) if cds_1077_models_p.exists() else None
    sar_sum_p = METRICS / "app2_sar_fusion_summary.json"
    sar_sum = json.loads(sar_sum_p.read_text(encoding="utf-8")) if sar_sum_p.exists() else None
    sar_cov_p = METRICS / "app2_sar_vs_s2_monthly_coverage.csv"
    sar_cov = pd.read_csv(sar_cov_p) if sar_cov_p.exists() else None
    bio_audit_p = ROOT / "Data" / "Metadata" / "public_gps_photo_api_audit.csv"
    bio_audit = pd.read_csv(bio_audit_p) if bio_audit_p.exists() else pd.DataFrame()
    bio_rec_p = ROOT / "Data" / "Metadata" / "india_global_inat_gbif_maize_records.csv"
    bio_rec = pd.read_csv(bio_rec_p) if bio_rec_p.exists() else pd.DataFrame()

    # Compact 2025 daily forecast records for client-side chart & table filtering
    p2_records = []
    for _, r in app2_preds.iterrows():
        std = float((max(0.0, float(r["aleatoric_var"]) + float(r["epistemic_var"]))) ** 0.5)
        mean_v = float(r["pred_wet_days_bb_mean"])
        p2_records.append({
            "d": str(r["date"])[:10],
            "b": str(r["block"]),
            "p": str(r["point_id"]),
            "y": int(r["y_wet_days_true"]),
            "m": round(mean_v, 2),
            "lo": round(max(0.0, mean_v - 1.64 * std), 2),
            "hi": round(min(7.0, mean_v + 1.64 * std), 2),
            "av": round(float(r["aleatoric_var"]), 3),
            "ev": round(float(r["epistemic_var"]), 4),
            "t_true": int(r["y_tier_true"]),
            "t_pred": int(r["pred_tier_ssdr"]),
            "t2m": round(float(r["T2M"]), 1),
            "rh": round(float(r["RH2M"]), 1),
            "rain": round(float(r["PRECTOTCORR"]), 1),
        })

    art_records = []
    for _, r in app3_arts.iterrows():
        doi = "" if pd.isna(r.get("doi")) or str(r.get("doi")).strip().lower() == "nan" else str(r.get("doi")).strip()
        art_records.append({
            "topic": str(r.get("topic_query", "")),
            "title": str(r.get("title", "")),
            "authors": str(r.get("authors", ""))[:120],
            "journal": str(r.get("journal", "")),
            "year": "" if pd.isna(r.get("pub_year")) else str(int(r["pub_year"])) if str(r["pub_year"]).replace(".0", "").isdigit() else str(r["pub_year"]),
            "cited": int(r["cited_by_count"]) if pd.notna(r.get("cited_by_count")) else 0,
            "doi": doi,
            "oa": str(r.get("is_open_access", "")),
            "leak": str(r.get("leakage_class", "")),
            "abs": str(r.get("abstract", ""))[:420],
        })

    # Retrieval cards HTML
    retrieval_html = []
    for q, hits in app3_sum.get("top_semantic_retrieval", {}).items():
        items = "".join(
            f"<li><strong>{html.escape(h['title'])}</strong> "
            f"<span class='muted'>({html.escape(h['journal'])}, {html.escape(str(h['pub_year']))} · cos={h['cosine_sim']:.3f})</span></li>"
            for h in hits
        )
        retrieval_html.append(f"<div class='card'><h4>Query: “{html.escape(q)}”</h4><ol>{items}</ol></div>")

    best_app1 = app1_sum["multiarch_metrics"]
    best_app2_cnt = min(app2_sum["count_metrics"], key=lambda x: x["crps_bb"])
    s2_meta = app2_sum.get("sentinel2_summary", {})
    fig1 = img_to_data_uri(FIGS / "fig_app1_real_cds_all_models.png")
    fig1_1077 = img_to_data_uri(FIGS / "fig_app1_real_cds_1077_nested.png")
    fig2 = img_to_data_uri(FIGS / "fig_app2_real_perambalur_multiapi.png")
    fig2_sar = img_to_data_uri(FIGS / "fig_app2_sentinel1_sar_vs_optical.png")
    fig3 = img_to_data_uri(FIGS / "fig_app3_real_nlp_corpus.png")
    fig_grid = img_to_data_uri(ROOT / "Overleaf" / "figures" / "fig_perambalur_study_grid.png")

    extra_cds_html = ""
    if cds_1077_sum and cds_1077_models is not None:
        m_f3 = cds_1077_sum["mm_fused3_metrics"]
        extra_cds_html = (
            f"<div class='card'><h3>Scaled Full Archive: All {cds_1077_sum['n_sha256_unique']} Real CD&amp;S Photos (Strict Nested 5-Fold Group CV)</h3>"
            f"<p class='muted'>OSF <code>s6ru5</code> · EXIF GPS verified {cds_1077_sum['exif_gps_present']}/{cds_1077_sum['n_sha256_unique']} · "
            f"MM PHO (Color+R18+Eff+ViT) Nested TS: <strong>NLL={m_f3['nll']:.4f} · RPS={m_f3['rps']:.4f} · ECE={m_f3['ece']:.4f} · QWK={m_f3['qwk']:.4f}</strong> · "
            f"PHO residual <code>{cds_1077_sum['max_pho_residual_mm_fused3']:.2e}</code>.</p>"
            + (f"<img class='fig' src='{fig1_1077}' alt='App 1 Full 1077 CD&S Nested CV'/>" if fig1_1077 else "")
            + df_to_html_table(cds_1077_models, highlight_substr="Fused3_PHO_NestedTS")
            + "</div>"
        )

    extra_sar_html = ""
    if sar_sum:
        ab = sar_sum["ablation"]
        extra_sar_html = (
            f"<div class='card'><h3>Sentinel-1 SAR (VV/VH/RVI) vs. Full-Year Sentinel-2 Optical (Tile 44PKT, Jan–Dec 2021–2025)</h3>"
            f"<p class='muted'>Cloud-free S1-RTC scenes: <strong>{sar_sum['n_s1_rtc_scenes_2021_2025']}</strong> ({sar_sum['n_s1_sar_dates']} monthly dates sampled) vs. "
            f"Full-year S2 <code>44PKT</code> scenes: <strong>{sar_sum['n_s2_44pkt_fullyear_scenes']}</strong> (<strong>{sar_sum['s2_44pkt_pct_cloudy_gt40']}%</strong> &gt;40% cloud; "
            f"only <strong>{sar_sum['s2_44pkt_pct_clear_lt20']}%</strong> &lt;20% clear). "
            f"Causal SAR fusion SSDR BB CRPS: <code>{ab['NoSAR_4API']['count_ssdr_bb_5seed']['crps_bb']:.4f}</code> → "
            f"<code>{ab['WithSAR_5API']['count_ssdr_bb_5seed']['crps_bb']:.4f}</code> | CLM NLL: "
            f"<code>{ab['NoSAR_4API']['ordinal_ssdr_5seed_ts']['nll']:.4f}</code> → "
            f"<code>{ab['WithSAR_5API']['ordinal_ssdr_5seed_ts']['nll']:.4f}</code>.</p>"
            + (f"<img class='fig' src='{fig2_sar}' alt='Sentinel-1 SAR vs Full-Year Sentinel-2 Optical'/>" if fig2_sar else "")
            + (df_to_html_table(sar_cov.round(2)) if sar_cov is not None else "")
            + "</div>"
        )

    extra_bio_html = ""
    if not bio_audit.empty:
        extra_bio_html = (
            f"<div class='card'><h3>Public GPS+UTC Photo API Audit (iNaturalist &amp; GBIF — Honest India Open-Data Gap)</h3>"
            f"<p class='muted'>Presence-only records (<code>is_severity_label=False</code> — never fabricated as 1–5 severity). "
            f"Fetched <strong>{len(bio_rec)}</strong> geotagged records across India &amp; Global reference taxa.</p>"
            + df_to_html_table(bio_audit)
            + "</div>"
        )

    p2_json = json.dumps(p2_records)
    arts_json = json.dumps(art_records)
    topics_opts = "".join(
        f"<option value='{html.escape(t)}'>{html.escape(t.replace('_', ' '))}</option>"
        for t in sorted(app3_arts["topic_query"].dropna().unique())
    )
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M IST")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Perambalur Maize Multimodal SSDR — Real-Data Research Dashboard</title>
<style>
  :root {{
    --bg: #f6f6f1;
    --surface: #ffffff;
    --ink: #1e293b;
    --muted: #5b6777;
    --forest: #1b4332;
    --leaf: #2d6a4f;
    --mint: #e8f3ec;
    --amber-bg: #fff6e5;
    --amber-bd: #d97706;
    --border: #dcdcd2;
    --accent: #0f766e;
    --danger: #b45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }}
  header {{
    background: linear-gradient(125deg, #1b4332 0%, #2d6a4f 72%, #3a5a40 100%);
    color: #fff; padding: 26px 28px 20px; border-bottom: 4px solid #95d5b2;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 1.55rem; letter-spacing: -0.01em; }}
  header p {{ margin: 0; color: #d8f3dc; font-size: 0.94rem; max-width: 980px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
  .badge {{
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28);
    padding: 3px 10px; border-radius: 999px; font-size: 0.78rem;
  }}
  nav {{
    display: flex; flex-wrap: wrap; gap: 6px; background: #fff; padding: 10px 28px;
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10;
  }}
  nav button {{
    border: 1px solid var(--border); background: #f9f9f5; color: var(--ink);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.86rem;
  }}
  nav button.active {{ background: var(--forest); color: #fff; border-color: var(--forest); }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 22px 24px 60px; }}
  section.tab {{ display: none; }}
  section.tab.active {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin: 14px 0 22px;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; border-left: 4px solid var(--leaf);
  }}
  .kpi .lbl {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; color: var(--forest); margin: 4px 0 2px; }}
  .kpi .sub {{ font-size: 0.8rem; color: var(--muted); }}
  .notice {{
    background: var(--amber-bg); border-left: 4px solid var(--amber-bd);
    padding: 12px 16px; border-radius: 6px; margin: 14px 0 20px; font-size: 0.9rem;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 16px;
  }}
  .card h3, .card h4 {{ margin: 0 0 8px; color: var(--forest); }}
  .muted {{ color: var(--muted); font-size: 0.85rem; }}
  .fig {{ width: 100%; height: auto; border: 1px solid var(--border); border-radius: 8px; background: #fff; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #ecece4; text-align: left; white-space: nowrap; }}
  th {{ background: #f2f4ef; color: var(--forest); font-weight: 700; }}
  tr.highlight {{ background: var(--mint); font-weight: 600; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
  select, input[type=search] {{
    padding: 7px 11px; border: 1px solid #c5c9be; border-radius: 7px; font-size: 0.88rem; background: #fff;
  }}
  input[type=search] {{ min-width: 280px; flex: 1; }}
  .article-card {{
    background: #fff; border: 1px solid var(--border); border-radius: 9px; padding: 13px 16px; margin-bottom: 10px;
  }}
  .article-card h4 {{ margin: 0 0 4px; color: #16382b; font-size: 0.96rem; }}
  .pill {{
    display: inline-block; font-size: 0.72rem; padding: 2px 7px; border-radius: 999px;
    background: #e6f0ec; color: var(--forest); margin-right: 5px; font-weight: 600;
  }}
  .pill.warn {{ background: #fef3c7; color: #92400e; }}
  pre.bulletin {{
    background: #f8f9f6; border: 1px solid var(--border); padding: 12px; border-radius: 8px;
    font-size: 0.8rem; max-height: 290px; overflow: auto; white-space: pre-wrap;
  }}
  footer {{
    text-align: center; color: var(--muted); font-size: 0.8rem; padding: 20px; border-top: 1px solid var(--border);
  }}
</style>
</head>
<body>
<header>
  <h1>Maize Multimodal SSDR — Real-Data India Application Dashboard</h1>
  <p>Semi-Structured Distributional Regression applied to <strong>100% real API &amp; field data</strong> across Perambalur district (Tamil Nadu, India), Purdue CD&amp;S field imagery, and peer-reviewed Europe PMC maize disease publications — strictly enforcing the Two-Track Validation Protocol.</p>
  <div class="badge-row">
    <span class="badge">Zero Synthetic Data in Apps 1–3</span>
    <span class="badge">Two-Track Isolation: GPS-Verified</span>
    <span class="badge">PyTorch 2.x SSDR + MultiModalityPHO</span>
    <span class="badge">Generated {generated_at}</span>
  </div>
</header>

<nav>
  <button class="active" onclick="showTab('overview', this)">Overview &amp; Protocol</button>
  <button onclick="showTab('app1', this)">App 1: Real Leaf Vision (CD&amp;S)</button>
  <button onclick="showTab('app2', this)">App 2: Perambalur 4-API Forecast</button>
  <button onclick="showTab('app3', this)">App 3: Literature &amp; IMD NLP</button>
  <button onclick="showTab('challenges', this)">Challenges &amp; India Roadmap</button>
</nav>

<main>
  <section id="overview" class="tab active">
    <div class="notice">
      <strong>Forensic Two-Track Guarantee (Zero Cross-Continent Joins):</strong>
      Decoding EXIF GPS directly from Drive <code>CD&amp;S/Dataset_Severity/one/IMG_4253.jpg</code> confirmed <strong>40.472958°N, 86.993119°W (July 15, 2020, iPhone 11 Pro) — Purdue ACRE, Indiana, USA</strong>. Perambalur, Tamil Nadu sits at <strong>11.23°N, 78.88°E</strong>. Legacy Drive <code>locations.csv</code> pointed to <strong>West Godavari, Andhra Pradesh (16.75–17.02°N)</strong> and is quarantined. Therefore, Applications 1, 2, and 3 are strictly decoupled until native GPS-tagged Perambalur maize leaf photos are collected.
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">App 1 · Multi-Arch / MM PHO QWK</div><div class="val">{best_app1['qwk']:.3f}</div><div class="sub">5-fold Group CV · Color B-Splines + ViT-Tiny PHO</div></div>
      <div class="kpi"><div class="lbl">App 2 · Real Perambalur Weather+Soil</div><div class="val">{app2_sum['n_total']:,}</div><div class="sub">NASA POWER + ERA5-Land + SoilGrids 250m · {app2_sum['n_features']} features</div></div>
      <div class="kpi"><div class="lbl">App 2 · Best 2025 Count CRPS</div><div class="val">{best_app2_cnt['crps_bb']:.4f}</div><div class="sub">{html.escape(best_app2_cnt['model'])}</div></div>
      <div class="kpi"><div class="lbl">Sentinel-2 L2A Cloud Reality</div><div class="val">{s2_meta.get('pct_cloudy_gt40', '—')}%</div><div class="sub">of {s2_meta.get('n_scenes_2021_2025', 0):,} scenes &gt;40% cloud (2021–2025)</div></div>
      <div class="kpi"><div class="lbl">App 3 · Real Published Articles</div><div class="val">{app3_sum['n_published_articles']}</div><div class="sub">Europe PMC + live IMD GKMS #75/2026 ({html.escape(app3_sum['encoder'].split(':')[0])})</div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>What Can Actually Be Delivered for India Right Now?</h3>
        <ul>
          <li><strong>Probabilistic Fungal Leaf-Wetness Forecasting (Perambalur):</strong> Block-level 7-day rolling risk counts (0–7 days) with calibrated 90% predictive intervals from real NASA POWER + Open-Meteo ERA5-Land soil moisture/dew point + SoilGrids 250 m soil properties — ready for KVK / TNAU weekly spraying advisories.</li>
          <li><strong>Uncertainty-Aware Field Severity Triage:</strong> Multi-backbone vision ensemble (<code>ResNet-18</code> + <code>EfficientNet-B0</code> + <code>ViT-Tiny</code>) with Cumulative Link ordinal heads separates aleatoric blur/ambiguity from epistemic disagreement — flagging uncertain leaves for expert review instead of guessing.</li>
          <li><strong>Evidence-Grounded Extension Retrieval:</strong> Pretrained <code>all-MiniLM-L6-v2</code> Transformer semantic search over {app3_sum['n_published_articles']} real peer-reviewed Indian/tropical maize pathology papers paired with live IMD GKMS district advisories and automatic leakage-risk tagging.</li>
          <li><strong>Optical Satellite Feasibility Audit:</strong> Proves quantitatively across {s2_meta.get('n_scenes_2021_2025', 0):,} Sentinel-2 L2A scenes why optical NDVI alone fails during Tamil Nadu's cloudy NE monsoon ({s2_meta.get('pct_cloudy_gt40', '—')}% scenes &gt;40% cloud), motivating weather/soil + SAR (Sentinel-1) fusion.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Verified Perambalur Study Grid (Tamil Nadu)</h3>
        {f"<img class='fig' src='{fig_grid}' alt='Perambalur study grid'/>" if fig_grid else ""}
      </div>
    </div>

    <div class="card">
      <h3>Real Anchor Coordinates (<code>Data/Metadata/perambalur_grid.csv</code>)</h3>
      {df_to_html_table(grid_df[['point_id','name','type','block','latitude','longitude','agro_climatic_zone_kvk']])}
    </div>
  </section>

  <section id="app1" class="tab">
    <div class="notice">
      <strong>Scope Note:</strong> Evaluated on 100 real DSLR field maize photos sampled from Drive <code>Nishan/Data/Image/CD&amp;S/Dataset_Severity/{{one,two,three,four,five}}</code> (Northern Leaf Spot, Purdue ACRE, USA, 2020). <strong>Zero</strong> synthetic images and <strong>zero</strong> Perambalur weather/soil rows joined. Total full archive on Drive: <strong>1,077 photos (2,516.43 MB)</strong>.
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">MM PHO OOF QWK</div><div class="val">{best_app1['qwk']:.3f}</div><div class="sub">Color B-Splines + ViT-Tiny (PHO res {app1_sum['max_pho_residual']:.1e})</div></div>
      <div class="kpi"><div class="lbl">Test NLL / RPS</div><div class="val">{best_app1['nll']:.3f} / {best_app1['rps']:.3f}</div><div class="sub">Calibrated T* = {app1_sum['multiarch_temperature']:.2f}</div></div>
      <div class="kpi"><div class="lbl">Test ECE / MAE</div><div class="val">{best_app1['ece']:.3f} / {best_app1['mae']:.2f}</div><div class="sub">5-class ordinal grades (1–5)</div></div>
      <div class="kpi"><div class="lbl">Aleatoric / Epistemic Var</div><div class="val">{app1_sum['mean_aleatoric_var']:.2f} / {app1_sum['mean_epistemic_var']:.3f}</div><div class="sub">Law of total variance across 15 heads</div></div>
    </div>
    {extra_cds_html}
    <div class="card">
      <h3>Real CD&amp;S Field Montage, All-Model QWK, Confusion Matrix &amp; Calibration (n = 100 Pilot)</h3>
      {f"<img class='fig' src='{fig1}' alt='App 1 Real CD&S Benchmark'/>" if fig1 else "<p class='muted'>Figure not found.</p>"}
    </div>
    <div class="card">
      <h3>All-Model Comparison (Real CD&amp;S 5-Fold Group CV, n = {app1_sum['n_eval_oof']} OOF Photos)</h3>
      <p class="muted">Color B-Splines variance share: <strong>{app1_sum['variance_attribution_pct']['leaf_color_bsplines']:.1f}%</strong> · Unique orthogonal ViT-Tiny residual: <strong>{app1_sum['variance_attribution_pct']['vit_tiny_orthogonal_residual']:.1f}%</strong> · PHO max residual: <code>{app1_sum['max_pho_residual']:.2e}</code>.</p>
      {df_to_html_table(app1_models, highlight_substr='LeafColor+ViT_PHO_TS')}
    </div>
    <div class="card">
      <h3>Per-Image OOF Predictions, Real Color Traits &amp; Uncertainty Triage</h3>
      <p class="muted">High epistemic variance flags ambiguous leaves where ResNet-18, EfficientNet-B0, and ViT-Tiny disagree — ideal for human-in-the-loop KVK scouting.</p>
      {df_to_html_table(app1_preds[['orig_filename','grade_1_5','pred_grade_1_5','pred_mean_grade_1_5','exg_mean','chlorotic_frac','necrotic_frac','aleatoric_var','epistemic_var','abs_err']].sort_values('epistemic_var', ascending=False))}
    </div>
  </section>

  <section id="app2" class="tab">
    <div class="notice">
      <strong>Physical Target Definition (Honest Labeling):</strong> Because no public GPS+date Perambalur disease-severity labels exist yet, the 2025 target counts real observed future days in <code>[t, t+6]</code> meeting fungal leaf-wetness conditions (<code>T − Tdew ≤ 4°C OR RH ≥ 80% OR rain ≥ 3 h</code>) from Open-Meteo ERA5-Land, predicted strictly from causal <code>.shift(1)</code> lagged features across 4 real APIs. This is an <strong>agro-epidemiological environmental risk proxy</strong>, not field-measured lesion severity.
    </div>
    <div class="card">
      <h3>Interactive 2025 Perambalur Block-Level Forecast Explorer (Real Data)</h3>
      <div class="controls">
        <label>Block:
          <select id="blkSel" onchange="renderP2()">
            <option value="Veppanthattai">Veppanthattai (PBL_BLK_02)</option>
            <option value="Perambalur">Perambalur (PBL_BLK_01)</option>
            <option value="Alathur">Alathur (PBL_BLK_03)</option>
          </select>
        </label>
        <label>Window:
          <select id="monSel" onchange="renderP2()">
            <option value="all">Full Year 2025</option>
            <option value="kharif">Kharif (Jun–Sep)</option>
            <option value="rabi">NE Monsoon / Rabi (Oct–Dec)</option>
            <option value="summer">Dry / Summer (Feb–May)</option>
          </select>
        </label>
        <span id="p2Stats" class="muted"></span>
      </div>
      <div id="p2Chart" style="width:100%; overflow-x:auto;"></div>
    </div>

    {extra_sar_html}
    {extra_bio_html}
    <div class="card">
      <h3>4-Panel Multi-API Diagnostic Figure</h3>
      <p class="muted">Note: STAC returned the latest 200 scenes/year (Jun–Dec Kharif &amp; NE monsoon), where cloud cover exceeds 40% across all sampled months. Tile <code>44PKT</code> clear patches: {s2_meta.get('n_ndvi_evi_patches', 0)} rows across 16 dates (2022–2025).</p>
      {f"<img class='fig' src='{fig2}' alt='App 2 Real Perambalur Multi-API'/>" if fig2 else ""}
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Count Risk Forecast 0–7 Days (2025 Temporal Test)</h3>
        {df_to_html_table(app2_cnt, highlight_substr='5Seed')}
      </div>
      <div class="card">
        <h3>Ordinal Risk Tier 0–4 (2025 Temporal Test)</h3>
        {df_to_html_table(app2_ord, highlight_substr='5Seed')}
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Real ISRIC SoilGrids 250 m WCS Profiles (0–30 cm)</h3>
        <p class="muted">Zero-valued urban/water pixels masked to <code>bbox_mean</code> (closure 99.93–100.05%).</p>
        {df_to_html_table(soil_df[['point_id','block','is_bbox_mean_fallback','soil_clay_0_30cm','soil_silt_0_30cm','soil_sand_0_30cm','soil_phh2o_0_30cm','soil_soc_0_30cm','soil_texture_sum_pct']])}
      </div>
      <div class="card">
        <h3>Real Sentinel-2 L2A 10 m COG NDVI/EVI Samples (Tile 44PKT)</h3>
        <p class="muted">{s2_meta.get('n_ndvi_evi_patches', 0)} clear patches across {s2_ndvi['date'].nunique() if not s2_ndvi.empty else 0} dates · mean NDVI {s2_meta.get('ndvi_mean', '—')}.</p>
        {df_to_html_table(s2_ndvi[['date','block','cloud_cover_pct','scl_center','ndvi_50m_mean','evi_50m_mean']].head(20)) if not s2_ndvi.empty else "<p class='muted'>No NDVI samples.</p>"}
      </div>
    </div>
  </section>

  <section id="app3" class="tab">
    <div class="card">
      <h3>Real Published India Maize Corpus &amp; Transformer Embeddings (<code>{html.escape(app3_sum['encoder'])}</code>)</h3>
      {f"<img class='fig' src='{fig3}' alt='App 3 Real NLP Corpus'/>" if fig3 else ""}
    </div>
    <div class="grid-2">
      <div>
        <h3>Semantic Retrieval for Perambalur Field Queries</h3>
        {''.join(retrieval_html)}
      </div>
      <div class="card">
        <h3>Live IMD GKMS Perambalur Bulletin No. 75/2026 (18.12.2026)</h3>
        <p class="muted">Note: this live mid-December bulletin covers <strong>Rice &amp; Cattle</strong> (honestly reflecting seasonal active crops in Perambalur), illustrating why advisory NLP needs seasonal crop-filtering rather than naive keyword joins.</p>
        <pre class="bulletin">{html.escape(imd_txt[:3500])}</pre>
      </div>
    </div>
    <div class="card">
      <h3>Searchable Real Peer-Reviewed Articles ({app3_sum['n_published_articles']} Europe PMC Records)</h3>
      <div class="controls">
        <input id="artSearch" type="search" placeholder="Search title, abstract, pathogen, journal, year..." oninput="renderArts()" />
        <select id="topicSel" onchange="renderArts()">
          <option value="all">All Topics</option>
          {topics_opts}
        </select>
        <span id="artCount" class="muted"></span>
      </div>
      <div id="artList"></div>
    </div>
  </section>

  <section id="challenges" class="tab">
    <div class="card">
      <h3>Real Engineering &amp; Scientific Challenges Encountered (and Debugged)</h3>
      <table>
        <thead><tr><th>Challenge Discovered</th><th>Root Cause</th><th>Verified Fix</th></tr></thead>
        <tbody>
          <tr><td>Notebook 03 missed real CD&amp;S images on Drive</td><td>Drive folders are named <code>one..five</code>, not <code>1..5</code> or <code>nls_1..5</code></td><td>Updated NB01 &amp; NB03 loaders; sampled 100 unique photos (1,077 total on Drive)</td></tr>
          <tr><td>Legacy <code>locations.csv</code> &amp; Drive <code>NASA_POWER</code> mismatch</td><td>Coordinates sit in West Godavari, Andhra Pradesh (16.75–17.02°N), not Perambalur</td><td>Quarantined per Decision D001; fetched fresh Perambalur 2021–2025 APIs</td></tr>
          <tr><td>SoilGrids 250 m WCS urban zeros (0.0% texture)</td><td>ISRIC WCS encodes masked urban/water pixels as <code>0</code>, not <code>-32768</code></td><td>Masked <code>raw_val &lt;= 0</code> to <code>bbox_mean</code> + fallback flag; closure now 99.93–100.05%</td></tr>
          <tr><td>Mislabeled arXiv IDs in reference download list</td><td><code>2205.01696</code> &amp; <code>1703.05954</code> resolved to unrelated physics PDFs</td><td>Caught by <code>pypdf</code> page-1 title audit; replaced with real <code>arXiv:2410.05430</code> &amp; Innsbruck WP <code>2017-13</code></td></tr>
          <tr><td>macOS <code>libomp</code> segfault (SIGSEGV exit 139)</td><td>PyTorch + XGBoost/LightGBM/CatBoost load conflicting OpenMP runtimes</td><td>Isolated tree/sklearn baselines in torch-free worker <code>Code/baselines/_tree_worker.py</code></td></tr>
          <tr><td>Sentinel-2 NDVI returned only 4 points initially</td><td>STAC query grabbed tiles <code>44PLT</code>/<code>43PHN</code> missing block centers</td><td>Filtered specifically to tile <code>44PKT</code> covering all 4 focus blocks</td></tr>
          <tr><td>Europe PMC returned generic review papers</td><td><code>sort=CITED desc</code> surfaced pearl millet/GST reviews instead of maize diseases</td><td>Switched to title-constrained pathogen queries ranked by relevance</td></tr>
          <tr><td>Frozen ResNet BN drift &amp; PHO residual = 3.72</td><td>BatchNorm running stats drifted at <code>b=16</code>; shuffled loader mismatched <code>X</code> and <code>eta</code></td><td>Built <code>_FrozenBackbone</code> + unshuffled <code>train_eval_loader</code> → residual &lt; 1e-5</td></tr>
          <tr><td>Fall Armyworm confounding in Indian maize</td><td><em>Spodoptera frugiperda</em> causes defoliation mimicking fungal blight</td><td>Mandatory <code>faw_present</code> field flag in Perambalur collection protocol</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <h3>Recommended Next Phase: From Prototype to Publishable India Journal Study</h3>
      <ol>
        <li><strong>Collect 300–500 GPS+UTC-tagged Perambalur field maize leaf photos</strong> across Veppanthattai, Perambalur, and Alathur blocks (Kharif &amp; Rabi) using <code>Reports/perambalur_field_protocol.md</code>, explicitly logging <code>faw_present</code> and TNAU/KVK severity grade 1–5.</li>
        <li><strong>Scale Application 1 to all 1,077 CD&amp;S photos on Colab T4 GPU</strong> (fine-tuning <code>ResNet-50</code> + <code>ViT-Small</code> with AMP <code>bfloat16</code>) plus Cornell NLB lesion counts (<code>ZOIBHead</code>).</li>
        <li><strong>Add Sentinel-1 SAR (VV/VH backscatter)</strong> via Planetary Computer STAC to fill Perambalur's cloudy NE monsoon optical gaps ({s2_meta.get('pct_cloudy_gt40', '—')}% scenes &gt;40% cloud).</li>
        <li><strong>Deploy true multimodal Track 2 SSDR</strong> once paired Perambalur photos arrive, fusing live IMD GKMS advisories filtered strictly by <code>published_at_utc &lt; observation_at_utc</code> and crop mention.</li>
      </ol>
    </div>
  </section>
</main>

<footer>
  Maize Multimodal SSDR Project · All metrics in Apps 1–3 generated strictly from real saved datasets in <code>Experiments/metrics/</code> &amp; <code>Data/</code> · Protected <code>02_literature_review.tex</code> &amp; <code>Literature_Review_PDFs/</code> untouched.
</footer>

<script>
const P2 = {p2_json};
const ARTS = {arts_json};

function showTab(id, btn) {{
  document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id === 'app2') renderP2();
  if (id === 'app3') renderArts();
}}

function renderP2() {{
  const blk = document.getElementById('blkSel').value;
  const win = document.getElementById('monSel').value;
  let rows = P2.filter(r => r.b === blk);
  rows = rows.filter(r => {{
    const m = parseInt(r.d.slice(5,7), 10);
    if (win === 'kharif') return m >= 6 && m <= 9;
    if (win === 'rabi') return m >= 10 && m <= 12;
    if (win === 'summer') return m >= 2 && m <= 5;
    return true;
  }}).sort((a,b) => a.d.localeCompare(b.d));

  if (!rows.length) {{
    document.getElementById('p2Chart').innerHTML = '<p class="muted">No rows in selection.</p>';
    return;
  }}
  const mae = rows.reduce((s,r) => s + Math.abs(r.m - r.y), 0) / rows.length;
  const cov = 100 * rows.reduce((s,r) => s + ((r.y >= r.lo && r.y <= r.hi) ? 1 : 0), 0) / rows.length;
  document.getElementById('p2Stats').textContent = `${{rows.length}} days · MAE = ${{mae.toFixed(2)}} d · Empirical 90% band coverage = ${{cov.toFixed(1)}}%`;

  const W = 980, H = 260, pl = 44, pr = 16, pt = 18, pb = 34;
  const iw = W - pl - pr, ih = H - pt - pb;
  const x = i => pl + (rows.length > 1 ? (i / (rows.length - 1)) * iw : iw / 2);
  const y = v => pt + ih - (v / 7.0) * ih;

  let bandPts = rows.map((r,i) => `${{x(i).toFixed(1)}},${{y(r.hi).toFixed(1)}}`).join(' ');
  bandPts += ' ' + [...rows].reverse().map((r,i) => `${{x(rows.length-1-i).toFixed(1)}},${{y(r.lo).toFixed(1)}}`).join(' ');
  const truePts = rows.map((r,i) => `${{x(i).toFixed(1)}},${{y(r.y).toFixed(1)}}`).join(' ');
  const meanPts = rows.map((r,i) => `${{x(i).toFixed(1)}},${{y(r.m).toFixed(1)}}`).join(' ');

  let grid = '';
  for (let v = 0; v <= 7; v += 1) {{
    const yy = y(v).toFixed(1);
    grid += `<line x1="${{pl}}" y1="${{yy}}" x2="${{W-pr}}" y2="${{yy}}" stroke="#ecece4" />`;
    grid += `<text x="${{pl-8}}" y="${{y(v)+4}}" text-anchor="end" font-size="11" fill="#5b6777">${{v}}</text>`;
  }}
  const ticks = [0, Math.floor(rows.length*0.25), Math.floor(rows.length*0.5), Math.floor(rows.length*0.75), rows.length-1];
  const xlabels = ticks.map(i => `<text x="${{x(i).toFixed(1)}}" y="${{H-10}}" text-anchor="middle" font-size="11" fill="#5b6777">${{rows[i].d}}</text>`).join('');

  document.getElementById('p2Chart').innerHTML = `
    <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;max-width:${{W}}px;height:auto;background:#fff;border:1px solid #dcdcd2;border-radius:8px;">
      ${{grid}}
      <polygon points="${{bandPts}}" fill="#2d6a4f" fill-opacity="0.18" />
      <polyline points="${{truePts}}" fill="none" stroke="#334155" stroke-width="1.3" stroke-opacity="0.7" />
      <polyline points="${{meanPts}}" fill="none" stroke="#1b4332" stroke-width="2.1" />
      ${{xlabels}}
      <text x="${{pl+8}}" y="15" font-size="11" fill="#334155">━ Observed 7d wet days   </text>
      <text x="${{pl+165}}" y="15" font-size="11" fill="#1b4332" font-weight="600">━ SSDR Beta-Binomial mean</text>
      <text x="${{pl+355}}" y="15" font-size="11" fill="#2d6a4f">█ 90% predictive interval</text>
    </svg>`;
}}

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function renderArts() {{
  const q = document.getElementById('artSearch').value.trim().toLowerCase();
  const top = document.getElementById('topicSel').value;
  const filtered = ARTS.filter(a => {{
    if (top !== 'all' && a.topic !== top) return false;
    if (!q) return true;
    return (a.title + ' ' + a.abs + ' ' + a.journal + ' ' + a.authors + ' ' + a.year + ' ' + a.topic).toLowerCase().includes(q);
  }});
  document.getElementById('artCount').textContent = `Showing ${{filtered.length}} / ${{ARTS.length}} articles`;
  document.getElementById('artList').innerHTML = filtered.slice(0, 60).map(a => {{
    const doiLink = a.doi ? `<a href="https://doi.org/${{encodeURIComponent(a.doi)}}" target="_blank" rel="noopener">DOI: ${{esc(a.doi)}}</a>` : '';
    const leakCls = a.leak.includes('STATIC') ? 'pill warn' : 'pill';
    return `<div class="article-card">
      <h4>${{esc(a.title)}}</h4>
      <div style="margin-bottom:5px;">
        <span class="pill">${{esc(a.topic.replace(/_/g,' '))}}</span>
        <span class="${{leakCls}}">${{esc(a.leak)}}</span>
        <span class="muted">${{esc(a.journal)}} (${{esc(a.year)}}) · Citations: ${{a.cited}} · OA: ${{esc(a.oa)}} ${{doiLink ? '· ' + doiLink : ''}}</span>
      </div>
      <div style="font-size:0.84rem;color:#334155;">${{esc(a.abs)}}…</div>
    </div>`;
  }}).join('');
}}

renderP2();
renderArts();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    size_kb = OUT_HTML.stat().st_size / 1024
    print(f"Saved interactive dashboard -> {OUT_HTML} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
