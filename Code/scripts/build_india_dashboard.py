"""Build standalone HTML dashboard from saved CSV/JSON metrics and PNG figures."""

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
            f"<div class='card'><h3>Full CD&amp;S Archive: {cds_1077_sum['n_sha256_unique']} Unique Photos (Nested 5-Fold Group CV)</h3>"
            f"<p class='muted'>OSF <code>s6ru5</code> · EXIF GPS {cds_1077_sum['exif_gps_present']}/{cds_1077_sum['n_sha256_unique']} · "
            f"MM PHO (Color+R18+Eff+ViT) Nested TS: NLL={m_f3['nll']:.4f}, RPS={m_f3['rps']:.4f}, ECE={m_f3['ece']:.4f}, QWK={m_f3['qwk']:.4f}, MAE={m_f3['mae']:.4f} · "
            f"PHO res <code>{cds_1077_sum['max_pho_residual_mm_fused3']:.2e}</code>.</p>"
            + (f"<img class='fig' src='{fig1_1077}' alt='CD&S 1074 Nested CV'/>" if fig1_1077 else "")
            + df_to_html_table(cds_1077_models, highlight_substr="Fused3_PHO_NestedTS")
            + "</div>"
        )

    extra_sar_html = ""
    if sar_sum:
        ab = sar_sum["ablation"]
        extra_sar_html = (
            f"<div class='card'><h3>Sentinel-1 SAR vs. Full-Year Sentinel-2 (Tile 44PKT, 2021–2025)</h3>"
            f"<p class='muted'>S1-RTC scenes: {sar_sum['n_s1_rtc_scenes_2021_2025']} ({sar_sum['n_s1_sar_dates']} Orbit-92 dates) · "
            f"S2 <code>44PKT</code>: {sar_sum['n_s2_44pkt_fullyear_scenes']} scenes ({sar_sum['s2_44pkt_pct_cloudy_gt40']}% &gt;40% cloud; "
            f"{sar_sum['s2_44pkt_pct_clear_lt20']}% &lt;20% clear). "
            f"Causal SAR ablation — SSDR BB CRPS: <code>{ab['NoSAR_4API']['count_ssdr_bb_5seed']['crps_bb']:.4f}</code> → "
            f"<code>{ab['WithSAR_5API']['count_ssdr_bb_5seed']['crps_bb']:.4f}</code>; CLM NLL: "
            f"<code>{ab['NoSAR_4API']['ordinal_ssdr_5seed_ts']['nll']:.4f}</code> → "
            f"<code>{ab['WithSAR_5API']['ordinal_ssdr_5seed_ts']['nll']:.4f}</code>.</p>"
            + (f"<img class='fig' src='{fig2_sar}' alt='Sentinel-1 SAR vs Sentinel-2'/>" if fig2_sar else "")
            + (df_to_html_table(sar_cov.round(2)) if sar_cov is not None else "")
            + "</div>"
        )

    extra_bio_html = ""
    if not bio_audit.empty:
        extra_bio_html = (
            f"<div class='card'><h3>iNaturalist &amp; GBIF Presence-Only Audit</h3>"
            f"<p class='muted'>All records tagged <code>is_severity_label=False</code>. Saved {len(bio_rec)} geotagged records.</p>"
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
<title>Maize Multimodal SSDR — Results Dashboard</title>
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
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }}
  header {{
    background: #1b4332; color: #fff; padding: 22px 28px 18px; border-bottom: 3px solid #95d5b2;
  }}
  header h1 {{ margin: 0 0 4px; font-size: 1.45rem; }}
  header p {{ margin: 0; color: #d8f3dc; font-size: 0.9rem; max-width: 960px; }}
  nav {{
    display: flex; flex-wrap: wrap; gap: 6px; background: #fff; padding: 10px 28px;
    border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10;
  }}
  nav button {{
    border: 1px solid var(--border); background: #f9f9f5; color: var(--ink);
    padding: 7px 13px; border-radius: 7px; cursor: pointer; font-weight: 600; font-size: 0.85rem;
  }}
  nav button.active {{ background: var(--forest); color: #fff; border-color: var(--forest); }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 20px 24px 56px; }}
  section.tab {{ display: none; }}
  section.tab.active {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin: 14px 0 20px;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 13px 15px; border-left: 3px solid var(--leaf);
  }}
  .kpi .lbl {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.4rem; font-weight: 700; color: var(--forest); margin: 3px 0 2px; }}
  .kpi .sub {{ font-size: 0.79rem; color: var(--muted); }}
  .notice {{
    background: var(--amber-bg); border-left: 3px solid var(--amber-bd);
    padding: 10px 14px; border-radius: 5px; margin: 12px 0 18px; font-size: 0.88rem;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 15px 17px; margin-bottom: 16px;
  }}
  .card h3, .card h4 {{ margin: 0 0 8px; color: var(--forest); }}
  .muted {{ color: var(--muted); font-size: 0.84rem; }}
  .fig {{ width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; background: #fff; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #ecece4; text-align: left; white-space: nowrap; }}
  th {{ background: #f2f4ef; color: var(--forest); font-weight: 700; }}
  tr.highlight {{ background: var(--mint); font-weight: 600; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
  select, input[type=search] {{
    padding: 7px 11px; border: 1px solid #c5c9be; border-radius: 6px; font-size: 0.87rem; background: #fff;
  }}
  input[type=search] {{ min-width: 280px; flex: 1; }}
  .article-card {{
    background: #fff; border: 1px solid var(--border); border-radius: 8px; padding: 12px 15px; margin-bottom: 10px;
  }}
  .article-card h4 {{ margin: 0 0 4px; color: #16382b; font-size: 0.95rem; }}
  .pill {{
    display: inline-block; font-size: 0.72rem; padding: 2px 7px; border-radius: 999px;
    background: #e6f0ec; color: var(--forest); margin-right: 5px; font-weight: 600;
  }}
  .pill.warn {{ background: #fef3c7; color: #92400e; }}
  pre.bulletin {{
    background: #f8f9f6; border: 1px solid var(--border); padding: 12px; border-radius: 6px;
    font-size: 0.79rem; max-height: 290px; overflow: auto; white-space: pre-wrap;
  }}
  footer {{
    text-align: center; color: var(--muted); font-size: 0.79rem; padding: 18px; border-top: 1px solid var(--border);
  }}
</style>
</head>
<body>
<header>
  <h1>Maize Multimodal SSDR — Results Dashboard</h1>
  <p>Decoupled Track 1 (Purdue CD&amp;S NLS imagery) and Track 2 (Perambalur 2021–2025 weather, soil, satellite, text). Generated {generated_at}.</p>
</header>

<nav>
  <button class="active" onclick="showTab('overview', this)">Overview</button>
  <button onclick="showTab('app1', this)">App 1: CD&amp;S Vision</button>
  <button onclick="showTab('app2', this)">App 2: Perambalur Forecast</button>
  <button onclick="showTab('app3', this)">App 3: Literature &amp; IMD</button>
  <button onclick="showTab('notes', this)">Issues &amp; Notes</button>
</nav>

<main>
  <section id="overview" class="tab active">
    <div class="notice">
      <strong>Track Separation:</strong> All 1,077 Purdue <code>CD&amp;S/Dataset_Severity</code> photos sit inside <code>40.472947–40.473206°N, -86.993142 to -86.993033°W</code> (West Lafayette, IN, USA) on <code>2020-07-15</code> and <code>2020-07-19</code>. Perambalur lies at <code>10.90–11.50°N, 78.67–79.50°E</code>. Legacy Drive <code>locations.csv</code> (Andhra Pradesh) is quarantined.
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">App 1 · Pilot QWK (n=100)</div><div class="val">{best_app1['qwk']:.3f}</div><div class="sub">Color B-splines + ViT-Tiny PHO</div></div>
      <div class="kpi"><div class="lbl">App 2 · Perambalur Rows</div><div class="val">{app2_sum['n_total']:,}</div><div class="sub">4 APIs · {app2_sum['n_features']} features · 0 missing</div></div>
      <div class="kpi"><div class="lbl">App 2 · Best Count CRPS</div><div class="val">{best_app2_cnt['crps_bb']:.4f}</div><div class="sub">{html.escape(best_app2_cnt['model'])}</div></div>
      <div class="kpi"><div class="lbl">S2 Cloud &gt;40% (Jun–Dec snapshot)</div><div class="val">{s2_meta.get('pct_cloudy_gt40', '—')}%</div><div class="sub">of {s2_meta.get('n_scenes_2021_2025', 0):,} scenes</div></div>
      <div class="kpi"><div class="lbl">App 3 · Europe PMC Abstracts</div><div class="val">{app3_sum['n_published_articles']}</div><div class="sub">{html.escape(app3_sum['encoder'].split(':')[0])}</div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Scope</h3>
        <ul>
          <li><strong>App 1 (Track 1):</strong> Ordinal Northern Leaf Spot grading (1–5) combining RGB/HSV leaf traits and frozen <code>ResNet-18</code> / <code>EfficientNet-B0</code> / <code>ViT-Tiny</code> features via PHO.</li>
          <li><strong>App 2 (Track 2):</strong> 7-day leaf-wetness risk proxy (<code>0–7</code> days) from NASA POWER, ERA5-Land, SoilGrids 250 m, and satellite wetness/cloud series.</li>
          <li><strong>App 3 (KB):</strong> Semantic retrieval over 60 maize-disease abstracts paired with live IMD GKMS Bulletin No. 75/2026 and keyword leakage screening.</li>
          <li><strong>Satellite audit:</strong> Full-year Sentinel-2 <code>44PKT</code> cloudiness vs. Sentinel-1 RTC SAR coverage.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Perambalur Study Grid</h3>
        {f"<img class='fig' src='{fig_grid}' alt='Perambalur grid'/>" if fig_grid else ""}
      </div>
    </div>

    <div class="card">
      <h3>Anchor Coordinates (<code>Data/Metadata/perambalur_grid.csv</code>)</h3>
      {df_to_html_table(grid_df[['point_id','name','type','block','latitude','longitude','agro_climatic_zone_kvk']])}
    </div>
  </section>

  <section id="app1" class="tab">
    <div class="notice">
      Purdue <code>CD&amp;S/Dataset_Severity</code> (Northern Leaf Spot, grades 1–5). Never joined to Perambalur weather or soil.
    </div>
    {extra_cds_html}
    <div class="card">
      <h3>Pilot Sample (n = 100 Unique Photos, 5-Fold Group CV)</h3>
      <p class="muted">Color B-splines variance share: {app1_sum['variance_attribution_pct']['leaf_color_bsplines']:.1f}% · Orthogonal ViT-Tiny share: {app1_sum['variance_attribution_pct']['vit_tiny_orthogonal_residual']:.1f}% · PHO residual: <code>{app1_sum['max_pho_residual']:.2e}</code>.</p>
      {f"<img class='fig' src='{fig1}' alt='App 1 CD&S pilot'/>" if fig1 else ""}
    </div>
    <div class="card">
      <h3>Pilot Model Table (n = {app1_sum['n_eval_oof']} OOF)</h3>
      {df_to_html_table(app1_models, highlight_substr='LeafColor+ViT_PHO_TS')}
    </div>
    <div class="card">
      <h3>Pilot OOF Predictions (Sorted by Epistemic Variance)</h3>
      {df_to_html_table(app1_preds[['orig_filename','grade_1_5','pred_grade_1_5','pred_mean_grade_1_5','exg_mean','chlorotic_frac','necrotic_frac','aleatoric_var','epistemic_var','abs_err']].sort_values('epistemic_var', ascending=False))}
    </div>
  </section>

  <section id="app2" class="tab">
    <div class="notice">
      Target counts observed future days in <code>[t, t+6]</code> meeting <code>T − Tdew ≤ 4°C OR RH ≥ 80% OR rain ≥ 3 h</code> from ERA5-Land, predicted from <code>.shift(1)</code> lagged features. Environmental proxy only.
    </div>
    <div class="card">
      <h3>2025 Block Forecast Explorer</h3>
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
      <h3>4-API Summary Figure</h3>
      <p class="muted">Note: panel D shows the earlier 200-scene/yr Jun–Dec snapshot; full Jan–Dec <code>44PKT</code> counts are in the SAR section above.</p>
      {f"<img class='fig' src='{fig2}' alt='App 2 Multi-API'/>" if fig2 else ""}
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Count Forecast 0–7 (2025 Test)</h3>
        {df_to_html_table(app2_cnt, highlight_substr='5Seed')}
      </div>
      <div class="card">
        <h3>Ordinal Risk Tier 0–4 (2025 Test)</h3>
        {df_to_html_table(app2_ord, highlight_substr='5Seed')}
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>SoilGrids 250 m WCS (0–30 cm)</h3>
        <p class="muted">Zero-valued urban/water pixels imputed to <code>bbox_mean</code> (closure 99.93–100.05%).</p>
        {df_to_html_table(soil_df[['point_id','block','is_bbox_mean_fallback','soil_clay_0_30cm','soil_silt_0_30cm','soil_sand_0_30cm','soil_phh2o_0_30cm','soil_soc_0_30cm','soil_texture_sum_pct']])}
      </div>
      <div class="card">
        <h3>Sentinel-2 10 m NDVI/EVI Samples (Tile 44PKT)</h3>
        <p class="muted">{s2_meta.get('n_ndvi_evi_patches', 0)} clear patches across {s2_ndvi['date'].nunique() if not s2_ndvi.empty else 0} dates · mean NDVI {s2_meta.get('ndvi_mean', '—')}.</p>
        {df_to_html_table(s2_ndvi[['date','block','cloud_cover_pct','scl_center','ndvi_50m_mean','evi_50m_mean']].head(20)) if not s2_ndvi.empty else "<p class='muted'>No NDVI samples.</p>"}
      </div>
    </div>
  </section>

  <section id="app3" class="tab">
    <div class="card">
      <h3>Europe PMC Corpus &amp; Embeddings (<code>{html.escape(app3_sum['encoder'])}</code>)</h3>
      {f"<img class='fig' src='{fig3}' alt='App 3 NLP Corpus'/>" if fig3 else ""}
    </div>
    <div class="grid-2">
      <div>
        <h3>Semantic Retrieval</h3>
        {''.join(retrieval_html)}
      </div>
      <div class="card">
        <h3>IMD GKMS Perambalur Bulletin No. 75/2026 (18.12.2026)</h3>
        <p class="muted">Covers Rice &amp; Cattle (crop filtering required before feeding into maize models).</p>
        <pre class="bulletin">{html.escape(imd_txt[:3500])}</pre>
      </div>
    </div>
    <div class="card">
      <h3>Europe PMC Abstracts ({app3_sum['n_published_articles']} records)</h3>
      <div class="controls">
        <input id="artSearch" type="search" placeholder="Filter title, abstract, journal, year..." oninput="renderArts()" />
        <select id="topicSel" onchange="renderArts()">
          <option value="all">All Topics</option>
          {topics_opts}
        </select>
        <span id="artCount" class="muted"></span>
      </div>
      <div id="artList"></div>
    </div>
  </section>

  <section id="notes" class="tab">
    <div class="card">
      <h3>Bugs &amp; Data Issues Fixed</h3>
      <table>
        <thead><tr><th>Issue</th><th>Cause</th><th>Fix</th></tr></thead>
        <tbody>
          <tr><td>NB03 missed Drive CD&amp;S photos</td><td>Folders named <code>one..five</code>, not <code>1..5</code></td><td>Updated NB01/NB03 loaders</td></tr>
          <tr><td>Legacy <code>locations.csv</code> mismatch</td><td>Andhra Pradesh coords (16.75–17.02°N)</td><td>Quarantined; fetched Perambalur 2021–2025 APIs</td></tr>
          <tr><td>SoilGrids 0.0% texture sums</td><td>ISRIC WCS uses <code>0</code> for urban/water nodata</td><td>Imputed <code>raw_val &lt;= 0</code> to <code>bbox_mean</code> with fallback flag</td></tr>
          <tr><td>Wrong arXiv PDFs</td><td><code>2205.01696</code> &amp; <code>1703.05954</code> were physics papers</td><td>Replaced with <code>arXiv:2410.05430</code> &amp; Innsbruck WP <code>2017-13</code></td></tr>
          <tr><td>macOS <code>libomp</code> SIGSEGV</td><td>Conflicting OpenMP runtimes (<code>torch</code> + tree libs)</td><td>Subprocess worker <code>Code/baselines/_tree_worker.py</code></td></tr>
          <tr><td>CLM predicted only G1/G5 on pilot</td><td>Unregularized MLP outran initial cutpoints</td><td>Wider cutpoint init <code>[-1.8,-0.6,0.6,1.8]</code>, L2 linear probe, 5-fold Group CV</td></tr>
          <tr><td>S2 COG returned only 4 rows</td><td>Sampled tiles missed focus coords</td><td>Filtered to tile <code>44PKT</code></td></tr>
          <tr><td>3 hidden CD&amp;S duplicates</td><td>Exact byte duplicates inside OSF archive</td><td>SHA-256 + dHash64 grouping (<code>1,077 -&gt; 1,074</code> unique, <code>1,073</code> groups)</td></tr>
          <tr><td>Frozen ResNet BN drift / PHO res 3.72</td><td>BN updated at <code>b=16</code>; shuffled PHO pass</td><td><code>_FrozenBackbone</code> + unshuffled <code>train_eval_loader</code></td></tr>
        </tbody>
      </table>
    </div>
  </section>
</main>

<footer>
  Metrics loaded from <code>Experiments/metrics/</code> and <code>Data/</code>.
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
  let rows = P2.filter(r => r.b === blk).filter(r => {{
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
  document.getElementById('p2Stats').textContent = `${{rows.length}} days · MAE = ${{mae.toFixed(2)}} d · 90% band coverage = ${{cov.toFixed(1)}}%`;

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
    <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;max-width:${{W}}px;height:auto;background:#fff;border:1px solid #dcdcd2;border-radius:6px;">
      ${{grid}}
      <polygon points="${{bandPts}}" fill="#2d6a4f" fill-opacity="0.18" />
      <polyline points="${{truePts}}" fill="none" stroke="#334155" stroke-width="1.3" stroke-opacity="0.7" />
      <polyline points="${{meanPts}}" fill="none" stroke="#1b4332" stroke-width="2.1" />
      ${{xlabels}}
      <text x="${{pl+8}}" y="15" font-size="11" fill="#334155">━ Observed 7d wet days</text>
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
  document.getElementById('artCount').textContent = `Showing ${{filtered.length}} / ${{ARTS.length}}`;
  document.getElementById('artList').innerHTML = filtered.slice(0, 60).map(a => {{
    const doiLink = a.doi ? `<a href="https://doi.org/${{encodeURIComponent(a.doi)}}" target="_blank" rel="noopener">DOI: ${{esc(a.doi)}}</a>` : '';
    const leakCls = a.leak.includes('STATIC') ? 'pill warn' : 'pill';
    return `<div class="article-card">
      <h4>${{esc(a.title)}}</h4>
      <div style="margin-bottom:4px;">
        <span class="pill">${{esc(a.topic.replace(/_/g,' '))}}</span>
        <span class="${{leakCls}}">${{esc(a.leak)}}</span>
        <span class="muted">${{esc(a.journal)}} (${{esc(a.year)}}) · Citations: ${{a.cited}} · OA: ${{esc(a.oa)}} ${{doiLink ? '· ' + doiLink : ''}}</span>
      </div>
      <div style="font-size:0.83rem;color:#334155;">${{esc(a.abs)}}…</div>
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
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
