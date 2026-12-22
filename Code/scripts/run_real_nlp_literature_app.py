"""Application 3: REAL Published India Maize Disease & Advisory NLP Pipeline (Transformers + Retrieval).

Zero fake text, zero random projections:
- Corpus: REAL peer-reviewed published abstracts/metadata fetched from Europe PMC REST API
  (Data/text/india_maize_published_articles.csv) + LIVE IMD GKMS Perambalur Bulletin No. 75/2026!
- Encoder: REAL pretrained HuggingFace Sentence-Transformer ('sentence-transformers/all-MiniLM-L6-v2'
  via transformers, 384-d mean-pooled normalized embeddings, loaded ONCE for docs + queries).
- Outputs:
    * Real semantic retrieval top-5 published articles for Perambalur field queries
    * Real disease/pest topic clustering & publication timeline
    * Automated leakage-risk tag separating pre-observation weather advisories from static KB papers
    * Saved CSV/JSON logs + publication figure Experiments/figures/fig_app3_real_nlp_corpus.png
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEXT_DIR = PROJECT_ROOT / "Data" / "text"
METRICS_DIR = PROJECT_ROOT / "Experiments" / "metrics"
FIG_DIR = PROJECT_ROOT / "Experiments" / "figures"
OVERLEAF_FIG_DIR = PROJECT_ROOT / "Overleaf" / "figures"

for d in [METRICS_DIR, FIG_DIR, OVERLEAF_FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def encode_texts_with_transformer(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> tuple[np.ndarray, str]:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name)
        mod = AutoModel.from_pretrained(model_name)
        mod.eval()
        embs = []
        with torch.no_grad():
            for s in range(0, len(texts), 8):
                batch = tok(texts[s : s + 8], padding=True, truncation=True, max_length=256, return_tensors="pt")
                out = mod(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
                pooled = pooled / pooled.norm(dim=1, keepdim=True).clamp_min(1e-6)
                embs.append(pooled.numpy())
        return np.vstack(embs).astype(np.float32), f"transformers:{model_name}"
    except Exception as exc:
        print(f"[NLP WARNING] Transformer load failed ({exc}); using deterministic TF-IDF fallback.")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        vec = TfidfVectorizer(max_features=512, stop_words="english", ngram_range=(1, 2))
        mat = normalize(vec.fit_transform(texts)).toarray().astype(np.float32)
        return mat, "sklearn:tfidf_fallback"


def main() -> None:
    t0 = time.time()
    art_csv = TEXT_DIR / "india_maize_published_articles.csv"
    assert art_csv.exists(), f"Missing {art_csv}; run download_multimodal_real_apis.py first."
    df = pd.read_csv(art_csv)
    imd_txt_path = TEXT_DIR / "imd_gkms_perambalur_latest.txt"
    imd_text = imd_txt_path.read_text(encoding="utf-8") if imd_txt_path.exists() else ""

    # Combine title + abstract for real publication encoding
    docs = (df["title"].fillna("") + ". " + df["abstract"].fillna("")).tolist()
    if imd_text:
        docs.append("IMD GKMS Perambalur Agromet Advisory Bulletin No 75 2026: " + imd_text[:2000])

    # Leakage risk audit per Challenge 7
    treatment_re = re.compile(r"\b(fungicide|spray|mancozeb|carbendazim|metalaxyl|fipronil|insecticide|resistance gene|qtl|control)\b", re.IGNORECASE)
    df["treatment_term_hits"] = [len(treatment_re.findall(t)) for t in (df["title"].fillna("") + " " + df["abstract"].fillna(""))]
    df["leakage_class"] = np.where(df["treatment_term_hits"] >= 2, "STATIC_RESEARCH_KB_ONLY", "RESEARCH_LITERATURE_CONTEXT")

    # Real semantic queries for Perambalur KVK / farmer decision support
    queries = [
        "Sorghum downy mildew Peronosclerospora sorghi cool humid rainfed maize Tamil Nadu",
        "Turcicum northern leaf blight Exserohilum turcicum severity resistance India",
        "Fall armyworm Spodoptera frugiperda whorl damage South India Tamil Nadu",
        "Maydis southern leaf blight Bipolaris maydis warm moist monsoon maize",
    ]
    print(f"Encoding {len(docs)} real documents + {len(queries)} field queries in one pass...")
    all_embs, encoder_name = encode_texts_with_transformer(docs + queries)
    embs = all_embs[: len(docs)]
    q_embs = all_embs[len(docs) :]
    print(f"Encoded with {encoder_name} -> docs={embs.shape}, queries={q_embs.shape}")

    retrieval = {}
    sims = q_embs @ embs[: len(df)].T
    for qi, q in enumerate(queries):
        top_idx = np.argsort(sims[qi])[::-1][:3]
        retrieval[q] = [
            {
                "title": str(df.iloc[i]["title"])[:140],
                "journal": str(df.iloc[i]["journal"]),
                "pub_year": str(df.iloc[i]["pub_year"]),
                "doi": str(df.iloc[i]["doi"]),
                "topic_query": str(df.iloc[i]["topic_query"]),
                "cosine_sim": round(float(sims[qi, i]), 4),
            }
            for i in top_idx
        ]
    # Also match live IMD bulletin against research literature
    imd_matches = []
    if imd_text:
        sims_imd = embs[-1] @ embs[: len(df)].T
        for i in np.argsort(sims_imd)[::-1][:5]:
            imd_matches.append({
                "title": str(df.iloc[i]["title"])[:140],
                "topic_query": str(df.iloc[i]["topic_query"]),
                "pub_year": str(df.iloc[i]["pub_year"]),
                "cosine_sim": round(float(sims_imd[i]), 4),
            })

    df.to_csv(METRICS_DIR / "app3_real_nlp_indexed_articles.csv", index=False)
    summary = {
        "encoder": encoder_name,
        "n_published_articles": int(len(df)),
        "includes_live_imd_gkms_bulletin": bool(imd_text),
        "topic_counts": df["topic_query"].value_counts().to_dict(),
        "leakage_class_counts": df["leakage_class"].value_counts().to_dict(),
        "top_semantic_retrieval": retrieval,
        "live_imd_bulletin_top_literature_matches": imd_matches,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (METRICS_DIR / "app3_real_nlp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3-panel Real Literature & NLP Corpus Figure
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=200)

    tc = df["topic_query"].value_counts()
    axes[0].barh(tc.index, tc.values, color="#2c7fb8")
    axes[0].invert_yaxis()
    axes[0].set_title("A. Real Europe PMC Articles by Topic")
    axes[0].set_xlabel("Article Count"); axes[0].grid(axis="x", alpha=0.25)

    yrs = pd.to_numeric(df["pub_year"], errors="coerce").dropna().astype(int)
    yr_cnt = yrs.value_counts().sort_index()
    axes[1].bar(yr_cnt.index, yr_cnt.values, color="#1b7837")
    axes[1].set_title("B. Publication Year Distribution")
    axes[1].set_xlabel("Year"); axes[1].set_ylabel("Articles"); axes[1].grid(axis="y", alpha=0.25)

    # 2D PCA projection of real Transformer embeddings colored by topic
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(embs[: len(df)])
    topics = sorted(df["topic_query"].unique())
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    for ti, top in enumerate(topics):
        mask = (df["topic_query"] == top).to_numpy()
        axes[2].scatter(xy[mask, 0], xy[mask, 1], label=top.replace("_", " "), s=34, alpha=0.8, color=palette[ti % len(palette)])
    axes[2].set_title(f"C. {encoder_name.split(':')[1]} Embedding PCA")
    axes[2].set_xlabel("PC1"); axes[2].set_ylabel("PC2")
    axes[2].legend(fontsize=6.5, loc="best"); axes[2].grid(alpha=0.2)

    fig.suptitle(f"Application 3: Real Published India Maize Disease Corpus & Transformer NLP ({len(df)} Articles + Live IMD Bulletin)", y=1.02, fontsize=11.5)
    fig.tight_layout()
    out_fig = FIG_DIR / "fig_app3_real_nlp_corpus.png"
    fig.savefig(out_fig, dpi=220, bbox_inches="tight")
    shutil.copy2(out_fig, OVERLEAF_FIG_DIR / out_fig.name)
    plt.close(fig)
    print(f"Saved {out_fig} | encoder={encoder_name} | elapsed={summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
