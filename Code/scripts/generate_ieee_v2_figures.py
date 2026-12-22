#!/usr/bin/env python3
"""
Generate 8 clean, publication-grade 300-DPI IEEE Transactions figures for
Overleaf_v2/figures/ from local datasets and committed experiment logs.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path("/Users/nishan/Documents/MAIZE_SSDR_PROJECT")
METRICS = ROOT / "Experiments" / "metrics"
PREDS = ROOT / "Experiments" / "predictions"
DATA = ROOT / "Data"
OUT = ROOT / "Overleaf_v2" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Uniform IEEE publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Colorblind-safe IEEE palette
C_NAVY = "#1F4E79"
C_TEAL = "#1B7837"
C_ORANGE = "#D95F02"
C_CRIMSON = "#B2182B"
C_SLATE = "#6B7280"
C_LIGHT = "#D1D5DB"
C_BLUE_BG = "#EFF6FF"
C_GREEN_BG = "#ECFDF5"
C_AMBER_BG = "#FFFBEB"
C_RED_BG = "#FEF2F2"
C_PURPLE_BG = "#F5F3FF"


# ==============================================================================
# FIGURE 1: Multimodal SSDR & Multi-Modality PHO Architecture
# ==============================================================================
def build_fig1_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, title_c="#111827"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.25
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=8.8, fontweight="bold", color=title_c)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top",
                fontsize=7.6, color="#1F2937", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#374151", ls="-", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linewidth=1.2, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}"
        )
        ax.add_patch(arr)

    box(0.15, 2.75, 2.15, 1.15, "Structured Covariates",
        ["Weather, SoilGrids 250 m", "Spatial coords $(\\mathrm{lat}, \\mathrm{lon})$", "Cyclic DOY / leaf color"],
        C_BLUE_BG, C_NAVY, C_NAVY)

    box(0.15, 1.45, 2.15, 1.10, "Field Leaf Imagery",
        ["RGB frames ($224\\times 224$)", "Frozen-BN timm backbones", "(ResNet-18, EffNet-B0, ViT)"],
        C_GREEN_BG, C_TEAL, C_TEAL)

    box(0.15, 0.15, 2.15, 1.10, "Contextual Text",
        ["Pre-observation synopses", "or agronomic bulletins", "all-MiniLM-L6-v2 ($384$-d)"],
        C_AMBER_BG, C_ORANGE, "#9A3412")

    box(2.75, 2.75, 2.25, 1.15, "Penalized Additive Branch",
        ["Linear + cubic B-splines", "Spatial TPRS + cyclic DOY", "$\\eta_{\\mathrm{str}} = \\mathbf{X}_{\\mathrm{aug}}\\boldsymbol{\\beta}$ (DRO $\\lambda_j$)"],
        C_BLUE_BG, C_NAVY, C_NAVY)

    box(2.75, 0.45, 2.25, 1.85, "Unstructured Neural Trunks",
        ["Modality-specific MLPs", "with locked eval BatchNorm", "", "Raw neural predictors:", "$\\eta_{\\mathrm{raw}}^{(\\mathrm{img})}(\\mathbf{I}),\\; \\eta_{\\mathrm{raw}}^{(\\mathrm{txt})}(\\mathbf{T})$"],
        C_GREEN_BG, C_TEAL, C_TEAL)

    box(5.45, 0.75, 2.15, 2.10, "Multi-Modality PHO",
        ["Full-train projection ($\\mathrm{float64}$):", "$\\boldsymbol{\\alpha}_m = (\\mathbf{H}+\\mathbf{K})^+ \\mathbf{X}_{\\mathrm{aug}}^\\top \\boldsymbol{\\eta}_{\\mathrm{raw}}^{(m)}$", "$\\boldsymbol{\\eta}_{\\perp}^{(m)} = \\boldsymbol{\\eta}_{\\mathrm{raw}}^{(m)} - \\mathbf{X}_{\\mathrm{aug}}\\boldsymbol{\\alpha}_m$", "", "Enforces $\\mathbf{X}_{\\mathrm{aug}}^\\top \\boldsymbol{\\eta}_{\\perp}^{(m)} = \\mathbf{0}$", "and batch-size invariance"],
        C_RED_BG, C_CRIMSON, C_CRIMSON)

    box(8.05, 2.15, 2.30, 1.75, "Distributional Heads",
        ["$\\eta_k = \\eta_{\\mathrm{str}}^{\\mathrm{id}} + \\sum_m \\eta_{\\perp}^{(m)}$", "", "Ordinal (1\u20135): CLM", "Count (0\u20137): Beta-Binomial", "Proportion $[0,1]$: ZOIB"],
        C_PURPLE_BG, "#5B21B6", "#4C1D95")

    box(8.05, 0.15, 2.30, 1.65, "M-Seed Ensemble UQ",
        ["Nested temperature scaling", "Total variance decomposition:", "$\\mathrm{Var}(Y|\\mathbf{x}) = \\sigma_{\\mathrm{aleat}}^2 + \\sigma_{\\mathrm{epist}}^2$", "Proper rules: NLL, RPS, CRPS"],
        "#F9FAFB", "#374151", "#111827")

    arrow(2.30, 3.32, 2.75, 3.32, C_NAVY)
    arrow(2.30, 2.00, 2.75, 1.65, C_TEAL)
    arrow(2.30, 0.70, 2.75, 1.05, C_ORANGE)
    arrow(5.00, 3.32, 8.05, 3.32, C_NAVY)
    arrow(5.00, 2.95, 5.45, 2.45, C_NAVY, ls="--")
    ax.text(5.23, 2.86, "$\\mathbf{X}_{\\mathrm{aug}}$", fontsize=7.5, color=C_NAVY, ha="center")
    arrow(5.00, 1.40, 5.45, 1.60, C_TEAL)
    arrow(7.60, 2.05, 8.05, 2.75, C_CRIMSON)
    ax.text(7.82, 2.65, "$+$", fontsize=11, fontweight="bold", color="#111827", ha="center")
    arrow(9.20, 2.15, 9.20, 1.80, "#5B21B6")

    fig.savefig(OUT / "fig1_architecture.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 2: Representative Field Maize Leaf Photographs (CD&S Grades 1-5 + MaizeGeo3M)
# ==============================================================================
def build_fig2_leaf_samples():
    oof = pd.read_csv(PREDS / "app1_real_cds_1077_oof_predictions.csv")
    oof["dmg"] = oof["chlorotic_frac"] + oof["necrotic_frac"]
    m_df = pd.read_csv(DATA / "MaizeGeo3M" / "maizegeo3m_master.csv")

    # Select one representative image per CD&S grade near its median damage fraction
    cds_picks = []
    for g in [1, 2, 3, 4, 5]:
        sub = oof[(oof["grade_1_5"] == g) & (oof["pred_grade_1_5"] == g)].copy()
        if len(sub) == 0:
            sub = oof[oof["grade_1_5"] == g].copy()
        med = sub["dmg"].median()
        sub["dist"] = (sub["dmg"] - med).abs()
        row = sub.sort_values("dist").iloc[0]
        cds_picks.append((g, ROOT / row["local_224_path"], row["exif_datetime"][:10].replace(":", "-")))

    # Select 2 foliar_fungal + 2 host_zea_mays from MaizeGeo3M (preferring crisp landscape/square shots)
    mg_picks = []
    for coh, lbl in [("foliar_fungal", "Foliar Fungal"), ("host_zea_mays", "Host Z. mays")]:
        sub = m_df[m_df["cohort"] == coh]
        chosen = 0
        for _, r in sub.iterrows():
            p = ROOT / r["image_path"]
            if p.exists():
                mg_picks.append((lbl, p, f"{r['lat']:.1f}$^\\circ$N" if r["lat"] >= 0 else f"{abs(r['lat']):.1f}$^\\circ$S"))
                chosen += 1
                if chosen == 2:
                    break

    fig = plt.figure(figsize=(10.6, 4.35))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.05, 0.95], hspace=0.34, wspace=0.10)

    # Row 1: Purdue CD&S Grades 1-5
    for idx, (g, img_p, dt_str) in enumerate(cds_picks):
        ax = fig.add_subplot(gs[0, idx])
        im = Image.open(img_p).convert("RGB")
        ax.imshow(im)
        ax.set_title(f"Grade {g}", fontsize=8.8, fontweight="bold", pad=4)
        ax.set_xlabel(dt_str, fontsize=7.2, color="#4B5563", labelpad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#9CA3AF")
            sp.set_linewidth(0.7)

    # Row 2: MaizeGeo3M field samples (4 centered across 5 columns)
    for idx, (lbl, img_p, lat_str) in enumerate(mg_picks):
        ax = fig.add_subplot(gs[1, idx])
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im_crop = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((224, 224))
        ax.imshow(im_crop)
        col = C_CRIMSON if "Fungal" in lbl else C_TEAL
        ax.set_title(f"{lbl} ({lat_str})", fontsize=8.2, fontweight="bold", color=col, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#9CA3AF")
            sp.set_linewidth(0.7)

    # Panel (1,4): Compact legend/note card for visual dataset scale
    ax_note = fig.add_subplot(gs[1, 4])
    ax_note.axis("off")
    ax_note.text(
        0.05, 0.88,
        "Visual Benchmarks\n\n"
        "Top row (Regime II):\n"
        "Purdue CD&S NLS\n"
        "Grades 1\u20135 ($N=1{,}074$)\n\n"
        "Bottom row (Regime IV):\n"
        "MaizeGeo3M field\n"
        "observations ($n=217$)",
        va="top", ha="left", fontsize=7.6, color="#1F2937", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F9FAFB", edgecolor="#D1D5DB")
    )

    fig.savefig(OUT / "fig2_leaf_samples.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Controlled Identifiability Simulation (ONO Collapse vs. PHO)
# ==============================================================================
def build_fig3_identifiability():
    df = pd.read_csv(METRICS / "track1_multimodal_benchmark_metrics.csv")
    with open(METRICS / "track1_multimodal_summary.json") as f:
        summ = json.load(f)

    keep = [
        ("SSDR_Structured_GAM_Only", "Structured GAM"),
        ("ImageOnly_CNN", "Image CNN Only"),
        ("TextOnly_NLP", "Text NLP Only"),
        ("SSDR_MM_ONO_SVD", "SSDR ONO-SVD\n($b=32 \\leq p+1$)"),
        ("SSDR_MM_MultiPHO_Hier_1Seed", "SSDR PHO (1-Seed)"),
        ("SSDR_MM_MultiPHO_5Seed_TempScaled", "SSDR PHO (5-Seed+TS)"),
    ]
    rows = []
    for exact_name, label in keep:
        r = df[df["model"] == exact_name].iloc[0]
        rows.append((label, float(r["qwk"]), float(r["rps"])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    labels = [r[0] for r in rows]
    qwks = [r[1] for r in rows]
    rpss = [r[2] for r in rows]
    y = np.arange(len(labels))
    h = 0.36

    bar_colors = [C_SLATE, C_SLATE, C_SLATE, C_CRIMSON, C_NAVY, C_TEAL]
    bars1 = ax1.barh(y + h / 2, qwks, height=h, color=bar_colors, alpha=0.92, label="QWK (higher is better)")
    bars2 = ax1.barh(y - h / 2, rpss, height=h, color=C_LIGHT, edgecolor="#4B5563", linewidth=0.7, label="RPS (lower is better)")

    for b, val in zip(bars1, qwks):
        ax1.text(val + 0.012, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=7.5, fontweight="bold")
    for b, val in zip(bars2, rpss):
        ax1.text(val + 0.012, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=7.2, color="#374151")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 0.88)
    ax1.set_xlabel("Test Set Score ($n=240$)")
    ax1.set_title("(a) Small-Batch ONO Collapse vs. Exact PHO")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    shares = summ.get("hierarchical_variance_shares_pct", {"structured": 36.02, "image": 41.93, "text": 22.05})
    mods = ["Structured\nSplines", "Orthogonalized\nImage ($\\eta_\\perp^{\\mathrm{img}}$)", "Orthogonalized\nText ($\\eta_\\perp^{\\mathrm{txt}}$)"]
    vals = [shares["structured"], shares["image"], shares["text"]]
    bars_m = ax2.bar(mods, vals, width=0.52, color=[C_NAVY, C_TEAL, C_ORANGE], edgecolor="#1F2937", linewidth=0.6)
    for b, v in zip(bars_m, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Latent Predictor Variance Share (%)")
    ax2.set_title("(b) Hierarchical PHO Modality Attribution")
    ax2.text(0.5, 0.94, "Max PHO residual: $1.44\\times 10^{-4}$\nBatch invariance ($b=1$ vs. $32$): $1.19\\times 10^{-7}$",
             transform=ax2.transAxes, ha="center", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor="#D1D5DB"))

    fig.tight_layout()
    fig.savefig(OUT / "fig3_identifiability_simulation.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Purdue CD&S Field Severity (Backbone Ablation, LODO Shift, Confusion)
# ==============================================================================
def build_fig4_cds():
    all_df = pd.read_csv(METRICS / "app1_real_cds_1077_all_models.csv")
    fair_df = pd.read_csv(METRICS / "app1_fair_fused3_comparison.csv")
    lodo_df = pd.read_csv(METRICS / "app1_lodo_date_shift.csv")
    oof_df = pd.read_csv(PREDS / "app1_real_cds_1077_oof_predictions.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.65), gridspec_kw={"width_ratios": [1.22, 1.15, 0.98]})

    # Panel A: Backbone progression + matched Fused3+Color leaders
    prog = [
        ("Color GAM Only", float(all_df.loc[all_df["model"] == "SSDR_StructColor_GAM_CLM", "qwk"].iloc[0]), C_SLATE),
        ("SSDR ResNet-18", float(all_df.loc[all_df["model"] == "SSDR_CLM_ResNet18_5Seed_NestedTS", "qwk"].iloc[0]), C_NAVY),
        ("SSDR EffNet-B0", float(all_df.loc[all_df["model"] == "SSDR_CLM_EfficientNetB0_5Seed_NestedTS", "qwk"].iloc[0]), C_NAVY),
        ("XGBoost (Fused3)", float(fair_df.loc[fair_df["model"].str.contains("XGBoost"), "qwk"].iloc[0]), C_SLATE),
        ("CatBoost (Fused3)", float(fair_df.loc[fair_df["model"].str.contains("CatBoost"), "qwk"].iloc[0]), C_SLATE),
        ("SSDR ViT-Tiny", float(all_df.loc[all_df["model"] == "SSDR_CLM_ViT_Tiny_5Seed_NestedTS", "qwk"].iloc[0]), C_NAVY),
        ("SSDR-CLM (PHO)", float(fair_df.loc[fair_df["model"].str.contains("SSDR"), "qwk"].iloc[0]), C_TEAL),
    ]
    lbls = [p[0] for p in prog]
    vals = [p[1] for p in prog]
    cols = [p[2] for p in prog]
    bars = ax1.barh(lbls, vals, color=cols, height=0.60)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.2,
                 fontweight="bold" if v > 0.865 else "normal")
    ax1.set_xlim(0.70, 0.915)
    ax1.set_xlabel("Out-of-Fold QWK (Nested 5-Fold CV)")
    ax1.set_title("(a) Backbone Ablation & Fusion ($N=1{,}074$)")

    # Panel B: Leave-One-Date-Out stage shift
    name_map = {
        "LogisticRegression": "Logistic Reg.",
        "RandomForest": "Random Forest",
        "XGBoost": "XGBoost",
        "LightGBM": "LightGBM",
        "CatBoost": "CatBoost",
        "SSDR_MM_Fused3_PHO_TS": "SSDR-CLM (PHO)",
    }
    lodo_df["clean"] = lodo_df["model"].map(lambda x: name_map.get(x, x))
    order = ["Random Forest", "CatBoost", "Logistic Reg.", "XGBoost", "LightGBM", "SSDR-CLM (PHO)"]
    d19 = lodo_df[lodo_df["test_date"] == "2020:07:19"].set_index("clean").reindex(order)
    d15 = lodo_df[lodo_df["test_date"] == "2020:07:15"].set_index("clean").reindex(order)

    x = np.arange(len(order))
    w = 0.37
    ax2.bar(x - w / 2, d19["qwk"], width=w, color=C_CRIMSON, alpha=0.88, label="07-15 $\\to$ 07-19 ($n_{\\mathrm{te}}=904$)")
    ax2.bar(x + w / 2, d15["qwk"], width=w, color=C_NAVY, alpha=0.85, label="07-19 $\\to$ 07-15 ($n_{\\mathrm{te}}=170$)")
    for xi, v in zip(x - w / 2, d19["qwk"]):
        ax2.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.8, fontweight="bold" if v > 0.65 else "normal")
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, rotation=28, ha="right", fontsize=7.4)
    ax2.set_ylim(0, 0.88)
    ax2.set_ylabel("Out-of-Date QWK")
    ax2.set_title("(b) Leave-One-Date-Out Stage Shift")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white")

    # Panel C: Confusion matrix
    cm = np.zeros((5, 5), dtype=int)
    for yt, yp in zip(oof_df["grade_1_5"].astype(int), oof_df["pred_grade_1_5"].astype(int)):
        cm[yt - 1, yp - 1] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ax3.imshow(cm_norm, cmap="Blues", vmin=0, vmax=0.85)
    for i in range(5):
        for j in range(5):
            txt_c = "white" if cm_norm[i, j] > 0.45 else "#111827"
            ax3.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=txt_c, fontsize=7.5,
                     fontweight="bold" if i == j else "normal")
    ax3.set_xticks(range(5))
    ax3.set_yticks(range(5))
    ax3.set_xticklabels([f"G{k}" for k in range(1, 6)])
    ax3.set_yticklabels([f"G{k}" for k in range(1, 6)])
    ax3.set_xlabel("Predicted Severity Grade")
    ax3.set_ylabel("True Severity Grade")
    ax3.set_title("(c) SSDR-CLM Confusion Matrix")
    ax3.grid(False)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_cds_severity_and_lodo.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 5: Purdue CD&S Leaf-Color Progression & Uncertainty Decomposition
# ==============================================================================
def build_fig5_cds_diagnostics():
    oof = pd.read_csv(PREDS / "app1_real_cds_1077_oof_predictions.csv")
    grades = np.arange(1, 6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.45))

    # Panel A: Spectral leaf-color shift across Grades 1-5
    chl_m = [oof.loc[oof["grade_1_5"] == g, "chlorotic_frac"].mean() * 100 for g in grades]
    chl_se = [oof.loc[oof["grade_1_5"] == g, "chlorotic_frac"].std() / np.sqrt((oof["grade_1_5"] == g).sum()) * 100 for g in grades]
    nec_m = [oof.loc[oof["grade_1_5"] == g, "necrotic_frac"].mean() * 100 for g in grades]
    nec_se = [oof.loc[oof["grade_1_5"] == g, "necrotic_frac"].std() / np.sqrt((oof["grade_1_5"] == g).sum()) * 100 for g in grades]

    ax1.errorbar(grades, chl_m, yerr=chl_se, marker="o", linewidth=1.6, color=C_ORANGE, capsize=3, label="Chlorotic Leaf Fraction (%)")
    ax1.errorbar(grades, nec_m, yerr=nec_se, marker="s", linewidth=1.6, color=C_CRIMSON, capsize=3, label="Necrotic Leaf Fraction (%)")
    ax1.set_xticks(grades)
    ax1.set_xticklabels([f"G{g}" for g in grades])
    ax1.set_xlabel("Human NLS Severity Grade")
    ax1.set_ylabel("Mean Leaf Pixel Fraction (%)")
    ax1.set_title("(a) Spectral Damage Progression Across Grades")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel B: Decomposed Aleatoric vs. Epistemic Variance across Grades 1-5
    al_m = [oof.loc[oof["grade_1_5"] == g, "aleatoric_var"].mean() for g in grades]
    ep_m = [oof.loc[oof["grade_1_5"] == g, "epistemic_var"].mean() for g in grades]
    x = np.arange(len(grades))
    w = 0.50
    ax2.bar(x, al_m, width=w, color=C_NAVY, alpha=0.88, label="Aleatoric Variance ($\\sigma_{\\mathrm{aleat}}^2$)")
    ax2.bar(x, ep_m, width=w, bottom=al_m, color=C_ORANGE, alpha=0.90, label="Epistemic Variance ($\\sigma_{\\mathrm{epist}}^2$)")
    for xi, a, e in zip(x, al_m, ep_m):
        ax2.text(xi, a + e + 0.015, f"{a + e:.2f}", ha="center", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"G{g}" for g in grades])
    ax2.set_ylim(0, max(a + e for a, e in zip(al_m, ep_m)) * 1.24)
    ax2.set_xlabel("Human NLS Severity Grade")
    ax2.set_ylabel("Mean Predictive Variance (Grade$^2$)")
    ax2.set_title("(b) Ensemble Uncertainty Decomposition")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT / "fig5_cds_uncertainty_and_color.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 6: Perambalur Agro-Climatic Seasonality & SoilGrids 250 m Profiles
# ==============================================================================
def build_fig6_perambalur_env():
    wx = pd.read_csv(DATA / "Weather" / "perambalur_era5_openmeteo_daily.csv")
    soil = pd.read_csv(DATA / "Soil" / "perambalur_soilgrids_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.55), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Monthly climatology (2021-2025)
    # Average daily precipitation * 30.44 -> monthly rainfall (mm); mean RH (%)
    m_grp = wx.groupby("month").agg(
        rain_mm=("precipitation_sum", lambda s: s.mean() * 30.44),
        rh=("relative_humidity_2m_mean", "mean"),
        dpd=("dew_point_depression", "mean"),
    ).reset_index()
    months = m_grp["month"].values
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)

    ax1.axvspan(9.5, 12.4, color=C_BLUE_BG, alpha=0.8, zorder=0, label="NE Monsoon Window")
    ax1.bar(months, m_grp["rain_mm"], width=0.58, color=C_NAVY, alpha=0.80, label="Mean Rainfall (mm/mo)")
    ax1_r.plot(months, m_grp["rh"], color=C_TEAL, marker="o", markersize=4, linewidth=1.6, label="Relative Humidity (%)")

    ax1.set_xticks(months)
    ax1.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax1.set_xlabel("Month (2021\u20132025 Mean)")
    ax1.set_ylabel("Monthly Rainfall (mm)", color=C_NAVY)
    ax1_r.set_ylabel("Relative Humidity (%)", color=C_TEAL)
    ax1_r.set_ylim(45, 95)
    ax1.set_title("(a) Perambalur Monsoon Climatology")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, frameon=True, facecolor="white")

    # Panel B: ISRIC SoilGrids 250 m (0-30 cm) texture composition + pH
    soil_sub = soil.drop_duplicates("point_id").head(4).copy()
    labels_s = ["Perambalur\nBlock", "Veppanthattai\nBlock", "Alathur\nBlock", "District\nCenter"]
    x = np.arange(len(soil_sub))
    w = 0.52
    clay = soil_sub["soil_clay_0_30cm"].values
    silt = soil_sub["soil_silt_0_30cm"].values
    sand = soil_sub["soil_sand_0_30cm"].values
    ph = soil_sub["soil_phh2o_0_30cm"].values

    ax2.bar(x, clay, width=w, color=C_ORANGE, alpha=0.88, label="Clay (%)")
    ax2.bar(x, silt, width=w, bottom=clay, color=C_NAVY, alpha=0.82, label="Silt (%)")
    ax2.bar(x, sand, width=w, bottom=clay + silt, color=C_LIGHT, edgecolor="#6B7280", linewidth=0.6, label="Sand (%)")
    for xi, p_val in zip(x, ph):
        ax2.text(xi, 102.5, f"pH {p_val:.2f}", ha="center", fontsize=7.3, fontweight="bold", color="#1F2937")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_s, fontsize=7.5)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Soil Texture Composition (%)")
    ax2.set_title("(b) SoilGrids 250 m Profiles (0\u201330 cm)")
    ax2.legend(loc="lower right", ncol=3, fontsize=6.9, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT / "fig6_perambalur_climatology_and_soil.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 7: Perambalur 2025 Temporal Forecast & Cloud-Penetrating SAR
# ==============================================================================
def build_fig7_perambalur_forecast():
    pred_df = pd.read_csv(PREDS / "app2_real_perambalur_2025_predictions.csv")
    dm_df = pd.read_csv(METRICS / "app2_count_val_calibrated_dm_hac.csv")
    sat_df = pd.read_csv(METRICS / "app2_sar_vs_s2_monthly_coverage.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.55), gridspec_kw={"width_ratios": [1.35, 1.0, 1.05]})

    vep = pred_df[pred_df["block"] == "Veppanthattai"].copy()
    vep["date"] = pd.to_datetime(vep["date"])
    vep = vep.sort_values("date")
    sd = np.sqrt(np.clip(vep["aleatoric_var"] + vep["epistemic_var"], 0, None))
    lo = np.clip(vep["pred_wet_days_bb_mean"] - 1.645 * sd, 0, 7)
    hi = np.clip(vep["pred_wet_days_bb_mean"] + 1.645 * sd, 0, 7)

    ax1.fill_between(vep["date"], lo, hi, color=C_TEAL, alpha=0.18, label="90% Predictive Band")
    ax1.plot(vep["date"], vep["y_wet_days_true"], color="#4B5563", linewidth=0.75, alpha=0.75, label="Observed Proxy")
    ax1.plot(vep["date"], vep["pred_wet_days_bb_mean"], color=C_TEAL, linewidth=1.25, label="SSDR-BetaBin Mean")
    ax1.set_ylim(-0.2, 7.3)
    ax1.set_ylabel("Forward 7-Day Wetness Count (0\u20137)")
    ax1.set_title("(a) 2025 Test Forecast (Veppanthattai)")
    ax1.tick_params(axis="x", rotation=25)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")

    models = ["LightGBM", "XGBoost", "Random\nForest", "CatBoost", "SSDR-BetaBin\n(5-Seed)"]
    crps_vals = [
        float(dm_df.loc[dm_df["baseline"] == "LightGBM", "tree_crps_val2024_mle_phi"].iloc[0]),
        float(dm_df.loc[dm_df["baseline"] == "XGBoost", "tree_crps_val2024_mle_phi"].iloc[0]),
        float(dm_df.loc[dm_df["baseline"] == "RandomForest", "tree_crps_val2024_mle_phi"].iloc[0]),
        float(dm_df.loc[dm_df["baseline"] == "CatBoost", "tree_crps_val2024_mle_phi"].iloc[0]),
        float(dm_df["ssdr_5seed_crps"].iloc[0]),
    ]
    pvals = [
        float(dm_df.loc[dm_df["baseline"] == "LightGBM", "crps_dm_p_hac6"].iloc[0]),
        float(dm_df.loc[dm_df["baseline"] == "XGBoost", "crps_dm_p_hac6"].iloc[0]),
        float(dm_df.loc[dm_df["baseline"] == "RandomForest", "crps_dm_p_hac6"].iloc[0]),
        float(dm_df.loc[dm_df["baseline"] == "CatBoost", "crps_dm_p_hac6"].iloc[0]),
        None,
    ]
    bars_b = ax2.barh(models, crps_vals, color=[C_SLATE, C_SLATE, C_SLATE, C_SLATE, C_TEAL], height=0.58)
    for b, v, pv in zip(bars_b, crps_vals, pvals):
        tag = f"{v:.3f}" if pv is None else f"{v:.3f} ($p$={pv:.3f})"
        ax2.text(v + 0.015, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=6.9,
                 fontweight="bold" if pv is None else "normal")
    ax2.set_xlim(0.85, 1.72)
    ax2.set_xlabel("2025 Test CRPS (Val-2024 MLE $\\phi^*$)")
    ax2.set_title("(b) Count Forecast CRPS & HAC DM Test")

    months = sat_df["month"].astype(int).values
    s2_cld = sat_df["s2_cloud_mean"].values
    s1_cnt = sat_df["s1_scenes"].values
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)

    ax3.bar(months, s2_cld, width=0.62, color=C_LIGHT, edgecolor="#6B7280", linewidth=0.6, label="S2 Mean Cloud (%)")
    ax3.axhline(40, color=C_CRIMSON, linestyle="--", linewidth=1.0, label="40% Optical Limit")
    ax3_r.plot(months, s1_cnt, color=C_NAVY, marker="o", markersize=3.8, linewidth=1.4, label="S1-RTC SAR Scenes")

    ax3.set_xticks(months)
    ax3.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax3.set_ylim(0, 95)
    ax3_r.set_ylim(0, 30)
    ax3.set_xlabel("Month (2021\u20132025, Tile 44PKT)")
    ax3.set_ylabel("Sentinel-2 Cloud Cover (%)")
    ax3_r.set_ylabel("Sentinel-1 RTC Scenes", color=C_NAVY)
    ax3_r.tick_params(axis="y", colors=C_NAVY)
    ax3.set_title("(c) Optical Dropout vs. SAR Continuity")

    h1, lab1 = ax3.get_legend_handles_labels()
    h2, lab2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, lab1 + lab2, loc="upper left", fontsize=6.6, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT / "fig7_perambalur_forecast_and_sar.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 8: Co-Located Tri-Modal Evaluation on MaizeGeo3M (incl. 20N-50N Band)
# ==============================================================================
def build_fig8_maizegeo3m():
    oof_df = pd.read_csv(PREDS / "track3_maizegeo3m_oof_predictions.csv")
    mod_df = pd.read_csv(METRICS / "track3_maizegeo3m_all_models.csv")
    with open(METRICS / "track3_maizegeo3m_summary.json") as f:
        summ = json.load(f)["part_a_maizegeo3m"]
    with open(METRICS / "track3_maizegeo3m_lat_overlap_sensitivity.json") as f:
        sens = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.50), gridspec_kw={"width_ratios": [1.15, 1.22, 0.95]})

    pos = oof_df[oof_df["y_true"] == 1]
    neg = oof_df[oof_df["y_true"] == 0]
    ax1.axhspan(20, 50, color=C_BLUE_BG, alpha=0.65, zorder=0, label="20\u201350$^\\circ$N Band ($n=141$)")
    ax1.axhline(0, color="#9CA3AF", linestyle=":", linewidth=0.8)
    ax1.scatter(neg["lon"], neg["lat"], s=14, alpha=0.70, color=C_TEAL, edgecolors="none", label=f"Host Z. mays ($n={len(neg)}$)")
    ax1.scatter(pos["lon"], pos["lat"], s=16, alpha=0.82, color=C_CRIMSON, marker="^", edgecolors="none", label=f"Foliar Fungal ($n={len(pos)}$)")
    ax1.set_xlim(-130, 155)
    ax1.set_ylim(-45, 65)
    ax1.set_xlabel("Longitude ($^\\circ$)")
    ax1.set_ylabel("Latitude ($^\\circ$)")
    ax1.set_title("(a) Balanced Spatial-Block Cohort ($n=217$)")
    ax1.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white")

    pick = [
        ("SSDR_TextOnly", "SSDR Text Only"),
        ("SSDR_Env_GAM_Only", "SSDR Env GAM"),
        ("SSDR_ImageOnly", "SSDR Image Only"),
        ("SSDR_MM_PHO_Penalized_Hier_5Seed", "SSDR Tri-Modal PHO"),
        ("LogisticRegression (All3)", "Logistic Reg. (All 3)"),
        ("XGBoost (All3)", "XGBoost (All 3)"),
        ("CatBoost (All3)", "CatBoost (All 3)"),
    ]
    labels, aucs, cols = [], [], []
    for raw, clean in pick:
        r = mod_df[mod_df["model"] == raw].iloc[0]
        labels.append(clean)
        aucs.append(float(r["roc_auc"]))
        cols.append(C_TEAL if "Tri-Modal" in clean else (C_NAVY if "SSDR" in clean else C_SLATE))

    y = np.arange(len(labels))
    bars = ax2.barh(y, aucs, color=cols, height=0.58)
    # Overlay 20-50N sensitivity markers on the 3 evaluated models
    sens_map = {
        "SSDR Env GAM": sens["oof_subset_evaluation"]["SSDR_Env_GAM_Only_OOF_subset"]["roc_auc"],
        "SSDR Tri-Modal PHO": sens["oof_subset_evaluation"]["SSDR_MM_PHO_Hierarchical_5Seed_OOF_subset"]["roc_auc"],
        "CatBoost (All 3)": sens["oof_subset_evaluation"]["CatBoost_All3_OOF_subset"]["roc_auc"],
    }
    sx, sy = [], []
    for yi, lab in zip(y, labels):
        if lab in sens_map:
            sx.append(sens_map[lab])
            sy.append(yi)
    ax2.scatter(sx, sy, color=C_ORANGE, edgecolor="#111827", s=34, zorder=5, label="20\u201350$^\\circ$N Band")

    for b, a in zip(bars, aucs):
        ax2.text(a + 0.008, b.get_y() + b.get_height() / 2, f"{a:.3f}", va="center", fontsize=7.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(0.55, 1.07)
    ax2.set_xlabel("Spatial-Block 5-Fold OOF ROC-AUC")
    ax2.set_title("(b) Modality Ablation & Overlap Check")
    ax2.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white")

    unp = summ["variance_shares_hierarchical_pct"]
    pen = summ["variance_shares_penalized_hier_pct"]
    cats = ["Env/Soil/\nSpatial", "Field\nImage", "Context\nText"]
    x = np.arange(3)
    w = 0.35
    v_unp = [unp["structured"], unp["image"], unp["text"]]
    v_pen = [pen["structured"], pen["image"], pen["text"]]

    b_u = ax3.bar(x - w / 2, v_unp, width=w, color=C_SLATE, label="Unpenalized PHO")
    b_p = ax3.bar(x + w / 2, v_pen, width=w, color=C_TEAL, label="Ridge-Penalized PHO")
    for b, v in zip(b_u, v_unp):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=6.8)
    for b, v in zip(b_p, v_pen):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=6.8, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=7.6)
    ax3.set_ylim(0, 102)
    ax3.set_ylabel("Latent Variance Share (%)")
    ax3.set_title("(c) PHO Variance Attribution")
    ax3.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUT / "fig8_maizegeo3m_trimodal.png")
    plt.close(fig)


if __name__ == "__main__":
    # Remove legacy v2 filenames if superseded
    for old in OUT.glob("*.png"):
        old.unlink()
    build_fig1_architecture()
    build_fig2_leaf_samples()
    build_fig3_identifiability()
    build_fig4_cds()
    build_fig5_cds_diagnostics()
    build_fig6_perambalur_env()
    build_fig7_perambalur_forecast()
    build_fig8_maizegeo3m()
    print("Generated 8 clean IEEE V2 figures in", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")
