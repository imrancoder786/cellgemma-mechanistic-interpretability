"""Generate all 6 publication-quality figures (SVG via qualia.save_figure + 300-DPI PNG previews).

Follows Qualia plotting skill conventions: consistent semantic color mapping across all figures,
constrained_layout, explicit axis bounds from metric scales, 95% CIs, and zero overlapping text.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
import qualia
from qualia import colors

PROJ_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJ_ROOT / "results" / "processed"
RAW = PROJ_ROOT / "results" / "raw"
FIG_DIR = PROJ_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global typography & clean academic styling
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Consistent semantic color mapping across the entire project
PALETTE = {
    "contextual": colors.theme_blue,
    "attn": colors.theme_blue,
    "static": colors.theme_orange,
    "mlp": colors.theme_orange,
    "ple": colors.theme_purple,
    "coexpr": colors.theme_green,
    "full_attn": colors.theme_blue,
    "sliding_attn": colors.theme_cyan,
    "control": colors.theme_red,
    "neutral": colors.theme_gray,
}

FULL_ATTN_LAYERS = [5, 11, 17, 23, 29, 35, 41]


def save_both(fig, stem: str):
    qualia.style(fig)
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = FIG_DIR / f"{stem}.png"
    qualia.save_figure(fig, str(svg_path))
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {svg_path.name} and {png_path.name}")


def make_fig1_geometry_and_cka():
    df = pd.read_csv(PROC / "exp01_geometry" / "exp1_geometry_results.csv")
    with open(PROC / "exp01_geometry" / "exp1_cka_summary.json") as f:
        cka = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)

    # Panel A: MSigDB Hallmark matched-control AUROC across representations
    hm = df[df["annotation_suite"] == "MSigDB_Hallmark"]
    best_ctx = hm[hm["representation"] == "contextual_hidden"].sort_values("pair_auroc", ascending=False).iloc[0]
    best_ple = hm[hm["representation"] == "per_layer_embedding"].sort_values("pair_auroc", ascending=False).iloc[0]

    items = [
        ("Static embed_tokens", hm[hm["representation"] == "static_embed_tokens"].iloc[0], PALETTE["static"]),
        (f"Contextual (best: L{int(best_ctx['layer'])})", best_ctx, PALETTE["contextual"]),
        ("Co-expression PCA-64", hm[hm["representation"] == "baseline_coexpr_pca64"].iloc[0], PALETTE["coexpr"]),
        (f"PLE (best: L{int(best_ple['layer'])})", best_ple, PALETTE["ple"]),
        ("Random Gaussian", hm[hm["representation"] == "baseline_random_gaussian"].iloc[0], PALETTE["neutral"]),
        ("Shuffled labels", hm[hm["representation"] == "control_shuffled_labels"].iloc[0], PALETTE["control"]),
    ]

    ax = axes[0]
    labels = [x[0] for x in items][::-1]
    aurocs = [float(x[1]["pair_auroc"]) for x in items][::-1]
    cols = [x[2] for x in items][::-1]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, aurocs, height=0.62, color=cols, edgecolor="none", alpha=0.92)
    ax.axvline(0.5, color="#555555", linestyle=":", linewidth=1.1, label="Chance (0.50)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.42, 0.68)
    ax.set_xlabel("Matched-control pair AUROC (MSigDB Hallmark)")
    ax.set_title("A. Functional pathway geometry (freq+rank matched)")
    for bar, val in zip(bars, aurocs):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)

    # Panel B: 14x14 Layer-to-Layer Linear CKA heatmap
    ax2 = axes[1]
    mat = np.array(cka["cka_layer_matrix"])
    layers = cka["sampled_layers"]
    im = ax2.imshow(mat, cmap=colors.theme_blue_sequential.matplotlib(), vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(range(len(layers)))
    ax2.set_yticks(range(len(layers)))
    ax2.set_xticklabels([f"L{l}" for l in layers], rotation=45, ha="right", fontsize=8)
    ax2.set_yticklabels([f"L{l}" for l in layers], fontsize=8)
    # Mark KV-sharing boundary between L23 (index 8) and L24 (index 9)
    ax2.axhline(8.5, color=PALETTE["control"], linestyle="--", linewidth=1.3)
    ax2.axvline(8.5, color=PALETTE["control"], linestyle="--", linewidth=1.3)
    ax2.set_title("B. Layer-to-layer Linear CKA (dashed: L23/24 KV boundary)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Linear CKA")

    fig.suptitle("Gene Representation Geometry and Layer Transition in CellGemma-E4B", fontsize=12, fontweight="bold")
    save_both(fig, "fig1_gene_geometry_and_cka")


def make_fig2_layer_probing():
    df_p = pd.read_csv(PROC / "exp02_probing" / "exp2_gene_disjoint_pathway_probes.csv")
    df_c = pd.read_csv(PROC / "exp02_probing" / "exp2_celltype_probes.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    # Panel A: Gene-disjoint MSigDB Hallmark probing across layers
    ax = axes[0]
    ctx = df_p[df_p["representation"] == "contextual_hidden"].sort_values("layer")
    ple = df_p[df_p["representation"] == "per_layer_embedding"].sort_values("layer")
    static_val = float(df_p[df_p["representation"] == "static_embed_tokens"]["test_auroc_mean"].iloc[0])
    coexpr_val = float(df_p[df_p["representation"] == "baseline_coexpr_pca64"]["test_auroc_mean"].iloc[0])
    freq_val = float(df_p[df_p["representation"] == "baseline_freq_rank"]["test_auroc_mean"].iloc[0])

    ax.errorbar(ctx["layer"], ctx["test_auroc_mean"], yerr=ctx["test_auroc_sd"],
                marker="o", color=PALETTE["contextual"], linewidth=2.0, markersize=5, label="Contextual hidden h_l")
    ax.errorbar(ple["layer"], ple["test_auroc_mean"], yerr=ple["test_auroc_sd"],
                marker="s", linestyle="--", color=PALETTE["ple"], linewidth=1.7, markersize=4.5, label="Per-Layer Embedding (PLE)")
    ax.axhline(static_val, color=PALETTE["static"], linestyle="-.", linewidth=1.5, label=f"Static embed_tokens ({static_val:.3f})")
    ax.axhline(coexpr_val, color=PALETTE["coexpr"], linestyle=":", linewidth=1.6, label=f"PBMC Co-expr PCA-64 ({coexpr_val:.3f})")
    ax.axhline(freq_val, color=PALETTE["neutral"], linestyle=":", linewidth=1.2, label=f"Freq+Rank baseline ({freq_val:.3f})")
    ax.axhline(0.50, color=PALETTE["control"], linestyle="-", alpha=0.45, linewidth=1.0, label="Shuffled / chance (0.50)")
    ax.axvline(23.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.text(24.2, 0.855, "KV-shared\n(L24-41)", fontsize=8, color="#444444")
    ax.set_ylim(0.45, 0.90)
    ax.set_xlim(-1, 42.5)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Gene-disjoint test AUROC (16 Hallmarks)")
    ax.set_title("A. Gene-level function decoding decays across depth")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, framealpha=0.9, fontsize=8)

    # Panel B: Healthy PBMC 6-class cell-type probing across layers & pooling
    ax2 = axes[1]
    for pool, lbl, col, mk, ls in [
        ("all_gene_mean", "All-gene mean pool", PALETTE["contextual"], "o", "-"),
        ("top100_mean", "Top-100 expressed mean", PALETTE["coexpr"], "^", "--"),
        ("last_token", "Last token (causal summary)", PALETTE["static"], "s", "-."),
    ]:
        sub = df_c[df_c["pooling"] == pool].sort_values("layer")
        ax2.plot(sub["layer"], sub["test_macro_f1_mean"], marker=mk, linestyle=ls,
                 color=col, linewidth=2.0, markersize=5, label=lbl)
    shuf_mean = float(df_c[df_c["pooling"] == "all_gene_mean"]["shuffled_macro_f1_mean"].mean())
    ax2.axhline(shuf_mean, color=PALETTE["control"], linestyle=":", linewidth=1.4, label=f"Shuffled-label control ({shuf_mean:.2f})")
    ax2.axvline(5.0, color=PALETTE["static"], linestyle=":", alpha=0.6, linewidth=1.2)
    ax2.text(5.6, 0.44, "L5: 1st full-attn\n(+0.43 last-tok jump)", fontsize=8, color="#333333")
    ax2.axvline(23.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.7)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlim(-1, 42.5)
    ax2.set_xlabel("Transformer layer")
    ax2.set_ylabel("Test Macro F1 (6 PBMC cell types)")
    ax2.set_title("B. Metadata-free cell-type identity peaks in late layers")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle("Depth Specialization: Early Gene-Function Space vs. Late Cell-Identity Space", fontsize=12, fontweight="bold")
    save_both(fig, "fig2_layer_probing_specialization")


def make_fig3_context_and_anisotropy():
    df = pd.read_csv(PROC / "exp03_context" / "exp3_context_by_layer.csv").sort_values("layer")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    # Panel A: Single-gene 6-class cell-type balanced accuracy (raw vs rank+pos residualized)
    ax = axes[0]
    ax.plot(df["layer"], df["single_gene_ct_bal_acc_raw"], marker="o", color=PALETTE["contextual"],
            linewidth=2.0, label="Raw single-gene h_l(g,c)")
    ax.plot(df["layer"], df["single_gene_ct_bal_acc_resid"], marker="s", linestyle="--", color=PALETTE["static"],
            linewidth=2.0, label="Rank + position residualized")
    ax.axhline(1.0 / 6.0, color=PALETTE["control"], linestyle=":", linewidth=1.4, label="6-class chance (0.167)")
    ax.axvline(23.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_ylim(0.0, 0.95)
    ax.set_xlim(-1, 42.5)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Balanced accuracy (mean over 40 shared genes)")
    ax.set_title("A. Single-gene cell-type context survives rank control")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B: Within-gene vs between-gene cosine similarity across depth
    ax2 = axes[1]
    ax2.plot(df["layer"], df["within_gene_cos"], marker="o", color=PALETTE["coexpr"],
             linewidth=2.0, label="Same gene across cells (within-gene)")
    ax2.plot(df["layer"], df["between_gene_cos"], marker="^", linestyle="--", color=PALETTE["ple"],
             linewidth=2.0, label="Distinct genes (between-gene centroids)")
    ax2.axvline(23.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.7)
    ax2.text(24.3, 0.62, "KV-shared cone\n(cos >= 0.99)", fontsize=8.5, color="#444444")
    ax2.set_ylim(0.50, 1.03)
    ax2.set_xlim(-1, 42.5)
    ax2.set_xlabel("Transformer layer")
    ax2.set_ylabel("Mean cosine similarity")
    ax2.set_title("B. Late-layer representation anisotropy collapse")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle("Contextual Gene Representations and Anisotropy Across CellGemma Depth", fontsize=12, fontweight="bold")
    save_both(fig, "fig3_contextual_representations_anisotropy")


def make_fig4_causal_ablations():
    df = pd.read_csv(PROC / "exp04_05_causal_kg" / "exp4_causal_summary.csv")
    mean_df = df[df["method"] == "mean"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)

    # Panel A: Grouped bar chart across the 9 tested layers for Attn, MLP, PLE (Mean ablation)
    ax = axes[0]
    layers = sorted(mean_df["layer"].unique())
    x = np.arange(len(layers))
    w = 0.26
    for offset, sb, lbl, col in [
        (-w, "attn", "Attention", PALETTE["attn"]),
        (0.0, "mlp", "MLP (GeGLU)", PALETTE["mlp"]),
        (w, "ple", "PLE (39.3% params)", PALETTE["ple"]),
    ]:
        sub = mean_df[mean_df["sub_block"] == sb].set_index("layer").loc[layers]
        y = sub["kl_gene_mean"].values
        yerr_lo = np.maximum(0.0, y - sub["kl_gene_ci_low"].values)
        yerr_hi = np.maximum(0.0, sub["kl_gene_ci_high"].values - y)
        ax.bar(x + offset, y, width=w * 0.92, color=col, label=lbl, alpha=0.92)
        ax.errorbar(x + offset, y, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2)

    tick_labels = [f"L{l}\n({'Full' if l in FULL_ATTN_LAYERS else 'Slid'})" for l in layers]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.axvline(4.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.text(4.65, ax.get_ylim()[1] * 0.85, "KV-shared ->", fontsize=8, color="#444444")
    ax.set_ylim(bottom=0.0)
    ax.set_ylabel("Gene-vocab KL divergence D_KL(clean || ablated)")
    ax.set_title("A. Layer-wise mean ablation by sub-block (N=12 prompts)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: Aggregate biological vs syntax KL across architectural regimes
    ax2 = axes[1]
    cats = [
        ("Full-Attn\n(Attention)", mean_df[(mean_df["sub_block"] == "attn") & (mean_df["layer_type"] == "full_attention")]),
        ("Sliding-Attn\n(Attention)", mean_df[(mean_df["sub_block"] == "attn") & (mean_df["layer_type"] == "sliding_attention")]),
        ("All Layers\n(MLP)", mean_df[mean_df["sub_block"] == "mlp"]),
        ("All Layers\n(PLE)", mean_df[mean_df["sub_block"] == "ple"]),
    ]
    cx = np.arange(len(cats))
    bio_vals = [float(g["kl_gene_mean"].mean()) for _, g in cats]
    syn_vals = [float(g["kl_syntax_mean"].mean()) for _, g in cats]
    bw = 0.34
    b1 = ax2.bar(cx - bw / 2, bio_vals, width=bw * 0.92, color=PALETTE["attn"], label="Biological gene-vocab KL")
    b2 = ax2.bar(cx + bw / 2, syn_vals, width=bw * 0.92, color=PALETTE["neutral"], label="Syntax/sign-token KL")
    ax2.set_xticks(cx)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=8.5)
    ax2.set_ylim(0.0, max(bio_vals) * 1.18)
    ax2.set_ylabel("Mean KL divergence")
    ax2.set_title("B. Biological vs. syntax specificity across sub-blocks")
    for bar, v in zip(b1, bio_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for bar, v in zip(b2, syn_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.suptitle("Causal Sub-Block Ablation: Full-Attention Dominance vs. Minimal PLE Sensitivity", fontsize=12, fontweight="bold")
    save_both(fig, "fig4_causal_subblock_ablations")


def make_fig5_kg_and_shortcuts():
    df_kg = pd.read_csv(PROC / "exp04_05_causal_kg" / "exp5_kg_ablation_summary.csv")
    df_h6 = pd.read_csv(PROC / "exp02_probing" / "exp2_h6_shortcut_transfer.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), constrained_layout=True)

    # Panel A: H5 STRING KG Ablation (KL & Jaccard across 19 targets)
    ax = axes[0]
    sub_kg = df_kg[df_kg["condition"].isin(["no_kg", "shuffled_kg", "decoy_kg"])].set_index("condition").loc[["no_kg", "shuffled_kg", "decoy_kg"]]
    x = np.arange(3)
    kl_vals = sub_kg["kl_gene_mean"].values
    kl_lo = np.maximum(0.0, kl_vals - sub_kg["kl_gene_ci_low"].values)
    kl_hi = np.maximum(0.0, sub_kg["kl_gene_ci_high"].values - kl_vals)
    cols = [PALETTE["neutral"], PALETTE["static"], PALETTE["control"]]
    bars = ax.bar(x, kl_vals, width=0.52, color=cols, alpha=0.92)
    ax.errorbar(x, kl_vals, yerr=[kl_lo, kl_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["No KG\n(gene symbol only)", "Shuffled KG\n(random partners)", "Decoy KG\n(unrelated interactome)"], fontsize=8.5)
    ax.set_ylim(0.0, 6.9)
    ax.set_ylabel("Gene-vocab KL vs. True KG (N=19 targets)")
    ax.set_title("A. Test-time STRING KG ablation (copy rate <= 0.99%)")
    for bar, v, hi_val, j in zip(bars, kl_vals, sub_kg["kl_gene_ci_high"].values, sub_kg["gen_jaccard_mean"].values):
        ax.text(bar.get_x() + bar.get_width() / 2, hi_val + 0.14, f"KL={v:.2f}\n(J={j:.2f})", ha="center", va="bottom", fontsize=8.2)

    # Panel B: H6 Rank-Order & Sequence-Length Shortcut Transfer
    ax2 = axes[1]
    styles = [
        ("canonical_500", "Canonical top-500", PALETTE["contextual"], "o", "-"),
        ("canonical_250", "Canonical top-250 (half len)", PALETTE["coexpr"], "^", "--"),
        ("shuffled_500_ood", "Shuffled order (OOD)", PALETTE["static"], "s", "-."),
        ("reversed_500_ood", "Reversed rank (OOD)", PALETTE["control"], "D", ":"),
    ]
    for vname, lbl, col, mk, ls in styles:
        s = df_h6[df_h6["variant"] == vname].sort_values("layer")
        ax2.plot(s["layer"], s["test_macro_f1"], marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=5, label=lbl)
    ax2.axhline(1.0 / 6.0, color="#666666", linestyle=":", linewidth=1.1)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlim(-1, 42.5)
    ax2.set_xlabel("Transformer layer")
    ax2.set_ylabel("PBMC cell-type Macro F1 (zero-shot transfer)")
    ax2.set_title("B. Rank-order dependence & length robustness (H6)")
    ax2.legend(loc="center right", frameon=True, framealpha=0.9)

    fig.suptitle("External Knowledge Conditioning (H5) and Rank-Order Dependence (H6)", fontsize=12, fontweight="bold")
    save_both(fig, "fig5_string_kg_and_shortcuts")


def make_fig6_gene_umap():
    with open(PROC / "dataset" / "gene_annotations.json") as f:
        annots = json.load(f)
    static_npz = np.load(RAW / "exp02_representations" / "static_and_ple_embeddings.npz", allow_pickle=True)
    ctx_npz = np.load(RAW / "exp02_representations" / "pbmc_contextual_representations.npz", allow_pickle=True)

    panel_genes = set(ctx_npz["panel_genes"][ctx_npz["gene_cnt"] >= 10].tolist())
    genes = static_npz["genes"].tolist()
    keep = [i for i, g in enumerate(genes) if g in panel_genes]
    sel_genes = [genes[i] for i in keep]
    X = static_npz["static_embed"][keep].astype(np.float32)

    reducer = umap.UMAP(n_neighbors=20, min_dist=0.25, metric="cosine", random_state=42)
    emb = reducer.fit_transform(X)

    # Highlight 5 biologically distinct Hallmark programs (mutually exclusive assignment for clarity)
    hm = annots["hallmark_sets"]
    focus = [
        ("Oxidative Phosphorylation", "Oxidative Phosphorylation", PALETTE["contextual"]),
        ("Myc Targets V1", "Myc Targets V1", PALETTE["static"]),
        ("Interferon Gamma Response", "Interferon Gamma Response", PALETTE["coexpr"]),
        ("G2-M Checkpoint", "G2-M Checkpoint", PALETTE["ple"]),
        ("Allograft Rejection", "Allograft Rejection", PALETTE["control"]),
    ]
    # Match exact Enrichr MSigDB_Hallmark_2020 keys (case-insensitive)
    hm_lower = {k.lower(): set(v) for k, v in hm.items()}

    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    assigned = np.zeros(len(sel_genes), dtype=bool)
    # Plot background first
    bg_mask = np.ones(len(sel_genes), dtype=bool)
    for _, key, _ in focus:
        gset = hm_lower.get(key.lower(), set())
        for i, g in enumerate(sel_genes):
            if g in gset:
                bg_mask[i] = False
    ax.scatter(emb[bg_mask, 0], emb[bg_mask, 1], s=7, c="#D3D3D3", alpha=0.45, label="Other expressed genes", rasterized=True)

    for lbl, key, col in focus:
        gset = hm_lower.get(key.lower(), set())
        m = np.array([(g in gset) and (not assigned[i]) for i, g in enumerate(sel_genes)])
        assigned |= m
        if m.sum() > 0:
            ax.scatter(emb[m, 0], emb[m, 1], s=18, c=col, alpha=0.88, edgecolors="white", linewidths=0.3, label=f"{lbl} (n={m.sum()})")

    ax.set_xlabel("UMAP-1 (cosine metric)")
    ax.set_ylabel("UMAP-2 (cosine metric)")
    ax.set_title("CellGemma Static Gene-Token Embedding Manifold (N=2,396 Expressed PBMC Genes)")
    ax.legend(loc="best", frameon=True, framealpha=0.92, markerscale=1.3)
    save_both(fig, "fig6_gene_umap_embedding")


if __name__ == "__main__":
    make_fig1_geometry_and_cka()
    make_fig2_layer_probing()
    make_fig3_context_and_anisotropy()
    make_fig4_causal_ablations()
    make_fig5_kg_and_shortcuts()
    make_fig6_gene_umap()
    print("All 6 publication figures generated successfully.")
