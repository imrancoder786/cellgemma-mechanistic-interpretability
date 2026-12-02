"""Build a clean, multi-page vector PDF technical report embedding all verified tables and figures."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

PROJ = Path("cellgemma-mechanistic-interpretability")
FIG_DIR = PROJ / "figures"
PDF_PATH = PROJ / "reports" / "technical_report.pdf"


def add_text_page(pdf, title: str, body_lines: list[str], subtitle: str = ""):
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    y = 0.93
    fig.text(0.08, y, title, fontsize=14, fontweight="bold", va="top", family="serif")
    y -= 0.045
    if subtitle:
        fig.text(0.08, y, subtitle, fontsize=9.5, style="italic", color="#444444", va="top", family="serif")
        y -= 0.04
    for line in body_lines:
        if line.startswith("## "):
            y -= 0.015
            fig.text(0.08, y, line[3:], fontsize=11, fontweight="bold", va="top", family="serif", color="#1a3a5c")
            y -= 0.028
        elif line == "":
            y -= 0.015
        else:
            fig.text(0.08, y, line, fontsize=9.2, va="top", family="serif", wrap=True)
            y -= 0.023 * (1 + len(line) // 98)
    pdf.savefig(fig)
    plt.close(fig)


def add_figure_page(pdf, title: str, img_name: str, caption: str):
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.94, title, fontsize=12.5, fontweight="bold", va="top", family="serif", color="#1a3a5c")
    ax = fig.add_axes([0.06, 0.25, 0.88, 0.64])
    img = mpimg.imread(FIG_DIR / img_name)
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.08, 0.21, caption, fontsize=9.2, va="top", family="serif", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    with PdfPages(PDF_PATH) as pdf:
        add_text_page(
            pdf,
            "From Language to Life: Mechanistic Interpretability of CellGemma",
            [
                "## Abstract",
                "Google DeepMind's CellGemma (google/cellgemma-e4b, Apache 2.0, SHA 6212145e0131) is the first broad-coverage autoregressive biological foundation model reported to surpass population-mean baselines across 32 perturbation settings. We perform a pre-registered, confound-controlled mechanistic audit using a single consolidated NVIDIA A100-SXM4-80GB session (24.53 min, ~$1.16 of $54 credits) and CPU statistical testing across 240 balanced healthy PBMC cells, 4,160 expressed genes under strict gene-disjoint splits, and 19 benign genetic knockdown targets.",
                "",
                "## Principal Verified Findings",
                "1. Architecture Bottlenecks: 39.3% of CellGemma's 7.73B parameters (3.035B) reside in Per-Layer Embeddings (PLEs) injected via a third residual sub-block across all 42 layers; Layers 24-41 omit k_proj/v_proj via KV sharing; interleaved space tokens halve 512-token sliding windows to ~256 genes.",
                "2. Early Gene Function vs. Late Cell Identity: On strict gene-disjoint MSigDB Hallmark probing (N=4,160 genes), static embed_tokens (AUROC 0.8159 +/- 0.0044, rank R^2=0.017) and early layers (L00: 0.8347) beat PBMC co-expression PCA (0.7039) and decay across the L23/24 KV boundary (L29: 0.6214). Conversely, metadata-free 6-class PBMC cell-type Macro F1 peaks at L29 (0.9386), with last-token decoding jumping +0.432 at L05 (first full-attention layer).",
                "3. Rank-Controlled Context & Anisotropy: Single shared genes (N=40) retain 0.679 balanced accuracy (L08 vs 0.167 chance) after regressing out rank and position, while late KV-shared layers collapse into an anisotropic cone (between-gene cos >= 0.997).",
                "4. Causal Sub-Block Dominance: Mean-ablating full-attention layers shifts gene-vocab logits 18.7x more than sliding-window layers (KL 2.0205 vs 0.1078, q=0.0008, peaking at L23) and 17.4x more than single-layer PLE ablation (1.1704 vs 0.0671, q=5.7e-12).",
                "5. Semantic STRING Conditioning Without Copying: Removing (KL 2.96, Jaccard 0.20) or swapping (decoy_kg KL 4.40, Jaccard 0.16, p=0.00013) STRING triples heavily shifts DEGs, yet literal partner copying stays at baseline (0.33%).",
                "6. Rank-Order Sensitivity: Canonical top-250 matches top-500 (0.9386 F1), whereas reversed rank (OOD) collapses to 0.085-0.192.",
                "",
                "## Key Limitations & Contribution Classification",
                "Classification: Causally supported mechanistic finding (pilot-scale causal N=12-19; single-donor PBMC 3k panel likely overlapping pretraining; WikiCrow 10% CPT confound in static embeddings; single-layer PLE ablation). Full Markdown report: reports/final_research_report.md; peer review: reports/internal_peer_review.md.",
            ],
            subtitle="Imrankhan & Qualia Autonomous Research System | December 2, 2026 | Technical Report",
        )
        add_figure_page(
            pdf,
            "Figure 1: Gene Representation Geometry (H1) & Layer-to-Layer Linear CKA",
            "fig1_gene_geometry_and_cka.png",
            "Panel A: Frequency- and rank-matched MSigDB Hallmark pair AUROC (N=2,396 expressed genes). Static embed_tokens (0.620) and L00 contextual hidden states (0.608) beat PBMC co-expression PCA-64 (0.551) and PLE (0.539). Panel B: 14x14 Linear CKA matrix highlighting the sharp representational transition at the L23/24 KV-sharing boundary.",
        )
        add_figure_page(
            pdf,
            "Figure 2: Depth Specialization — Early Gene Function vs. Late Cell Identity (H2)",
            "fig2_layer_probing_specialization.png",
            "Panel A: Gene-disjoint MSigDB Hallmark AUROC across 14 layers (N=4,160 genes, 3 seeds). Gene function peaks at L00 (0.835) and decays past L23, while late PLEs (L35=0.755) anchor gene identity. Panel B: Metadata-free 6-class PBMC cell-type Macro F1 peaks at L29 (0.939), with last-token decoding jumping +0.432 at L05 (first full-attention layer).",
        )
        add_figure_page(
            pdf,
            "Figure 3: Contextual Gene Representations & Late-Layer Anisotropy (H3)",
            "fig3_contextual_representations_anisotropy.png",
            "Panel A: Single-gene 6-class PBMC cell-type balanced accuracy across 40 shared genes (8,381 occurrences) before and after OLS residualizing out expression rank, rank^2, and token position (0.679 at L08 vs 0.167 chance). Panel B: Between-gene cosine similarity rises from 0.561 (L00) to 0.997-1.000 in late KV-shared layers.",
        )
        add_figure_page(
            pdf,
            "Figure 4: Causal Sub-Block Ablations — Full Attention vs. Sliding & PLE (H4)",
            "fig4_causal_subblock_ablations.png",
            "Panel A: In-distribution mean ablation gene-vocab KL across 9 layers x 3 residual sub-blocks (N=12 prompts, 95% bootstrap CIs), showing dominant causal spikes at full-attention layers L05, L23 (KV boundary), and L29. Panel B: Biological gene-vocab KL vs. syntax-token KL specificity across sub-blocks.",
        )
        add_figure_page(
            pdf,
            "Figure 5: Test-Time STRING KG Ablation (H5) & Rank-Order Shortcuts (H6)",
            "fig5_string_kg_and_shortcuts.png",
            "Panel A: Test-time STRING KG ablation across 19 benign K562 knockdown targets (no_kg KL=2.96, decoy_kg KL=4.40, p=0.00013 vs no_kg; literal partner copying <=0.99%). Panel B: Zero-shot PBMC cell-type probe transfer across canonical top-500, top-250 (100% preserved), shuffled OOD, and reversed-rank OOD (collapses to 0.085-0.192).",
        )
        add_figure_page(
            pdf,
            "Figure 6: Static Gene-Token Embedding Manifold (UMAP)",
            "fig6_gene_umap_embedding.png",
            "Cosine-metric UMAP of CellGemma's randomly initialized static embed_tokens across 2,396 expressed PBMC genes, highlighting coherent clustering of Interferon Gamma Response, Allograft Rejection, Oxidative Phosphorylation, and Myc Targets V1.",
        )
    print(f"Generated {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
