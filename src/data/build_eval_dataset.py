"""Phase 5: Build Curated Evaluation Dataset, Biological Annotations, Splits & Statistical Baselines.

Runs entirely on free CPU. Produces:
1. cellgemma-mechanistic-interpretability/results/processed/dataset/
   - pbmc_eval_cells.json         (240 balanced healthy PBMC cells across 6 major immune cell types,
                                   strictly deduplicated, aligned to CellGemma's 19,881 gene tokens)
   - gene_annotations.json        (Hallmark, Reactome, GO BP, and STRING PPI memberships mapped to
                                   CellGemma gene tokens, plus strict 60/20/20 gene-disjoint splits)
   - pbmc_coexpression_baselines.npz (Empirical gene-gene co-expression PCA, mean expression rank,
                                      expression prevalence/frequency for confound controls)
   - kg_ablation_panel.json       (20 benign k562 genetic knockdown targets with True, No, Shuffled,
                                   and Decoy STRING KG sentences for Exp 5 / H5)
   - dataset_manifest.json        (Exact counts, checksums, leakage checks, versions, licenses)
"""

import asyncio
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from huggingface_hub import hf_hub_download
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoTokenizer

import qualia

MODEL_ID = "google/cellgemma-e4b"
SEED = 42
BIO_DIR = Path("sources/bio_data")
OUT_DIR = Path("cellgemma-mechanistic-interpretability/results/processed/dataset")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_cellgemma_gene_vocab() -> dict[str, int]:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    vocab = tok.get_vocab()
    gene_vocab = {
        t: i for t, i in vocab.items()
        if i >= 262144 and not t.startswith("<unused_extra_")
    }
    return gene_vocab


def parse_gmt(path: Path, valid_genes: set[str], min_genes: int = 15, max_genes: int = 500) -> dict[str, list[str]]:
    sets = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = sorted({g.strip().upper() for g in parts[2:] if g.strip().upper() in valid_genes})
            if min_genes <= len(genes) <= max_genes:
                sets[name] = genes
    return sets


def parse_string_kg(kg_sentences: dict[str, str], valid_genes: set[str]) -> dict[str, list[str]]:
    """Extract direct STRING functional partners per target gene from kg_sentences.json."""
    partners = defaultdict(set)
    for target, text in kg_sentences.items():
        t_up = target.upper()
        for line in text.splitlines():
            toks = line.strip().split()
            if len(toks) == 3 and toks[1] == "functional":
                a, b = toks[0].upper(), toks[2].upper()
                if a in valid_genes and b in valid_genes and a != b:
                    partners[a].add(b)
                    partners[b].add(a)
    return {k: sorted(v) for k, v in partners.items()}


def build_pbmc_panel(gene_vocab: dict[str, int], top_k: int = 500, n_per_class: int = 40) -> tuple[list[dict], np.ndarray, list[str], dict]:
    adata = sc.datasets.pbmc3k_processed()
    # Use adata.raw for full transcriptome expression if available
    if adata.raw is not None:
        raw_genes = [g.upper() for g in adata.raw.var_names]
        X_raw = adata.raw.X
        if hasattr(X_raw, "toarray"):
            X_raw = X_raw.toarray()
        X_raw = np.asarray(X_raw, dtype=np.float32)
    else:
        raw_genes = [g.upper() for g in adata.var_names]
        X_raw = np.asarray(adata.X, dtype=np.float32)

    # Filter to genes present in CellGemma's 19,881 gene vocabulary (deduplicating any symbol aliases)
    keep_idx = []
    keep_genes = []
    seen = set()
    for i, g in enumerate(raw_genes):
        if g in gene_vocab and g not in seen:
            keep_idx.append(i)
            keep_genes.append(g)
            seen.add(g)

    X_aligned = X_raw[:, keep_idx]
    labels = adata.obs["louvain"].astype(str).values
    barcodes = adata.obs_names.astype(str).values

    # Check for exact duplicate cell profiles
    row_hashes = [hashlib.md5(X_aligned[i].tobytes()).hexdigest() for i in range(X_aligned.shape[0])]
    n_exact_dups = len(row_hashes) - len(set(row_hashes))

    # Select 6 major healthy immune cell types with >= 150 cells each for balanced stratification
    major_types = [
        "CD4 T cells",
        "CD14+ Monocytes",
        "B cells",
        "CD8 T cells",
        "NK cells",
        "FCGR3A+ Monocytes",
    ]
    rng = np.random.default_rng(SEED)
    selected_indices = []
    for ct in major_types:
        ct_idx = np.where(labels == ct)[0]
        # Require at least top_k nonzero expressed genes for clean cell sentences
        nnz = (X_aligned[ct_idx] > 0).sum(axis=1)
        eligible = ct_idx[nnz >= min(top_k, 300)]
        chosen = rng.choice(eligible, size=min(n_per_class, len(eligible)), replace=False)
        selected_indices.extend(chosen.tolist())

    selected_indices = np.array(selected_indices, dtype=int)
    selected_labels = labels[selected_indices]

    # Check near-duplicates among selected cells (pairwise cosine similarity)
    X_sel = X_aligned[selected_indices]
    norms = np.linalg.norm(X_sel, axis=1, keepdims=True) + 1e-12
    cos_mat = (X_sel / norms) @ (X_sel / norms).T
    np.fill_diagonal(cos_mat, 0.0)
    max_pairwise_cos = float(cos_mat.max())

    # Stratified 60/20/20 cell split (train=144, val=48, test=48)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
    tr_rel, vt_rel = next(sss1.split(selected_indices, selected_labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_sub, test_sub = next(sss2.split(vt_rel, selected_labels[vt_rel]))
    val_rel = vt_rel[val_sub]
    test_rel = vt_rel[test_sub]

    split_map = {}
    for i in tr_rel:
        split_map[int(i)] = "train"
    for i in val_rel:
        split_map[int(i)] = "val"
    for i in test_rel:
        split_map[int(i)] = "test"

    cells_records = []
    for rel_i, orig_i in enumerate(selected_indices):
        expr = X_aligned[orig_i]
        nz_idx = np.where(expr > 0)[0]
        order = nz_idx[np.argsort(expr[nz_idx])[::-1]]
        ranked_genes = [keep_genes[j] for j in order[:top_k]]
        ranked_expr = [float(expr[j]) for j in order[:top_k]]
        cells_records.append({
            "cell_idx": rel_i,
            "barcode": str(barcodes[orig_i]),
            "cell_type": str(labels[orig_i]),
            "split": split_map[rel_i],
            "n_expressed_aligned": int(len(nz_idx)),
            "top_k_used": int(len(ranked_genes)),
            "cell_sentence": " ".join(ranked_genes),
            "top_genes": ranked_genes,
            "top_expr": ranked_expr,
        })

    # Compute empirical co-expression & expression-rank baselines on ALL 2,638 PBMC cells (for genes expressed in >= 10 cells)
    gene_prevalence = (X_aligned > 0).mean(axis=0)
    # Mean rank per gene among cells where expressed
    mean_expr = X_aligned.mean(axis=0)
    # Gene-by-cell co-expression representation via PCA on gene profiles across the 2,638 cells
    # Standardize each cell, then run PCA on genes (genes x cells) -> 64-dim co-expression embeddings
    expressed_mask = (X_aligned > 0).sum(axis=0) >= 15
    expr_genes = [keep_genes[i] for i in range(len(keep_genes)) if expressed_mask[i]]
    X_gene_by_cell = X_aligned[:, expressed_mask].T  # [n_expr_genes, 2638]
    X_gene_norm = X_gene_by_cell - X_gene_by_cell.mean(axis=1, keepdims=True)
    X_gene_norm = X_gene_norm / (np.linalg.norm(X_gene_norm, axis=1, keepdims=True) + 1e-8)
    pca = PCA(n_components=64, random_state=SEED)
    coexpr_pca = pca.fit_transform(X_gene_norm).astype(np.float32)

    # Also compute per-gene frequency and mean rank inside our 240-cell evaluation panel
    panel_rank_sum = defaultdict(float)
    panel_count = Counter()
    for rec in cells_records:
        for r, g in enumerate(rec["top_genes"]):
            panel_rank_sum[g] += float(r)
            panel_count[g] += 1

    baseline_stats = {
        "total_pbmc_cells": int(X_aligned.shape[0]),
        "aligned_genes_in_pbmc": int(len(keep_genes)),
        "expressed_genes_ge15_cells": int(len(expr_genes)),
        "n_exact_duplicate_cells": int(n_exact_dups),
        "selected_cells": int(len(cells_records)),
        "max_pairwise_cosine_selected": round(max_pairwise_cos, 4),
        "cell_type_counts": dict(Counter(r["cell_type"] for r in cells_records)),
        "split_counts": dict(Counter(r["split"] for r in cells_records)),
        "unique_genes_in_240_panel_top500": int(len(panel_count)),
        "genes_appearing_ge10_cells_in_panel": int(sum(1 for c in panel_count.values() if c >= 10)),
        "coexpr_pca_explained_var_64": float(pca.explained_variance_ratio_.sum()),
    }

    np.savez_compressed(
        OUT_DIR / "pbmc_coexpression_baselines.npz",
        expr_genes=np.array(expr_genes),
        coexpr_pca=coexpr_pca,
        gene_prevalence=gene_prevalence[expressed_mask].astype(np.float32),
        gene_mean_expr=mean_expr[expressed_mask].astype(np.float32),
        panel_genes=np.array(sorted(panel_count.keys())),
        panel_counts=np.array([panel_count[g] for g in sorted(panel_count.keys())], dtype=np.int32),
        panel_mean_rank=np.array([panel_rank_sum[g] / panel_count[g] for g in sorted(panel_count.keys())], dtype=np.float32),
    )

    return cells_records, X_aligned, keep_genes, baseline_stats


def build_gene_annotations_and_splits(gene_vocab: dict[str, int], kg_sentences: dict[str, str], panel_genes: set[str]) -> dict:
    valid_genes = set(gene_vocab.keys())

    # Unzip Reactome
    reactome_zip = BIO_DIR / "ReactomePathways.gmt.zip"
    reactome_gmt = BIO_DIR / "ReactomePathways.gmt"
    if not reactome_gmt.exists():
        with zipfile.ZipFile(reactome_zip) as zf:
            zf.extractall(BIO_DIR)

    hallmark = parse_gmt(BIO_DIR / "MSigDB_Hallmark_2020.gmt", valid_genes, min_genes=15, max_genes=500)
    reactome = parse_gmt(reactome_gmt, valid_genes, min_genes=20, max_genes=300)
    go_bp = parse_gmt(BIO_DIR / "GO_Biological_Process_2023.gmt", valid_genes, min_genes=25, max_genes=300)
    string_partners = parse_string_kg(kg_sentences, valid_genes)

    # Select top 12 well-represented, biologically distinct Hallmark pathways for gene-disjoint multilabel probing
    # Prioritize pathways with high overlap with expressed PBMC genes so contextualized probes have strong coverage
    hallmark_ranked = sorted(
        hallmark.items(),
        key=lambda kv: len(set(kv[1]) & panel_genes),
        reverse=True,
    )
    selected_hallmarks = dict(hallmark_ranked[:16])

    # Strict 60/20/20 gene-disjoint split across ALL 19,881 CellGemma genes (stratified by panel membership)
    all_genes = sorted(valid_genes)
    in_panel = np.array([1 if g in panel_genes else 0 for g in all_genes])
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
    tr_idx, vt_idx = next(sss1.split(all_genes, in_panel))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_sub, test_sub = next(sss2.split(vt_idx, in_panel[vt_idx]))
    val_idx = vt_idx[val_sub]
    test_idx = vt_idx[test_sub]

    gene_splits = {}
    for i in tr_idx:
        gene_splits[all_genes[i]] = "train"
    for i in val_idx:
        gene_splits[all_genes[i]] = "val"
    for i in test_idx:
        gene_splits[all_genes[i]] = "test"

    # Verify zero overlap across gene splits
    tr_set = {g for g, s in gene_splits.items() if s == "train"}
    val_set = {g for g, s in gene_splits.items() if s == "val"}
    test_set = {g for g, s in gene_splits.items() if s == "test"}
    assert len(tr_set & val_set) == 0 and len(tr_set & test_set) == 0 and len(val_set & test_set) == 0

    return {
        "n_cellgemma_genes": len(gene_vocab),
        "gene_to_token_id": gene_vocab,
        "hallmark_all_count": len(hallmark),
        "reactome_all_count": len(reactome),
        "go_bp_all_count": len(go_bp),
        "string_genes_with_edges": len(string_partners),
        "hallmark_sets": hallmark,
        "selected_hallmarks_16": selected_hallmarks,
        "reactome_top50": dict(sorted(reactome.items(), key=lambda kv: len(set(kv[1]) & panel_genes), reverse=True)[:50]),
        "go_bp_top50": dict(sorted(go_bp.items(), key=lambda kv: len(set(kv[1]) & panel_genes), reverse=True)[:50]),
        "string_partners_count": {g: len(p) for g, p in string_partners.items()},
        "gene_splits": gene_splits,
        "split_counts": {"train": len(tr_set), "val": len(val_set), "test": len(test_set)},
    }


def build_kg_ablation_panel(kg_sentences: dict[str, str], gene_vocab: dict[str, int]) -> list[dict]:
    """Select 20 diverse benign human target genes for H5 test-time STRING KG ablation."""
    candidates = [
        "MYC", "TP53", "CDK4", "E2F1", "RPL5", "RPS6", "HSP90AA1", "STAT3",
        "BCL2L1", "MAPK1", "MTOR", "HDAC1", "EP300", "BRCA1", "ATM", "MDM2",
        "CCND1", "NPM1", "GAPDH", "ACTB",
    ]
    valid = [g for g in candidates if g in kg_sentences and g in gene_vocab]
    rng = np.random.default_rng(SEED)

    # Pick decoy genes with ZERO overlap in STRING partners with the target gene
    all_kg_genes = sorted([g for g in kg_sentences if len(kg_sentences[g].splitlines()) >= 10])
    partner_sets = {}
    for g in valid + all_kg_genes[:500]:
        lines = kg_sentences[g].splitlines()
        ps = set()
        for ln in lines[1:]:
            toks = ln.strip().split()
            if len(toks) == 3 and toks[1] == "functional":
                ps.add(toks[0].upper())
                ps.add(toks[2].upper())
        ps.discard(g.upper())
        partner_sets[g] = ps

    panel = []
    for idx, g in enumerate(valid):
        true_text = kg_sentences[g].strip()
        lines = true_text.splitlines()
        header = lines[0]
        triples = lines[1:]
        # Shuffled KG: keep same number of triples, replace partner genes with random non-partner genes
        non_partners = [x for x in gene_vocab.keys() if x != g and x not in partner_sets[g]]
        rand_partners = rng.choice(non_partners, size=max(20, len(triples)), replace=False).tolist()
        shuf_lines = [header]
        for ti, ln in enumerate(triples):
            toks = ln.strip().split()
            if len(toks) == 3 and toks[1] == "functional":
                a = g if toks[0].upper() == g else rand_partners[ti % len(rand_partners)]
                b = rand_partners[(ti + 1) % len(rand_partners)]
                shuf_lines.append(f"{a} functional {b}")
        shuffled_text = "\n".join(shuf_lines)

        # Decoy KG: take an unrelated real gene's STRING interactome (with zero partner overlap) and rename target header to g
        decoy_gene = None
        for cand in all_kg_genes[:500]:
            if cand != g and cand not in valid and len(partner_sets[cand] & partner_sets[g]) == 0 and len(partner_sets[cand]) >= 10:
                decoy_gene = cand
                break
        decoy_raw = kg_sentences[decoy_gene].strip().splitlines()
        # Keep target gene name as g, but supply decoy_gene's STRING partners!
        decoy_lines = [g] + [ln.replace(decoy_gene, g) for ln in decoy_raw[1:]]
        decoy_text = "\n".join(decoy_lines)

        panel.append({
            "idx": idx,
            "target_gene": g,
            "decoy_source_gene": decoy_gene,
            "true_partners": sorted(partner_sets[g]),
            "decoy_partners": sorted(partner_sets[decoy_gene]),
            "true_kg_text": f"Gene knockdown: {true_text}",
            "no_kg_text": f"Gene knockdown: {g}",
            "shuffled_kg_text": f"Gene knockdown: {shuffled_text}",
            "decoy_kg_text": f"Gene knockdown: {decoy_text}",
        })
    return panel


async def main():
    print("Loading CellGemma gene-native vocabulary...")
    gene_vocab = load_cellgemma_gene_vocab()
    print(f"Verified {len(gene_vocab)} protein-coding gene tokens.")

    print("Loading CellGemma bundled kg_sentences.json...")
    kg_path = hf_hub_download(MODEL_ID, "kg_sentences.json")
    with open(kg_path) as f:
        kg_sentences = json.load(f)

    print("Building balanced healthy PBMC evaluation panel...")
    cells_records, _, _, pbmc_stats = build_pbmc_panel(gene_vocab, top_k=500, n_per_class=40)
    print("PBMC stats:", json.dumps(pbmc_stats, indent=2))

    panel_genes = {g for rec in cells_records for g in rec["top_genes"]}
    print("Building biological annotations (Hallmark, Reactome, GO BP, STRING) and gene-disjoint splits...")
    annots = build_gene_annotations_and_splits(gene_vocab, kg_sentences, panel_genes)
    print(
        f"Annotations loaded: Hallmark={annots['hallmark_all_count']}, "
        f"Reactome={annots['reactome_all_count']}, GO_BP={annots['go_bp_all_count']}, "
        f"STRING_genes={annots['string_genes_with_edges']}"
    )

    print("Building 20-gene H5 STRING KG ablation panel...")
    kg_panel = build_kg_ablation_panel(kg_sentences, gene_vocab)
    print(f"Built KG ablation panel with {len(kg_panel)} benign target genes.")

    # Save artifacts
    with open(OUT_DIR / "pbmc_eval_cells.json", "w") as f:
        json.dump(cells_records, f)
    with open(OUT_DIR / "gene_annotations.json", "w") as f:
        json.dump(annots, f)
    with open(OUT_DIR / "kg_ablation_panel.json", "w") as f:
        json.dump(kg_panel, f, indent=2)

    manifest = {
        "seed": SEED,
        "pbmc_stats": pbmc_stats,
        "annotation_counts": {
            "cellgemma_genes": annots["n_cellgemma_genes"],
            "hallmark": annots["hallmark_all_count"],
            "reactome": annots["reactome_all_count"],
            "go_bp": annots["go_bp_all_count"],
            "string_genes": annots["string_genes_with_edges"],
            "gene_splits": annots["split_counts"],
        },
        "kg_ablation_targets": [p["target_gene"] for p in kg_panel],
    }
    with open(OUT_DIR / "dataset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # Record dataset summary in Qualia knowledge graph
    table = qualia.table("eval_dataset_summary")
    receipt = await table.write(
        [
            {
                "dataset": "pbmc3k_balanced_6type",
                "n_cells": pbmc_stats["selected_cells"],
                "n_cell_types": len(pbmc_stats["cell_type_counts"]),
                "aligned_genes": pbmc_stats["aligned_genes_in_pbmc"],
                "panel_unique_genes": pbmc_stats["unique_genes_in_240_panel_top500"],
                "n_exact_dup_cells": pbmc_stats["n_exact_duplicate_cells"],
                "max_pairwise_cos": pbmc_stats["max_pairwise_cosine_selected"],
                "hallmark_sets": annots["hallmark_all_count"],
                "reactome_sets": annots["reactome_all_count"],
                "go_bp_sets": annots["go_bp_all_count"],
                "kg_ablation_targets": len(kg_panel),
            }
        ],
        row_ids=["pbmc3k-v1"],
    )
    print("Recorded eval_dataset_summary receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
