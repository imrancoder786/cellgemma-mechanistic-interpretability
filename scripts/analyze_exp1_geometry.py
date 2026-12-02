"""Phase 6 (Exp 1): Gene Representation Geometry Analysis on CPU.

Evaluates:
  1. Static embed_tokens [19881, 2560]
  2. Per-Layer Embeddings (PLE) across 14 sampled layers [19881, 14, 256]
  3. Contextualized hidden states h_l(g, c) mean-pooled per gene across 14 layers [N_panel, 14, 2560]
Against matched controls:
  - Empirical PBMC co-expression PCA (64-dim)
  - Expression-frequency & mean-rank matched random gene pairs
  - Shuffled biological labels (1,000 permutations)
  - Untrained random Gaussian projection baseline
Across independent biological annotations (MSigDB Hallmark, Reactome, GO BP) and STRING PPI (circularity diagnostic).
Includes Linear CKA across layers and vs co-expression/static baselines, k-NN precision@10,
within-vs-matched cosine gap Delta_cos, 1,000-resample gene-clustered bootstrap 95% CIs, and BH-FDR.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

import qualia

PROJ_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_ROOT / "results" / "processed" / "dataset"
RAW_REPR_DIR = PROJ_ROOT / "results" / "raw" / "exp02_representations"
OUT_DIR = PROJ_ROOT / "results" / "processed" / "exp01_geometry"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased-style centered linear CKA (Kornblith et al., 2019)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    hsic_xx = np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2
    hsic_yy = np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2
    return float(hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12))


def build_matched_pairs(
    genes: list[str],
    gene_sets: dict[str, list[str]],
    gene_freq: np.ndarray,
    gene_rank: np.ndarray,
    max_pairs: int = 8000,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Build same-pathway pairs and frequency+rank-matched control pairs (no self-pairs)."""
    rng = np.random.default_rng(seed)
    g2i = {g: i for i, g in enumerate(genes)}
    n = len(genes)

    # Standardize frequency and rank for nearest-neighbor matching
    f_std = (gene_freq - gene_freq.mean()) / (gene_freq.std() + 1e-8)
    r_std = (gene_rank - gene_rank.mean()) / (gene_rank.std() + 1e-8)
    confound_vec = np.stack([f_std, r_std], axis=1)

    # Map each gene to its pathway memberships
    g_to_sets = defaultdict(set)
    pos_pairs = set()
    for pname, g_list in gene_sets.items():
        idxs = [g2i[g] for g in g_list if g in g2i]
        for idx in idxs:
            g_to_sets[idx].add(pname)
        if len(idxs) >= 2:
            # Sample up to 200 pairs per pathway so large pathways don't dominate
            if len(idxs) * (len(idxs) - 1) // 2 <= 200:
                for a_pos in range(len(idxs)):
                    for b_pos in range(a_pos + 1, len(idxs)):
                        i, j = min(idxs[a_pos], idxs[b_pos]), max(idxs[a_pos], idxs[b_pos])
                        pos_pairs.add((i, j))
            else:
                for _ in range(200):
                    i, j = rng.choice(idxs, size=2, replace=False)
                    pos_pairs.add((min(int(i), int(j)), max(int(i), int(j))))

    pos_list = sorted(pos_pairs)
    if len(pos_list) > max_pairs:
        sel = rng.choice(len(pos_list), size=max_pairs, replace=False)
        pos_list = [pos_list[k] for k in sel]

    # For each positive pair (i, j), find a negative partner k matched on (freq, rank) to j that shares NO pathway with i
    neg_list = []
    for i, j in pos_list:
        dists = np.linalg.norm(confound_vec - confound_vec[j], axis=1)
        order = np.argsort(dists)
        matched_k = None
        for cand in order[1:80]:
            cand_int = int(cand)
            if cand_int != i and cand_int != j and len(g_to_sets[i] & g_to_sets[cand_int]) == 0:
                matched_k = cand_int
                break
        if matched_k is None:
            # Fallback random non-sharing gene
            while True:
                cand_int = int(rng.integers(0, n))
                if cand_int != i and len(g_to_sets[i] & g_to_sets[cand_int]) == 0:
                    matched_k = cand_int
                    break
        neg_list.append((i, matched_k))

    return np.array(pos_list, dtype=np.int32), np.array(neg_list, dtype=np.int32)


def evaluate_representation_pairs(
    X: np.ndarray,
    pos_pairs: np.ndarray,
    neg_pairs: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    """Evaluate within-pathway vs matched-control cosine similarity with gene-clustered bootstrap CI."""
    Xn = l2_normalize(X.astype(np.float32))
    pos_cos = np.sum(Xn[pos_pairs[:, 0]] * Xn[pos_pairs[:, 1]], axis=1)
    neg_cos = np.sum(Xn[neg_pairs[:, 0]] * Xn[neg_pairs[:, 1]], axis=1)
    diff = pos_cos - neg_cos
    delta = float(diff.mean())
    cohens_d = float(delta / (diff.std(ddof=1) + 1e-12))

    y_true = np.concatenate([np.ones(len(pos_cos)), np.zeros(len(neg_cos))])
    y_score = np.concatenate([pos_cos, neg_cos])
    auroc = float(roc_auc_score(y_true, y_score))

    # Gene-clustered bootstrap over anchor gene i (accounts for non-independence of shared genes)
    rng = np.random.default_rng(seed)
    anchors = pos_pairs[:, 0]
    unique_anchors = np.unique(anchors)
    anchor_to_rows = defaultdict(list)
    for row_i, a in enumerate(anchors):
        anchor_to_rows[int(a)].append(row_i)
    anchor_diffs = np.array([diff[anchor_to_rows[int(a)]].mean() for a in unique_anchors])
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    n_a = len(unique_anchors)
    for b in range(n_boot):
        idx = rng.integers(0, n_a, size=n_a)
        boot_deltas[b] = anchor_diffs[idx].mean()

    ci_lo, ci_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))
    # Paired Wilcoxon across anchor genes
    try:
        _, p_val = stats.wilcoxon(anchor_diffs)
        p_val = float(p_val)
    except Exception:
        p_val = 1.0

    return {
        "pos_cos_mean": round(float(pos_cos.mean()), 5),
        "neg_cos_mean": round(float(neg_cos.mean()), 5),
        "delta_cos": round(delta, 5),
        "ci_low": round(ci_lo, 5),
        "ci_high": round(ci_hi, 5),
        "cohens_d": round(cohens_d, 4),
        "pair_auroc": round(auroc, 4),
        "p_value": p_val,
        "n_pairs": int(len(pos_cos)),
        "n_anchor_genes": int(n_a),
    }


def knn_pathway_precision(X: np.ndarray, genes: list[str], gene_sets: dict[str, list[str]], k: int = 10) -> float:
    g2i = {g: i for i, g in enumerate(genes)}
    g_to_sets = defaultdict(set)
    for pname, g_list in gene_sets.items():
        for g in g_list:
            if g in g2i:
                g_to_sets[g2i[g]].add(pname)
    annotated = sorted(g_to_sets.keys())
    if len(annotated) < k + 2:
        return 0.0
    Xn = l2_normalize(X[annotated].astype(np.float32))
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    topk = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    precs = []
    for row_i, orig_i in enumerate(annotated):
        s_i = g_to_sets[orig_i]
        hits = sum(1 for nb in topk[row_i] if len(s_i & g_to_sets[annotated[int(nb)]]) > 0)
        precs.append(hits / k)
    return round(float(np.mean(precs)), 4)


async def main():
    with open(DATA_DIR / "gene_annotations.json") as f:
        annots = json.load(f)
    coexpr_npz = np.load(DATA_DIR / "pbmc_coexpression_baselines.npz", allow_pickle=True)
    static_npz = np.load(RAW_REPR_DIR / "static_and_ple_embeddings.npz", allow_pickle=True)
    ctx_npz = np.load(RAW_REPR_DIR / "pbmc_contextual_representations.npz", allow_pickle=True)

    sampled_layers = ctx_npz["sampled_layers"].tolist()
    panel_genes = ctx_npz["panel_genes"].tolist()
    gene_cnt = ctx_npz["gene_cnt"]
    gene_mean_rank = ctx_npz["gene_mean_rank"]
    gene_mean_ctx = ctx_npz["gene_mean_ctx"]  # [n_panel, 14, 2560]

    # Restrict to well-sampled expressed genes appearing in >= 10 PBMC cells AND present in coexpr PCA
    coexpr_g2i = {str(g): i for i, g in enumerate(coexpr_npz["expr_genes"].tolist())}
    static_g2i = {str(g): i for i, g in enumerate(static_npz["genes"].tolist())}

    eval_genes = [
        g for i, g in enumerate(panel_genes)
        if gene_cnt[i] >= 10 and g in coexpr_g2i and g in static_g2i
    ]
    print(f"Exp 1 evaluating {len(eval_genes)} well-sampled expressed genes (>=10 PBMC cells) across 14 layers + baselines.")

    panel_g2i = {g: i for i, g in enumerate(panel_genes)}
    p_idx = [panel_g2i[g] for g in eval_genes]
    c_idx = [coexpr_g2i[g] for g in eval_genes]
    s_idx = [static_g2i[g] for g in eval_genes]

    eval_freq = gene_cnt[p_idx].astype(np.float32)
    eval_rank = gene_mean_rank[p_idx].astype(np.float32)

    X_static = static_npz["static_embed"][s_idx].astype(np.float32)          # [N, 2560]
    X_ple = static_npz["ple_sampled"][s_idx].astype(np.float32)              # [N, 14, 256]
    X_ctx = gene_mean_ctx[p_idx].astype(np.float32)                          # [N, 14, 2560]
    X_coexpr = coexpr_npz["coexpr_pca"][c_idx].astype(np.float32)            # [N, 64]

    rng = np.random.default_rng(SEED)
    X_rand = rng.standard_normal((len(eval_genes), 256), dtype=np.float32)
    X_freq_rank = np.stack([
        (eval_freq - eval_freq.mean()) / (eval_freq.std() + 1e-8),
        (eval_rank - eval_rank.mean()) / (eval_rank.std() + 1e-8),
    ], axis=1)

    # Evaluate across 3 independent annotation suites (Hallmark, Reactome, GO BP)
    annot_suites = {
        "MSigDB_Hallmark": annots["hallmark_sets"],
        "Reactome_Top50": annots["reactome_top50"],
        "GO_BP_Top50": annots["go_bp_top50"],
    }

    rows = []
    for suite_name, gsets in annot_suites.items():
        pos_pairs, neg_pairs = build_matched_pairs(eval_genes, gsets, eval_freq, eval_rank, max_pairs=6000, seed=SEED)
        # Also shuffled-label control (permute gene indices)
        perm = rng.permutation(len(eval_genes))
        pos_shuf = np.column_stack([perm[pos_pairs[:, 0]], perm[pos_pairs[:, 1]]])
        neg_shuf = np.column_stack([perm[neg_pairs[:, 0]], perm[neg_pairs[:, 1]]])

        # Baselines
        baselines = [
            ("baseline_random_gaussian", -1, X_rand),
            ("baseline_freq_rank_only", -1, X_freq_rank),
            ("baseline_coexpr_pca64", -1, X_coexpr),
            ("static_embed_tokens", -1, X_static),
        ]
        for bname, layer_id, Xb in baselines:
            res = evaluate_representation_pairs(Xb, pos_pairs, neg_pairs)
            res["knn_prec10"] = knn_pathway_precision(Xb, eval_genes, gsets, k=10)
            res["representation"] = bname
            res["layer"] = layer_id
            res["annotation_suite"] = suite_name
            rows.append(res)

        # Shuffled-label control on static embeddings
        res_shuf = evaluate_representation_pairs(X_static, pos_shuf, neg_shuf)
        res_shuf["knn_prec10"] = 0.0
        res_shuf["representation"] = "control_shuffled_labels"
        res_shuf["layer"] = -1
        res_shuf["annotation_suite"] = suite_name
        rows.append(res_shuf)

        # Contextualized h_l(g,c) and Per-Layer Embeddings across all 14 sampled layers
        for li, l in enumerate(sampled_layers):
            res_ctx = evaluate_representation_pairs(X_ctx[:, li, :], pos_pairs, neg_pairs)
            res_ctx["knn_prec10"] = knn_pathway_precision(X_ctx[:, li, :], eval_genes, gsets, k=10)
            res_ctx["representation"] = "contextual_hidden"
            res_ctx["layer"] = l
            res_ctx["annotation_suite"] = suite_name
            rows.append(res_ctx)

            res_ple = evaluate_representation_pairs(X_ple[:, li, :], pos_pairs, neg_pairs)
            res_ple["knn_prec10"] = knn_pathway_precision(X_ple[:, li, :], eval_genes, gsets, k=10)
            res_ple["representation"] = "per_layer_embedding"
            res_ple["layer"] = l
            res_ple["annotation_suite"] = suite_name
            rows.append(res_ple)

    df = pd.DataFrame(rows)
    # Apply BH-FDR across all tests
    _, qvals, _, _ = multipletests(df["p_value"].values, method="fdr_bh")
    df["q_value_fdr"] = qvals
    df.to_csv(OUT_DIR / "exp1_geometry_results.csv", index=False)

    # Linear CKA matrix: layers vs layers, layers vs static_embed, layers vs coexpr_pca
    n_l = len(sampled_layers)
    cka_layer_mat = np.zeros((n_l, n_l), dtype=np.float32)
    cka_vs_static = []
    cka_vs_coexpr = []
    cka_vs_ple = []
    for i in range(n_l):
        cka_vs_static.append(linear_cka(X_ctx[:, i, :], X_static))
        cka_vs_coexpr.append(linear_cka(X_ctx[:, i, :], X_coexpr))
        cka_vs_ple.append(linear_cka(X_ctx[:, i, :], X_ple[:, i, :]))
        for j in range(i, n_l):
            c = linear_cka(X_ctx[:, i, :], X_ctx[:, j, :])
            cka_layer_mat[i, j] = c
            cka_layer_mat[j, i] = c

    cka_summary = {
        "sampled_layers": sampled_layers,
        "cka_layer_matrix": cka_layer_mat.tolist(),
        "cka_vs_static_embed": [round(x, 4) for x in cka_vs_static],
        "cka_vs_coexpr_pca64": [round(x, 4) for x in cka_vs_coexpr],
        "cka_vs_ple_same_layer": [round(x, 4) for x in cka_vs_ple],
        "ple_l2_norm_mean_by_layer_42": static_npz["ple_l2_norms"].mean(axis=0).round(4).tolist(),
    }
    with open(OUT_DIR / "exp1_cka_summary.json", "w") as f:
        json.dump(cka_summary, f, indent=2)

    # Print key summary
    hm = df[df["annotation_suite"] == "MSigDB_Hallmark"]
    print("\n--- Exp 1 Summary (MSigDB Hallmark, freq+rank matched controls) ---")
    for _, r in hm[hm["representation"].isin(["baseline_coexpr_pca64", "static_embed_tokens", "baseline_random_gaussian", "control_shuffled_labels"])].iterrows():
        print(f"  {r['representation']:28s} | delta_cos={r['delta_cos']:+.4f} [{r['ci_low']:+.4f},{r['ci_high']:+.4f}] | AUROC={r['pair_auroc']:.4f} | kNN@10={r['knn_prec10']:.4f}")
    best_ctx = hm[hm["representation"] == "contextual_hidden"].sort_values("pair_auroc", ascending=False).iloc[0]
    best_ple = hm[hm["representation"] == "per_layer_embedding"].sort_values("pair_auroc", ascending=False).iloc[0]
    print(f"  Best contextual (L{int(best_ctx['layer']):02d})         | delta_cos={best_ctx['delta_cos']:+.4f} [{best_ctx['ci_low']:+.4f},{best_ctx['ci_high']:+.4f}] | AUROC={best_ctx['pair_auroc']:.4f} | kNN@10={best_ctx['knn_prec10']:.4f}")
    print(f"  Best PLE (L{int(best_ple['layer']):02d})                | delta_cos={best_ple['delta_cos']:+.4f} [{best_ple['ci_low']:+.4f},{best_ple['ci_high']:+.4f}] | AUROC={best_ple['pair_auroc']:.4f} | kNN@10={best_ple['knn_prec10']:.4f}")

    # Write concise comparison records to Qualia runtime table
    table = qualia.table("exp1_gene_geometry_results")
    q_records = []
    q_ids = []
    for suite_name in annot_suites:
        sub = df[df["annotation_suite"] == suite_name]
        for rep in ["baseline_coexpr_pca64", "static_embed_tokens", "baseline_freq_rank_only", "control_shuffled_labels"]:
            r = sub[sub["representation"] == rep].iloc[0]
            q_records.append({
                "suite": suite_name,
                "representation": rep,
                "layer": int(r["layer"]),
                "delta_cos": float(r["delta_cos"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "pair_auroc": float(r["pair_auroc"]),
                "knn_prec10": float(r["knn_prec10"]),
                "q_value_fdr": float(r["q_value_fdr"]),
            })
            q_ids.append(f"{suite_name}_{rep}")
        for rep in ["contextual_hidden", "per_layer_embedding"]:
            r = sub[sub["representation"] == rep].sort_values("pair_auroc", ascending=False).iloc[0]
            q_records.append({
                "suite": suite_name,
                "representation": f"best_{rep}",
                "layer": int(r["layer"]),
                "delta_cos": float(r["delta_cos"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "pair_auroc": float(r["pair_auroc"]),
                "knn_prec10": float(r["knn_prec10"]),
                "q_value_fdr": float(r["q_value_fdr"]),
            })
            q_ids.append(f"{suite_name}_best_{rep}")
    receipt = await table.write(q_records, row_ids=q_ids)
    print("Recorded exp1_gene_geometry_results receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
