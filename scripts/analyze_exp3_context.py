"""Phase 8 (Exp 3): Contextual Gene Representation Analysis on CPU.

Tests H3: Do contextualized representations h_l(g, c) of the EXACT SAME gene token g
vary systematically across healthy PBMC cell types in a way that survives strict
matching/residualization on expression rank and token position (with zero metadata)?

Computes across all 14 sampled layers:
  1. Unmatched within-cell-type vs between-cell-type cosine similarity gap Delta_ctx(g, l)
  2. Strict rank-matched within-vs-between cosine similarity gap (matching pairs with |rank_i - rank_j| <= 30)
  3. Single-gene cell-type linear probe balanced accuracy BEFORE and AFTER OLS residualizing out
     [expr_rank, expr_rank^2, token_pos] per gene!
  4. Within-gene vs between-gene cosine similarity across depth (tracking contextual drift vs token identity)
  5. Paired Wilcoxon signed-rank tests + 1,000-resample gene-clustered bootstrap 95% CIs + BH-FDR.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import qualia

PROJ_ROOT = Path(__file__).resolve().parent.parent
RAW_REPR_DIR = PROJ_ROOT / "results" / "raw" / "exp02_representations"
OUT_DIR = PROJ_ROOT / "results" / "processed" / "exp03_context"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def residualize_rank_pos(X: np.ndarray, ranks: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Regress out linear + quadratic expression rank and token position from hidden vectors."""
    r_std = (ranks - ranks.mean()) / (ranks.std() + 1e-8)
    p_std = (positions - positions.mean()) / (positions.std() + 1e-8)
    Z = np.column_stack([r_std, r_std**2, p_std])
    reg = Ridge(alpha=1.0)
    reg.fit(Z, X)
    return X - reg.predict(Z)


async def main():
    occ_npz = np.load(RAW_REPR_DIR / "shared_gene_occurrences.npz", allow_pickle=True)
    with open(RAW_REPR_DIR / "shared_gene_occurrences_meta.json") as f:
        meta = json.load(f)

    sampled_layers = occ_npz["sampled_layers"].tolist()
    occ_vecs = occ_npz["occ_vecs"]  # [N_occ, 14, 2560] float16
    print(f"Loaded {len(meta)} occurrences across {len(set(m['gene'] for m in meta))} shared genes and {len(sampled_layers)} layers.")

    by_gene = defaultdict(list)
    for idx, m in enumerate(meta):
        by_gene[m["gene"]].append(idx)

    # Keep genes with >= 30 total occurrences and >= 3 distinct cell types with >= 4 cells each
    valid_genes = []
    for g, idxs in sorted(by_gene.items()):
        cts = [meta[i]["cell_type"] for i in idxs]
        ct_counts = pd.Series(cts).value_counts()
        if len(idxs) >= 30 and (ct_counts >= 4).sum() >= 3:
            valid_genes.append(g)
    print(f"Valid well-sampled shared genes for Exp 3: {len(valid_genes)}")

    layer_rows = []
    per_gene_rows = []
    rng = np.random.default_rng(SEED)

    for li, l in enumerate(sampled_layers):
        raw_gaps, matched_gaps, resid_gaps = [], [], []
        probe_raw_accs, probe_resid_accs = [], []
        within_gene_sims, between_gene_sims = [], []

        # Collect centroids for between-gene similarity
        gene_centroids = []

        for g in valid_genes:
            idxs = by_gene[g]
            Xg = occ_vecs[idxs, li, :].astype(np.float32)
            cts = np.array([meta[i]["cell_type"] for i in idxs])
            ranks = np.array([meta[i]["expr_rank"] for i in idxs], dtype=np.float32)
            positions = np.array([meta[i]["token_pos"] for i in idxs], dtype=np.float32)

            Xgn = l2_norm(Xg)
            sim = Xgn @ Xgn.T
            n = len(idxs)
            tri_i, tri_j = np.triu_indices(n, k=1)
            same_ct = cts[tri_i] == cts[tri_j]
            diff_ct = ~same_ct
            if same_ct.sum() < 5 or diff_ct.sum() < 5:
                continue

            pair_sims = sim[tri_i, tri_j]
            within_gene_sims.append(float(pair_sims.mean()))
            gene_centroids.append(Xgn.mean(axis=0))

            gap_raw = float(pair_sims[same_ct].mean() - pair_sims[diff_ct].mean())
            raw_gaps.append(gap_raw)

            # Strict rank-matched pairs: |rank_i - rank_j| <= 30
            rank_close = np.abs(ranks[tri_i] - ranks[tri_j]) <= 30.0
            same_m = same_ct & rank_close
            diff_m = diff_ct & rank_close
            if same_m.sum() >= 5 and diff_m.sum() >= 5:
                gap_matched = float(pair_sims[same_m].mean() - pair_sims[diff_m].mean())
                matched_gaps.append(gap_matched)
            else:
                gap_matched = np.nan

            # Residualized representations (regressing out rank, rank^2, token_pos)
            Xg_res = residualize_rank_pos(Xg, ranks, positions)
            Xgn_res = l2_norm(Xg_res)
            sim_res = Xgn_res @ Xgn_res.T
            pair_res = sim_res[tri_i, tri_j]
            gap_res = float(pair_res[same_ct].mean() - pair_res[diff_ct].mean())
            resid_gaps.append(gap_res)

            # Single-gene cell-type 3-fold CV linear probe (raw vs rank+pos residualized)
            # Only on classes with >= 4 cells for this gene
            ct_vc = pd.Series(cts).value_counts()
            keep_cts = set(ct_vc[ct_vc >= 4].index)
            km = np.array([c in keep_cts for c in cts])
            if km.sum() >= 18 and len(keep_cts) >= 3:
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
                y_sub = cts[km]
                # Fast closed-form linear probe (RidgeClassifier) on standardized features
                sc1 = StandardScaler()
                X1_p = sc1.fit_transform(Xg[km])
                sc2 = StandardScaler()
                X2_p = sc2.fit_transform(Xg_res[km])

                accs_r, accs_res = [], []
                for tr_i, te_i in skf.split(X1_p, y_sub):
                    clf1 = RidgeClassifier(alpha=100.0, random_state=SEED)
                    clf1.fit(X1_p[tr_i], y_sub[tr_i])
                    accs_r.append(balanced_accuracy_score(y_sub[te_i], clf1.predict(X1_p[te_i])))

                    clf2 = RidgeClassifier(alpha=100.0, random_state=SEED)
                    clf2.fit(X2_p[tr_i], y_sub[tr_i])
                    accs_res.append(balanced_accuracy_score(y_sub[te_i], clf2.predict(X2_p[te_i])))
                pa_raw, pa_res = float(np.mean(accs_r)), float(np.mean(accs_res))
                probe_raw_accs.append(pa_raw)
                probe_resid_accs.append(pa_res)
            else:
                pa_raw, pa_res = np.nan, np.nan

            per_gene_rows.append({
                "layer": l,
                "gene": g,
                "n_occ": n,
                "gap_raw": round(gap_raw, 5),
                "gap_rank_matched": round(gap_matched, 5) if not np.isnan(gap_matched) else np.nan,
                "gap_residualized": round(gap_res, 5),
                "probe_bal_acc_raw": round(pa_raw, 4) if not np.isnan(pa_raw) else np.nan,
                "probe_bal_acc_resid": round(pa_res, 4) if not np.isnan(pa_res) else np.nan,
            })

        # Between-gene centroid cosine similarity
        C_mat = l2_norm(np.stack(gene_centroids, axis=0))
        c_sim = C_mat @ C_mat.T
        ci_i, ci_j = np.triu_indices(len(gene_centroids), k=1)
        between_gene_mean = float(c_sim[ci_i, ci_j].mean())

        # Bootstrap 95% CI across genes for residualized gap
        rg_arr = np.array(resid_gaps)
        boots = np.array([rg_arr[rng.integers(0, len(rg_arr), size=len(rg_arr))].mean() for _ in range(1000)])
        _, p_res = stats.wilcoxon(rg_arr)

        mg_arr = np.array(matched_gaps)
        _, p_match = stats.wilcoxon(mg_arr) if len(mg_arr) >= 5 else (0.0, 1.0)

        layer_rows.append({
            "layer": l,
            "n_genes": len(rg_arr),
            "within_gene_cos": round(float(np.mean(within_gene_sims)), 4),
            "between_gene_cos": round(between_gene_mean, 4),
            "delta_ctx_raw": round(float(np.mean(raw_gaps)), 5),
            "delta_ctx_rank_matched": round(float(np.mean(mg_arr)), 5) if len(mg_arr) else np.nan,
            "p_rank_matched": float(p_match),
            "delta_ctx_residualized": round(float(rg_arr.mean()), 5),
            "resid_ci_low": round(float(np.percentile(boots, 2.5)), 5),
            "resid_ci_high": round(float(np.percentile(boots, 97.5)), 5),
            "p_residualized": float(p_res),
            "single_gene_ct_bal_acc_raw": round(float(np.mean(probe_raw_accs)), 4),
            "single_gene_ct_bal_acc_resid": round(float(np.mean(probe_resid_accs)), 4),
        })

    df_layer = pd.DataFrame(layer_rows)
    _, q_res, _, _ = multipletests(df_layer["p_residualized"].values, method="fdr_bh")
    df_layer["q_residualized_fdr"] = q_res
    df_layer.to_csv(OUT_DIR / "exp3_context_by_layer.csv", index=False)
    pd.DataFrame(per_gene_rows).to_csv(OUT_DIR / "exp3_context_per_gene.csv", index=False)

    print("\n--- Exp 3 Summary (Contextual Gene Representations Across Cell Types, Metadata-Free) ---")
    for _, r in df_layer.iterrows():
        print(
            f"  L{int(r['layer']):02d} | within_g={r['within_gene_cos']:.3f} vs btwn_g={r['between_gene_cos']:.3f} | "
            f"d_ctx_raw={r['delta_ctx_raw']:+.4f} | d_ctx_match={r['delta_ctx_rank_matched']:+.4f} | "
            f"d_ctx_resid={r['delta_ctx_residualized']:+.4f} [{r['resid_ci_low']:+.4f},{r['resid_ci_high']:+.4f}] | "
            f"1-gene CT balAcc: raw={r['single_gene_ct_bal_acc_raw']:.3f}, resid={r['single_gene_ct_bal_acc_resid']:.3f}"
        )

    table = qualia.table("exp3_context_sensitivity_results")
    q_recs = [
        {
            "layer": int(r["layer"]),
            "within_gene_cos": float(r["within_gene_cos"]),
            "between_gene_cos": float(r["between_gene_cos"]),
            "delta_ctx_raw": float(r["delta_ctx_raw"]),
            "delta_ctx_rank_matched": float(r["delta_ctx_rank_matched"]),
            "delta_ctx_residualized": float(r["delta_ctx_residualized"]),
            "single_gene_ct_bal_acc_raw": float(r["single_gene_ct_bal_acc_raw"]),
            "single_gene_ct_bal_acc_resid": float(r["single_gene_ct_bal_acc_resid"]),
            "q_residualized_fdr": float(r["q_residualized_fdr"]),
        }
        for _, r in df_layer.iterrows()
    ]
    receipt = await table.write(q_recs, row_ids=[f"ctx_L{int(r['layer'])}" for _, r in df_layer.iterrows()])
    print("Recorded exp3_context_sensitivity_results receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
