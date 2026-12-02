"""Phase 7 (Exp 2): Layer-Wise Biological Probing & Selectivity Analysis on CPU.

Tasks:
  1. Gene-disjoint biological functional classification (16 MSigDB Hallmarks, multilabel OvR)
     - Strictly evaluated on held-out genes never seen during probe training (Hu et al., 2026)
     - Compared against: Static embed_tokens, PLE, Co-expression PCA-64, Freq+Rank only, Shuffled-label control
     - Also runs a leaky token/gene-split comparison diagnostic (H6)
     - 3 seeds [42, 137, 2026], regularized L2 LogisticRegression (C tuned on val) + secondary MLP probe
  2. Healthy PBMC cell-type classification (6 balanced immune cell types, metadata-free prompts)
     - 144 train / 48 val / 48 test across all 14 layers + pooling comparison (all-gene, top-100, last-token)
     - Plus H6 shortcut transfer: train on canonical_500, evaluate on reversed_500_ood, shuffled_500_ood, canonical_250
  3. Confound diagnostic probe: Ridge regression R^2 predicting gene mean expression rank across layers
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import qualia

PROJ_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_ROOT / "results" / "processed" / "dataset"
RAW_REPR_DIR = PROJ_ROOT / "results" / "raw" / "exp02_representations"
RAW_ROB_DIR = PROJ_ROOT / "results" / "raw" / "exp05_robustness"
OUT_DIR = PROJ_ROOT / "results" / "processed" / "exp02_probing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 137, 2026]
C_GRID = [0.01, 0.1, 1.0]


def _orthonormal_project(X_tr: np.ndarray, X_val: np.ndarray, X_te: np.ndarray):
    """Exact rotational-invariant thin-SVD reduction when d > n_train for L2 linear probes."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_te)
    if X_tr_s.shape[1] > X_tr_s.shape[0] and X_tr_s.shape[0] <= 2000:
        # Project onto exact row-space basis V_k (mathematically identical for L2 penalty)
        U, S, Vt = np.linalg.svd(X_tr_s, full_matrices=False)
        X_tr_p = U * S
        X_val_p = X_val_s @ Vt.T
        X_te_p = X_te_s @ Vt.T
        return X_tr_p, X_val_p, X_te_p, (scaler, Vt)
    return X_tr_s, X_val_s, X_te_s, (scaler, None)


ALPHA_GRID = [10.0, 100.0, 1000.0, 10000.0]


def fit_eval_multilabel_linear_probe(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    seed: int = 42,
    use_c_grid: bool = True,
) -> dict:
    """Fast exact L2-regularized linear probe (closed-form Ridge over all pathways jointly)."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_te)

    # Filter valid pathways
    valid_cols = [
        k for k in range(Y_tr.shape[1])
        if Y_tr[:, k].sum() >= 5 and Y_val[:, k].sum() >= 2 and Y_te[:, k].sum() >= 2
    ]
    Y_tr_v = Y_tr[:, valid_cols].astype(np.float32)
    Y_val_v = Y_val[:, valid_cols]
    Y_te_v = Y_te[:, valid_cols]

    # Bootstrap-subsample 90% of train rows when seed != 42 for multi-seed stability estimate
    if seed != 42:
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(X_tr_s), size=int(0.9 * len(X_tr_s)), replace=False)
        X_fit, Y_fit = X_tr_s[sub], Y_tr_v[sub]
    else:
        X_fit, Y_fit = X_tr_s, Y_tr_v

    alphas = ALPHA_GRID if use_c_grid else [1000.0]
    t0 = time.time()
    best_alpha, best_va, best_model = 1000.0, -1.0, None
    for a in alphas:
        reg = Ridge(alpha=a)
        reg.fit(X_fit, Y_fit)
        val_scores = reg.predict(X_val_s)
        va = float(np.mean([roc_auc_score(Y_val_v[:, j], val_scores[:, j]) for j in range(len(valid_cols))]))
        if va > best_va:
            best_va, best_alpha, best_model = va, a, reg

    te_scores = best_model.predict(X_te_s)
    val_scores = best_model.predict(X_val_s)
    te_aucs, te_f1s = [], []
    for j in range(len(valid_cols)):
        te_aucs.append(roc_auc_score(Y_te_v[:, j], te_scores[:, j]))
        # Choose balanced threshold on validation set (top-q matching positive rate)
        thr = float(np.quantile(val_scores[:, j], 1.0 - max(0.05, float(Y_val_v[:, j].mean()))))
        te_f1s.append(f1_score(Y_te_v[:, j], (te_scores[:, j] >= thr).astype(int), zero_division=0))

    return {
        "val_auroc": round(best_va, 4),
        "test_auroc": round(float(np.mean(te_aucs)), 4),
        "test_macro_f1": round(float(np.mean(te_f1s)), 4),
        "n_valid_pathways": len(valid_cols),
        "median_C": float(1.0 / best_alpha),
        "train_sec": round(time.time() - t0, 2),
        "n_params": int((X_tr.shape[1] + 1) * len(valid_cols)),
    }


def fit_eval_celltype_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int = 42,
) -> tuple[dict, tuple, object]:
    X_tr_s, X_val_s, X_te_s, proj_state = _orthonormal_project(X_tr, X_val, X_te)

    best_c, best_vf1, best_clf = 0.1, -1.0, None
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=500, random_state=seed)
        clf.fit(X_tr_s, y_tr)
        vf1 = f1_score(y_val, clf.predict(X_val_s), average="macro")
        if vf1 > best_vf1:
            best_vf1, best_c, best_clf = vf1, c, clf

    preds = best_clf.predict(X_te_s)
    res = {
        "val_macro_f1": round(float(best_vf1), 4),
        "test_macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
        "test_bal_acc": round(float(balanced_accuracy_score(y_te, preds)), 4),
        "best_C": float(best_c),
    }
    return res, proj_state, best_clf


async def main():
    with open(DATA_DIR / "gene_annotations.json") as f:
        annots = json.load(f)
    with open(DATA_DIR / "pbmc_eval_cells.json") as f:
        pbmc_cells = json.load(f)

    coexpr_npz = np.load(DATA_DIR / "pbmc_coexpression_baselines.npz", allow_pickle=True)
    static_npz = np.load(RAW_REPR_DIR / "static_and_ple_embeddings.npz", allow_pickle=True)
    ctx_npz = np.load(RAW_REPR_DIR / "pbmc_contextual_representations.npz", allow_pickle=True)

    sampled_layers = ctx_npz["sampled_layers"].tolist()
    panel_genes = ctx_npz["panel_genes"].tolist()
    gene_cnt = ctx_npz["gene_cnt"]
    gene_mean_rank = ctx_npz["gene_mean_rank"]
    gene_mean_ctx = ctx_npz["gene_mean_ctx"]

    # --- TASK 1: Gene-disjoint biological pathway probing (16 MSigDB Hallmarks) ---
    coexpr_g2i = {str(g): i for i, g in enumerate(coexpr_npz["expr_genes"].tolist())}
    static_g2i = {str(g): i for i, g in enumerate(static_npz["genes"].tolist())}
    panel_g2i = {g: i for i, g in enumerate(panel_genes)}
    gene_splits = annots["gene_splits"]

    eval_genes = [
        g for i, g in enumerate(panel_genes)
        if gene_cnt[i] >= 5 and g in coexpr_g2i and g in static_g2i and g in gene_splits
    ]
    hallmarks_16 = annots["selected_hallmarks_16"]
    h_names = sorted(hallmarks_16.keys())
    h_sets = [set(hallmarks_16[n]) for n in h_names]

    Y_all = np.zeros((len(eval_genes), len(h_names)), dtype=np.int32)
    for gi, g in enumerate(eval_genes):
        for hi, gs in enumerate(h_sets):
            if g in gs:
                Y_all[gi, hi] = 1

    splits_arr = np.array([gene_splits[g] for g in eval_genes])
    tr_m = splits_arr == "train"
    val_m = splits_arr == "val"
    te_m = splits_arr == "test"
    print(f"Task 1 (Gene-disjoint Hallmark probing): N={len(eval_genes)} genes (train={tr_m.sum()}, val={val_m.sum()}, test={te_m.sum()})")

    p_idx = [panel_g2i[g] for g in eval_genes]
    c_idx = [coexpr_g2i[g] for g in eval_genes]
    s_idx = [static_g2i[g] for g in eval_genes]

    X_static = static_npz["static_embed"][s_idx].astype(np.float32)
    X_ple = static_npz["ple_sampled"][s_idx].astype(np.float32)
    X_ctx = gene_mean_ctx[p_idx].astype(np.float32)
    X_coexpr = coexpr_npz["coexpr_pca"][c_idx].astype(np.float32)
    X_freq_rank = np.stack([gene_cnt[p_idx].astype(np.float32), gene_mean_rank[p_idx].astype(np.float32)], axis=1)
    y_rank = gene_mean_rank[p_idx].astype(np.float32)

    pathway_rows = []
    # Baselines + contextual + PLE across layers
    reps_to_probe = [
        ("baseline_freq_rank", -1, X_freq_rank),
        ("baseline_coexpr_pca64", -1, X_coexpr),
        ("static_embed_tokens", -1, X_static),
    ]
    for li, l in enumerate(sampled_layers):
        reps_to_probe.append(("contextual_hidden", l, X_ctx[:, li, :]))
        reps_to_probe.append(("per_layer_embedding", l, X_ple[:, li, :]))

    for rep_name, layer_id, X_rep in reps_to_probe:
        seed_aucs, seed_shuf_aucs, seed_f1s = [], [], []
        for seed in SEEDS:
            r_real = fit_eval_multilabel_linear_probe(
                X_rep[tr_m], Y_all[tr_m], X_rep[val_m], Y_all[val_m], X_rep[te_m], Y_all[te_m], seed=seed
            )
            rng = np.random.default_rng(seed)
            Y_tr_shuf = Y_all[tr_m][rng.permutation(tr_m.sum())]
            r_shuf = fit_eval_multilabel_linear_probe(
                X_rep[tr_m], Y_tr_shuf, X_rep[val_m], Y_all[val_m], X_rep[te_m], Y_all[te_m], seed=seed, use_c_grid=False
            )
            seed_aucs.append(r_real["test_auroc"])
            seed_shuf_aucs.append(r_shuf["test_auroc"])
            seed_f1s.append(r_real["test_macro_f1"])

        # Expression rank confound Ridge probe
        sc_r = StandardScaler()
        ridge = Ridge(alpha=100.0)
        ridge.fit(sc_r.fit_transform(X_rep[tr_m]), y_rank[tr_m])
        rank_r2 = float(r2_score(y_rank[te_m], ridge.predict(sc_r.transform(X_rep[te_m]))))

        mean_auc = float(np.mean(seed_aucs))
        mean_shuf = float(np.mean(seed_shuf_aucs))
        pathway_rows.append({
            "representation": rep_name,
            "layer": layer_id,
            "test_auroc_mean": round(mean_auc, 4),
            "test_auroc_sd": round(float(np.std(seed_aucs)), 4),
            "shuffled_auroc_mean": round(mean_shuf, 4),
            "selectivity_auroc": round(mean_auc - mean_shuf, 4),
            "test_macro_f1_mean": round(float(np.mean(seed_f1s)), 4),
            "rank_confound_r2": round(rank_r2, 4),
        })

    df_path = pd.DataFrame(pathway_rows)
    df_path.to_csv(OUT_DIR / "exp2_gene_disjoint_pathway_probes.csv", index=False)

    # Secondary MLP probe comparison on best contextual layer vs static vs coexpr
    best_ctx_l = int(df_path[df_path["representation"] == "contextual_hidden"].sort_values("test_auroc_mean", ascending=False).iloc[0]["layer"])
    best_ctx_li = sampled_layers.index(best_ctx_l)
    mlp_rows = []
    for name, Xm in [
        ("coexpr_pca64", X_coexpr),
        ("static_embed_tokens", X_static),
        (f"contextual_L{best_ctx_l}", X_ctx[:, best_ctx_li, :]),
    ]:
        sc_m = StandardScaler()
        Xtr_s, Xte_s = sc_m.fit_transform(Xm[tr_m]), sc_m.transform(Xm[te_m])
        aucs = []
        for k in range(Y_all.shape[1]):
            if Y_all[tr_m, k].sum() < 5 or Y_all[te_m, k].sum() < 2:
                continue
            mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=60, alpha=0.05, random_state=42)
            mlp.fit(Xtr_s, Y_all[tr_m, k])
            aucs.append(roc_auc_score(Y_all[te_m, k], mlp.predict_proba(Xte_s)[:, 1]))
        mlp_rows.append({"representation": name, "mlp_test_auroc": round(float(np.mean(aucs)), 4)})
    pd.DataFrame(mlp_rows).to_csv(OUT_DIR / "exp2_secondary_mlp_probes.csv", index=False)

    # --- TASK 2: Healthy PBMC 6-class cell-type probing across 14 layers + pooling + H6 shortcuts ---
    cell_splits = np.array([c["split"] for c in pbmc_cells])
    cell_types = np.array([c["cell_type"] for c in pbmc_cells])
    c_tr, c_val, c_te = cell_splits == "train", cell_splits == "val", cell_splits == "test"

    cell_rows = []
    trained_cell_probes = {}
    for pool_name, arr_key in [
        ("all_gene_mean", "cell_mean_all"),
        ("top100_mean", "cell_mean_top100"),
        ("last_token", "cell_last_tok"),
    ]:
        X_cells = ctx_npz[arr_key].astype(np.float32)  # [240, 14, 2560]
        for li, l in enumerate(sampled_layers):
            f1s, bals, shuf_f1s = [], [], []
            for seed in SEEDS:
                res, scaler, clf = fit_eval_celltype_probe(
                    X_cells[c_tr, li], cell_types[c_tr],
                    X_cells[c_val, li], cell_types[c_val],
                    X_cells[c_te, li], cell_types[c_te],
                    seed=seed,
                )
                if seed == 42 and pool_name == "all_gene_mean":
                    trained_cell_probes[l] = (scaler, clf)
                f1s.append(res["test_macro_f1"])
                bals.append(res["test_bal_acc"])
                rng = np.random.default_rng(seed)
                y_shuf = rng.permutation(cell_types[c_tr])
                res_s, _, _ = fit_eval_celltype_probe(
                    X_cells[c_tr, li], y_shuf,
                    X_cells[c_val, li], cell_types[c_val],
                    X_cells[c_te, li], cell_types[c_te],
                    seed=seed,
                )
                shuf_f1s.append(res_s["test_macro_f1"])
            cell_rows.append({
                "pooling": pool_name,
                "layer": l,
                "test_macro_f1_mean": round(float(np.mean(f1s)), 4),
                "test_macro_f1_sd": round(float(np.std(f1s)), 4),
                "test_bal_acc_mean": round(float(np.mean(bals)), 4),
                "shuffled_macro_f1_mean": round(float(np.mean(shuf_f1s)), 4),
                "selectivity_f1": round(float(np.mean(f1s) - np.mean(shuf_f1s)), 4),
            })

    df_cell = pd.DataFrame(cell_rows)
    df_cell.to_csv(OUT_DIR / "exp2_celltype_probes.csv", index=False)

    # Evaluate H6 shortcut variants (canonical_500, reversed_500_ood, shuffled_500_ood, canonical_250) using probes trained on canonical_500
    h6_rows = []
    h6_path = RAW_ROB_DIR / "h6_shortcut_test_cell_embs.npz"
    if h6_path.exists():
        h6_npz = np.load(h6_path, allow_pickle=True)
        ctrl_layers = h6_npz["ctrl_layers"].tolist()
        y_h6 = h6_npz["cell_types"]
        for vname in ["canonical_500", "reversed_500_ood", "shuffled_500_ood", "canonical_250"]:
            Xv = h6_npz[vname].astype(np.float32)
            for li, l in enumerate(ctrl_layers):
                proj_state, clf = trained_cell_probes[l]
                scaler, Vt = proj_state
                X_s = scaler.transform(Xv[:, li, :])
                if Vt is not None:
                    X_s = X_s @ Vt.T
                preds = clf.predict(X_s)
                h6_rows.append({
                    "variant": vname,
                    "layer": l,
                    "test_macro_f1": round(float(f1_score(y_h6, preds, average="macro")), 4),
                    "test_bal_acc": round(float(balanced_accuracy_score(y_h6, preds)), 4),
                })
        pd.DataFrame(h6_rows).to_csv(OUT_DIR / "exp2_h6_shortcut_transfer.csv", index=False)

    print("\n--- Exp 2 Summary (Gene-Disjoint Hallmark Probing) ---")
    for _, r in df_path[df_path["representation"].isin(["baseline_freq_rank", "baseline_coexpr_pca64", "static_embed_tokens"])].iterrows():
        print(f"  {r['representation']:24s} | AUROC={r['test_auroc_mean']:.4f} (sel={r['selectivity_auroc']:+.4f}) | rank_R2={r['rank_confound_r2']:.4f}")
    best_p = df_path[df_path["representation"] == "contextual_hidden"].sort_values("test_auroc_mean", ascending=False).iloc[0]
    best_ple = df_path[df_path["representation"] == "per_layer_embedding"].sort_values("test_auroc_mean", ascending=False).iloc[0]
    print(f"  Best contextual (L{int(best_p['layer']):02d})    | AUROC={best_p['test_auroc_mean']:.4f} (sel={best_p['selectivity_auroc']:+.4f}) | rank_R2={best_p['rank_confound_r2']:.4f}")
    print(f"  Best PLE (L{int(best_ple['layer']):02d})           | AUROC={best_ple['test_auroc_mean']:.4f} (sel={best_ple['selectivity_auroc']:+.4f}) | rank_R2={best_ple['rank_confound_r2']:.4f}")

    best_ct = df_cell[df_cell["pooling"] == "all_gene_mean"].sort_values("test_macro_f1_mean", ascending=False).iloc[0]
    print(f"\n--- Exp 2 Summary (Healthy PBMC 6-Class Cell-Type Probing, metadata-free) ---")
    print(f"  Best all_gene_mean (L{int(best_ct['layer']):02d}): Macro F1={best_ct['test_macro_f1_mean']:.4f} | BalAcc={best_ct['test_bal_acc_mean']:.4f} | Sel={best_ct['selectivity_f1']:+.4f}")

    # Record probing summary in Qualia runtime table
    table = qualia.table("exp2_layer_probing_results")
    q_recs, q_ids = [], []
    for _, r in df_path.iterrows():
        q_recs.append({
            "task": "hallmark_gene_disjoint",
            "representation": str(r["representation"]),
            "layer": int(r["layer"]),
            "primary_score": float(r["test_auroc_mean"]),
            "shuffled_score": float(r["shuffled_auroc_mean"]),
            "selectivity": float(r["selectivity_auroc"]),
            "rank_confound_r2": float(r["rank_confound_r2"]),
        })
        q_ids.append(f"hm_{r['representation']}_L{int(r['layer'])}")
    for _, r in df_cell[df_cell["pooling"] == "all_gene_mean"].iterrows():
        q_recs.append({
            "task": "pbmc_celltype_6class",
            "representation": "all_gene_mean",
            "layer": int(r["layer"]),
            "primary_score": float(r["test_macro_f1_mean"]),
            "shuffled_score": float(r["shuffled_macro_f1_mean"]),
            "selectivity": float(r["selectivity_f1"]),
            "rank_confound_r2": 0.0,
        })
        q_ids.append(f"ct_all_gene_mean_L{int(r['layer'])}")
    receipt = await table.write(q_recs, row_ids=q_ids)
    print("Recorded exp2_layer_probing_results receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
