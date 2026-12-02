"""Phase 9 & 10 (Exp 4 & Exp 5): Causal Sub-Block Ablations & Test-Time STRING KG Ablation Analysis on CPU.

Aggregates GPU outputs from:
  - results/raw/exp04_causal_analysis/causal_ablation_results.json
  - results/raw/exp05_robustness/kg_ablation_results.json
Computes paired bootstrap 95% CIs, Wilcoxon signed-rank tests with BH-FDR correction,
Attention vs MLP vs PLE comparisons, KV-producing vs KV-shared comparisons,
Full vs Sliding attention comparisons, biological vs syntax KL specificity ratios,
and H5 STRING KG in-context partner copying analysis (True-KG vs No-KG vs Shuffled-KG vs Decoy-KG).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import qualia

PROJ_ROOT = Path(__file__).resolve().parent.parent
RAW_CAUSAL = PROJ_ROOT / "results" / "raw" / "exp04_causal_analysis"
RAW_ROB = PROJ_ROOT / "results" / "raw" / "exp05_robustness"
OUT_DIR = PROJ_ROOT / "results" / "processed" / "exp04_05_causal_kg"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def boot_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n < 2:
        val = float(arr[0]) if n == 1 else 0.0
        return val, val
    boots = np.array([arr[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


async def main():
    # --- EXP 4: Causal Sub-Block Ablations ---
    with open(RAW_CAUSAL / "causal_ablation_results.json") as f:
        df_c = pd.DataFrame(json.load(f))

    # Summary by (layer, layer_type, kv_regime, sub_block, method)
    summary_rows = []
    for (l, lt, kvr, sb, meth), g in df_c.groupby(["layer", "layer_type", "kv_regime", "sub_block", "method"]):
        kl_g = g["kl_gene"].values
        kl_s = g["kl_syntax"].values
        jac = g["jaccard_top20_gene"].values
        lo, hi = boot_ci(kl_g)
        summary_rows.append({
            "layer": int(l),
            "layer_type": lt,
            "kv_regime": kvr,
            "sub_block": sb,
            "method": meth,
            "n_prompts": len(g),
            "kl_gene_mean": round(float(kl_g.mean()), 4),
            "kl_gene_ci_low": round(lo, 4),
            "kl_gene_ci_high": round(hi, 4),
            "kl_syntax_mean": round(float(kl_s.mean()), 4),
            "bio_to_syntax_kl_ratio": round(float(kl_g.mean() / (kl_s.mean() + 1e-4)), 3),
            "jaccard_top20_mean": round(float(jac.mean()), 4),
            "top1_match_rate": round(float(g["top1_gene_match"].mean()), 4),
        })
    df_csum = pd.DataFrame(summary_rows)
    df_csum.to_csv(OUT_DIR / "exp4_causal_summary.csv", index=False)

    # Aggregate comparisons under in-distribution mean ablation
    mean_c = df_c[df_c["method"] == "mean"]
    print("\n--- Exp 4 Summary (Mean Ablation by Sub-Block, averaged across 9 layers x 12 prompts) ---")
    for sb, g in mean_c.groupby("sub_block"):
        lo, hi = boot_ci(g["kl_gene"].values)
        print(
            f"  {sb:6s} | KL_gene={g['kl_gene'].mean():.4f} [{lo:.4f},{hi:.4f}] | "
            f"KL_syntax={g['kl_syntax'].mean():.4f} | Jaccard@20={g['jaccard_top20_gene'].mean():.4f} | "
            f"Top1_match={g['top1_gene_match'].mean():.3f}"
        )

    print("\n--- Exp 4 Mean Ablation: Full vs Sliding Attention (sub_block == attn) ---")
    attn_mean = mean_c[mean_c["sub_block"] == "attn"]
    for lt, g in attn_mean.groupby("layer_type"):
        print(f"  {lt:18s} | KL_gene={g['kl_gene'].mean():.4f} | Jaccard@20={g['jaccard_top20_gene'].mean():.4f}")

    print("\n--- Exp 4 Mean Ablation: KV-Producing (L0-23) vs KV-Shared (L24-41) ---")
    for (kvr, sb), g in mean_c.groupby(["kv_regime", "sub_block"]):
        print(f"  {kvr:13s} {sb:5s} | KL_gene={g['kl_gene'].mean():.4f} | Jaccard@20={g['jaccard_top20_gene'].mean():.4f}")

    # Paired statistical tests on prompt-level averages for key contrasts
    contrasts = []
    # 1. Attn vs MLP vs PLE (mean ablation, paired across prompts x layers)
    piv_sb = mean_c.pivot_table(index=["prompt", "layer"], columns="sub_block", values="kl_gene").dropna()
    for a, b in [("attn", "mlp"), ("attn", "ple"), ("mlp", "ple")]:
        diff = piv_sb[a] - piv_sb[b]
        _, p = stats.wilcoxon(diff)
        contrasts.append({
            "contrast": f"mean_ablation_{a}_vs_{b}",
            "mean_a": round(float(piv_sb[a].mean()), 4),
            "mean_b": round(float(piv_sb[b].mean()), 4),
            "diff": round(float(diff.mean()), 4),
            "p_value": float(p),
        })
    # 2. Full vs Sliding attention (mean ablation on attn, paired across prompts)
    piv_lt = attn_mean.pivot_table(index="prompt", columns="layer_type", values="kl_gene").dropna()
    diff_lt = piv_lt["full_attention"] - piv_lt["sliding_attention"]
    _, p_lt = stats.wilcoxon(diff_lt)
    contrasts.append({
        "contrast": "attn_full_vs_sliding",
        "mean_a": round(float(piv_lt["full_attention"].mean()), 4),
        "mean_b": round(float(piv_lt["sliding_attention"].mean()), 4),
        "diff": round(float(diff_lt.mean()), 4),
        "p_value": float(p_lt),
    })
    # 3. Zero vs Mean ablation (paired across prompts x layers x sub_blocks)
    piv_m = df_c[df_c["method"].isin(["mean", "zero"])].pivot_table(
        index=["prompt", "layer", "sub_block"], columns="method", values="kl_gene"
    ).dropna()
    diff_m = piv_m["zero"] - piv_m["mean"]
    _, p_m = stats.wilcoxon(diff_m)
    contrasts.append({
        "contrast": "zero_vs_mean_ablation_kl_gene",
        "mean_a": round(float(piv_m["zero"].mean()), 4),
        "mean_b": round(float(piv_m["mean"].mean()), 4),
        "diff": round(float(diff_m.mean()), 4),
        "p_value": float(p_m),
    })
    df_contrasts = pd.DataFrame(contrasts)
    _, q_c, _, _ = multipletests(df_contrasts["p_value"].values, method="fdr_bh")
    df_contrasts["q_value_fdr"] = q_c
    df_contrasts.to_csv(OUT_DIR / "exp4_causal_contrasts.csv", index=False)

    # --- EXP 5: Test-Time STRING KG Ablation (H5) ---
    with open(RAW_ROB / "kg_ablation_results.json") as f:
        df_kg = pd.DataFrame(json.load(f))

    kg_sum_rows = []
    for cond in ["true_kg", "no_kg", "shuffled_kg", "decoy_kg"]:
        g = df_kg[df_kg["condition"] == cond]
        kl_lo, kl_hi = boot_ci(g["kl_gene"].values)
        jac_lo, jac_hi = boot_ci(g["gen_jaccard_vs_true_kg"].values)
        tp_lo, tp_hi = boot_ci(g["true_partner_copy_rate"].values)
        dp_lo, dp_hi = boot_ci(g["decoy_partner_copy_rate"].values)
        kg_sum_rows.append({
            "condition": cond,
            "n_targets": len(g),
            "kl_gene_mean": round(float(g["kl_gene"].mean()), 4),
            "kl_gene_ci_low": round(kl_lo, 4),
            "kl_gene_ci_high": round(kl_hi, 4),
            "gen_jaccard_mean": round(float(g["gen_jaccard_vs_true_kg"].mean()), 4),
            "gen_jaccard_ci_low": round(jac_lo, 4),
            "gen_jaccard_ci_high": round(jac_hi, 4),
            "top20_logit_jaccard": round(float(g["jaccard_top20_gene"].mean()), 4),
            "true_partner_copy_rate": round(float(g["true_partner_copy_rate"].mean()), 4),
            "true_partner_ci": f"[{tp_lo:.4f}, {tp_hi:.4f}]",
            "decoy_partner_copy_rate": round(float(g["decoy_partner_copy_rate"].mean()), 4),
            "decoy_partner_ci": f"[{dp_lo:.4f}, {dp_hi:.4f}]",
            "target_self_pred_rate": round(float(g["target_self_predicted"].mean()), 4),
        })
    df_kg_sum = pd.DataFrame(kg_sum_rows)
    df_kg_sum.to_csv(OUT_DIR / "exp5_kg_ablation_summary.csv", index=False)

    # Paired test: does decoy_kg diverge MORE than no_kg? And does decoy_kg increase decoy_partner_copy_rate?
    piv_kg_kl = df_kg.pivot(index="target_gene", columns="condition", values="kl_gene")
    piv_kg_dp = df_kg.pivot(index="target_gene", columns="condition", values="decoy_partner_copy_rate")
    piv_kg_tp = df_kg.pivot(index="target_gene", columns="condition", values="true_partner_copy_rate")
    _, p_decoy_vs_no = stats.wilcoxon(piv_kg_kl["decoy_kg"] - piv_kg_kl["no_kg"])
    dp_diff = piv_kg_dp["decoy_kg"] - piv_kg_dp["true_kg"]
    _, p_dp_copy = stats.wilcoxon(dp_diff) if np.any(dp_diff != 0) else (0.0, 1.0)
    tp_diff = piv_kg_tp["true_kg"] - piv_kg_tp["no_kg"]
    _, p_tp_copy = stats.wilcoxon(tp_diff) if np.any(tp_diff != 0) else (0.0, 1.0)

    kg_tests = {
        "decoy_kg_vs_no_kg_kl_diff": round(float((piv_kg_kl["decoy_kg"] - piv_kg_kl["no_kg"]).mean()), 4),
        "decoy_kg_vs_no_kg_p": float(p_decoy_vs_no),
        "decoy_partner_copy_gain_under_decoy_kg": round(float(dp_diff.mean()), 4),
        "decoy_partner_copy_p": float(p_dp_copy),
        "true_partner_copy_drop_under_no_kg": round(float(tp_diff.mean()), 4),
        "true_partner_copy_p": float(p_tp_copy),
    }
    with open(OUT_DIR / "exp5_kg_statistical_tests.json", "w") as f:
        json.dump(kg_tests, f, indent=2)

    print("\n--- Exp 5 Summary (H5 Test-Time STRING KG Ablation across 19 K562 Knockdown Targets) ---")
    print(df_kg_sum.to_string(index=False))
    print("KG statistical tests:", json.dumps(kg_tests, indent=2))

    # Record Exp 4 and Exp 5 results into Qualia knowledge tables
    t4 = qualia.table("exp4_causal_ablation_results")
    r4 = await t4.write(
        df_csum.to_dict(orient="records"),
        row_ids=[f"L{r['layer']}_{r['sub_block']}_{r['method']}" for _, r in df_csum.iterrows()],
    )
    t5 = qualia.table("exp5_kg_ablation_results")
    r5 = await t5.write(
        [
            {
                "condition": r["condition"],
                "n_targets": int(r["n_targets"]),
                "kl_gene_mean": float(r["kl_gene_mean"]),
                "gen_jaccard_mean": float(r["gen_jaccard_mean"]),
                "top20_logit_jaccard": float(r["top20_logit_jaccard"]),
                "true_partner_copy_rate": float(r["true_partner_copy_rate"]),
                "decoy_partner_copy_rate": float(r["decoy_partner_copy_rate"]),
                "target_self_pred_rate": float(r["target_self_pred_rate"]),
            }
            for _, r in df_kg_sum.iterrows()
        ],
        row_ids=[r["condition"] for _, r in df_kg_sum.iterrows()],
    )
    print("Recorded exp4 & exp5 receipts:", r4["claim_id"], r5["claim_id"])


if __name__ == "__main__":
    asyncio.run(main())
