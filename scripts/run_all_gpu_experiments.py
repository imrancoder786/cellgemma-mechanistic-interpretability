"""Consolidated Single-Session GPU Experiment Runner for CellGemma-E4B Mechanistic Interpretability.

Loads google/cellgemma-e4b ONCE in BF16 and runs:
  Stage A (Phase 3): Environment check, BF16 load, exact bit-level hook invariance gate
  Stage B (Phase 4): Official inference reproduction (Tahoe drug + K562 MYC/TP53 + ExpressionDecoder)
  Stage C (Phase 6-8): Static embed_tokens, 42-layer PLE, and 14-layer contextual activations for 240 PBMC cells
  Stage D (Phase 9): Causal sub-block ablations (Attention vs MLP vs PLE; Mean vs Zero; 9 architectural layers)
  Stage E (Phase 10): Test-time STRING KG ablation (19 targets x 4 KG conditions) + H6 rank/length controls

All outputs are persisted immediately after each stage so partial progress is never lost.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add project root to path
PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from src.models.cellgemma_loader import (
    MODEL_ID,
    ReadOnlyActivationCache,
    build_prompt,
    drug_perturbation_text,
    load_cellgemma_model,
    load_control_cell,
    load_decoder,
    load_hf_json,
    reconstruct_expression,
    wrap_gemma4_turn,
)

import qualia

SEED = 42
SAMPLED_LAYERS = [0, 3, 5, 8, 11, 14, 17, 20, 23, 24, 29, 35, 38, 41]
CAUSAL_LAYERS = [2, 5, 14, 17, 23, 24, 29, 38, 41]
SUB_BLOCKS = [
    ("attn", "post_attention_layernorm"),
    ("mlp", "post_feedforward_layernorm"),
    ("ple", "post_per_layer_input_norm"),
]

RAW_DIR = PROJ_ROOT / "results" / "raw"
DATA_DIR = PROJ_ROOT / "results" / "processed" / "dataset"


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_gpu_mem_gb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    return 0.0


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
) -> tuple[str, list[int]]:
    inputs = tokenizer(
        wrap_gemma4_turn(prompt),
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    do_sample = temperature > 0.0
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.eos_token_id, eot_id],
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    gen_ids = outputs[0, inputs["input_ids"].shape[1] :].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, gen_ids


def stage_a_smoke_and_hook_gate(model, tokenizer, controls_data, tahoe_mean_deltas) -> dict:
    print("\n=== STAGE A (Phase 3): GPU Smoke Test & Exact Hook Invariance Gate ===")
    out_dir = RAW_DIR / "exp00_smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    genes, ctrl_expr, baseline = load_control_cell(controls_data, "tahoe", 0, tahoe_mean_deltas)
    prompt = build_prompt(
        drug_perturbation_text("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5),
        genes,
        ctrl_expr,
        baseline,
    )
    inputs = tokenizer(wrap_gemma4_turn(prompt), return_tensors="pt", add_special_tokens=False).to(model.device)
    seq_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        out_clean = model(**inputs, use_cache=False)
        logits_clean = out_clean.logits[0, -1, :].detach().cpu()

    gate_layers = [0, 5, 11, 17, 23, 29, 35, 41]
    with ReadOnlyActivationCache(model, gate_layers, token_positions=[-1]) as cache:
        with torch.no_grad():
            out_hooked = model(**inputs, use_cache=False)
            logits_hooked = out_hooked.logits[0, -1, :].detach().cpu()

    max_abs_diff = float((logits_clean - logits_hooked).abs().max().item())
    exact_equal = bool(torch.equal(logits_clean, logits_hooked))
    captured_shapes = {str(k): list(v.shape) for k, v in cache.activations.items()}

    result = {
        "status": "PASSED" if max_abs_diff == 0.0 else "FAILED",
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "prompt_seq_len": seq_len,
        "exact_bit_equal": exact_equal,
        "max_abs_logit_diff": max_abs_diff,
        "captured_shapes": captured_shapes,
        "peak_vram_gb": get_gpu_mem_gb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "smoke_test_result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"Smoke test: {result['status']} | seq_len={seq_len} | max_diff={max_abs_diff} | VRAM={result['peak_vram_gb']} GB")
    if max_abs_diff > 0.0:
        raise RuntimeError(f"Hook invariance gate FAILED: max_abs_diff={max_abs_diff}")
    return result


def stage_b_official_reproduction(model, tokenizer, controls_data, kg_sentences, decoders_bundle) -> dict:
    print("\n=== STAGE B (Phase 4): Official CellGemma Inference Reproduction ===")
    out_dir = RAW_DIR / "exp01_reproduction"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tahoe_dec, tahoe_md = decoders_bundle["tahoe"]
    k562_dec, k562_md = decoders_bundle["k562"]

    cases = []
    # 1. Tahoe Panobinostat (drug)
    t_genes, t_ctrl, t_base = load_control_cell(controls_data, "tahoe", 0, tahoe_md)
    drug_prompt = build_prompt(
        drug_perturbation_text("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5),
        t_genes,
        t_ctrl,
        t_base,
    )
    cases.append(("tahoe_panobinostat", "tahoe", drug_prompt, t_genes, t_ctrl, t_base, tahoe_dec))

    # 2. K562 MYC knockdown (genetic)
    k_genes0, k_ctrl0, k_base0 = load_control_cell(controls_data, "k562", 0, k562_md)
    myc_prompt = build_prompt(f"Gene knockdown: {kg_sentences['MYC'].strip()}", k_genes0, k_ctrl0, k_base0)
    cases.append(("k562_myc_knockdown", "k562", myc_prompt, k_genes0, k_ctrl0, k_base0, k562_dec))

    # 3. K562 TP53 knockdown (genetic)
    k_genes1, k_ctrl1, k_base1 = load_control_cell(controls_data, "k562", 1, k562_md)
    tp53_prompt = build_prompt(f"Gene knockdown: {kg_sentences['TP53'].strip()}", k_genes1, k_ctrl1, k_base1)
    cases.append(("k562_tp53_knockdown", "k562", tp53_prompt, k_genes1, k_ctrl1, k_base1, k562_dec))

    repro_records = []
    for name, ds, prompt, genes, ctrl, base, dec in cases:
        set_seed(SEED)
        t_case = time.time()
        resp_sampled, ids_sampled = generate_response(model, tokenizer, prompt, max_new_tokens=128, temperature=0.7)
        resp_greedy, ids_greedy = generate_response(model, tokenizer, prompt, max_new_tokens=128, temperature=0.0)
        pred_expr, lfc, up, down = reconstruct_expression(resp_sampled, genes, ctrl, base, dec)
        top_up_idx = np.argsort(lfc)[::-1][:10]
        top_dn_idx = np.argsort(lfc)[:10]
        rec = {
            "case": name,
            "dataset": ds,
            "sampled_response": resp_sampled,
            "greedy_response": resp_greedy,
            "n_generated_tokens_sampled": len(ids_sampled),
            "n_parsed_up": len(up),
            "n_parsed_down": len(down),
            "parsed_up_top10": up[:10],
            "parsed_down_top10": down[:10],
            "pred_expr_min": float(pred_expr.min()),
            "pred_expr_max": float(pred_expr.max()),
            "lfc_min": float(lfc.min()),
            "lfc_max": float(lfc.max()),
            "non_negative_verified": bool(pred_expr.min() >= 0.0),
            "top_reconstructed_up": [(genes[i], round(float(lfc[i]), 4)) for i in top_up_idx],
            "top_reconstructed_down": [(genes[i], round(float(lfc[i]), 4)) for i in top_dn_idx],
            "elapsed_sec": round(time.time() - t_case, 2),
        }
        repro_records.append(rec)
        print(
            f"  [{name}] parsed +{len(up)}/-{len(down)} DEGs | "
            f"min_expr={rec['pred_expr_min']:.6f} | top+={up[:5]} | top-={down[:5]}"
        )

    summary = {
        "status": "PASSED" if all(r["n_parsed_up"] + r["n_parsed_down"] >= 5 and r["non_negative_verified"] for r in repro_records) else "FAILED",
        "cases": repro_records,
        "peak_vram_gb": get_gpu_mem_gb(),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "reproduction_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def stage_c_extract_representations(model, tokenizer) -> dict:
    print("\n=== STAGE C (Phase 6-8): Static, PLE, and 240-Cell Contextual Representation Extraction ===")
    out_dir = RAW_DIR / "exp02_representations"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(DATA_DIR / "gene_annotations.json") as f:
        annots = json.load(f)
    with open(DATA_DIR / "pbmc_eval_cells.json") as f:
        pbmc_cells = json.load(f)

    gene_to_tid: dict[str, int] = annots["gene_to_token_id"]
    tid_to_gene: dict[int, str] = {v: k for k, v in gene_to_tid.items()}
    all_genes = sorted(gene_to_tid.keys())
    all_tids = torch.tensor([gene_to_tid[g] for g in all_genes], dtype=torch.long)

    # 1. Extract static embed_tokens for all 19,881 genes
    print("Extracting static embed_tokens [19881, 2560]...")
    embed_w = model.model.embed_tokens.weight.detach().cpu()
    static_gene_emb = embed_w[all_tids].to(torch.float16).numpy()

    # 2. Extract Per-Layer Embeddings (PLE) for all 19,881 genes across 42 layers
    print("Extracting Per-Layer Embeddings (embed_tokens_per_layer) [19881, 42, 256]...")
    ple_w = model.model.embed_tokens_per_layer.weight.detach().cpu()
    ple_genes = ple_w[all_tids].view(len(all_genes), 42, 256)
    ple_l2_norms = ple_genes.float().norm(dim=-1).numpy().astype(np.float32)  # [19881, 42]
    ple_sampled = ple_genes[:, SAMPLED_LAYERS, :].to(torch.float16).numpy()  # [19881, 14, 256]
    del ple_w, ple_genes

    np.savez_compressed(
        out_dir / "static_and_ple_embeddings.npz",
        genes=np.array(all_genes),
        token_ids=all_tids.numpy(),
        static_embed=static_gene_emb,
        ple_sampled=ple_sampled,
        ple_l2_norms=ple_l2_norms,
        sampled_layers=np.array(SAMPLED_LAYERS, dtype=np.int32),
    )
    print(f"Saved static_and_ple_embeddings.npz ({static_gene_emb.shape}, {ple_sampled.shape})")

    # 3. Identify top 40 shared multi-cell-type genes for Exp 3 contextual analysis
    # Pick genes expressed in all 6 cell types with highest minimum count across the 6 cell types
    ct_gene_counts = defaultdict(Counter)
    for rec in pbmc_cells:
        ct = rec["cell_type"]
        for g in rec["top_genes"]:
            ct_gene_counts[g][ct] += 1
    shared_candidates = [
        (min(ct_gene_counts[g].values()), sum(ct_gene_counts[g].values()), g)
        for g in ct_gene_counts
        if len(ct_gene_counts[g]) == 6
    ]
    shared_candidates.sort(reverse=True)
    # Mix top ubiquitous genes + moderately expressed variable genes across all 6 cell types
    # Take 20 highest min-count + 20 mid-rank shared genes (min_count >= 10) for rank diversity!
    top20_shared = [g for _, _, g in shared_candidates[:20]]
    mid_shared_pool = [g for mc, tc, g in shared_candidates[20:] if mc >= 10]
    step = max(1, len(mid_shared_pool) // 20)
    mid20_shared = mid_shared_pool[::step][:20]
    tracked_shared_genes = set(top20_shared + mid20_shared)
    print(f"Tracking {len(tracked_shared_genes)} shared multi-cell-type genes for Exp 3.")

    # 4. Run forward pass on all 240 PBMC cells (metadata-free Source:-only prompt)
    n_cells = len(pbmc_cells)
    n_layers = len(SAMPLED_LAYERS)
    d_model = 2560

    panel_genes = sorted({g for rec in pbmc_cells for g in rec["top_genes"]})
    panel_g2i = {g: i for i, g in enumerate(panel_genes)}
    n_panel = len(panel_genes)

    cell_mean_all = np.zeros((n_cells, n_layers, d_model), dtype=np.float32)
    cell_mean_top100 = np.zeros((n_cells, n_layers, d_model), dtype=np.float32)
    cell_last_tok = np.zeros((n_cells, n_layers, d_model), dtype=np.float32)

    gene_sum = np.zeros((n_panel, n_layers, d_model), dtype=np.float64)
    gene_cnt = np.zeros(n_panel, dtype=np.int32)
    gene_rank_sum = np.zeros(n_panel, dtype=np.float64)

    shared_occ_vecs = []
    shared_occ_meta = []

    for ci, rec in enumerate(tqdm(pbmc_cells, desc="PBMC 240 repr extraction")):
        prompt = f"Source: {rec['cell_sentence']}\n"
        inputs = tokenizer(wrap_gemma4_turn(prompt), return_tensors="pt", add_special_tokens=False).to(model.device)
        ids = inputs["input_ids"][0].tolist()

        # Exact gene token positions (excluding '▁' space tokens and prompt framing!)
        gene_pos = []
        gene_names_at_pos = []
        for pos, tid in enumerate(ids):
            if tid in tid_to_gene:
                gene_pos.append(pos)
                gene_names_at_pos.append(tid_to_gene[tid])
        last_pos = len(ids) - 1
        extract_pos = gene_pos + [last_pos]

        with ReadOnlyActivationCache(model, SAMPLED_LAYERS, token_positions=extract_pos) as cache:
            with torch.no_grad():
                _ = model(**inputs, use_cache=False)

        # Stack [n_layers, len(extract_pos), d_model]
        stacked = np.stack([cache.activations[l][0].numpy() for l in SAMPLED_LAYERS], axis=0)
        gene_vecs = stacked[:, :-1, :]  # [n_layers, n_genes_in_cell, d_model]
        cell_last_tok[ci] = stacked[:, -1, :]
        cell_mean_all[ci] = gene_vecs.mean(axis=1)
        cell_mean_top100[ci] = gene_vecs[:, : min(100, gene_vecs.shape[1]), :].mean(axis=1)

        # Accumulate per-gene contextual mean and track shared gene occurrences
        for r, (gname, pos) in enumerate(zip(gene_names_at_pos, gene_pos)):
            gi = panel_g2i.get(gname)
            if gi is not None:
                gene_sum[gi] += gene_vecs[:, r, :]
                gene_cnt[gi] += 1
                gene_rank_sum[gi] += float(r)
            if gname in tracked_shared_genes:
                shared_occ_vecs.append(gene_vecs[:, r, :].astype(np.float16))
                shared_occ_meta.append({
                    "gene": gname,
                    "cell_idx": ci,
                    "cell_type": rec["cell_type"],
                    "split": rec["split"],
                    "expr_rank": r,
                    "token_pos": pos,
                })

    valid_g = gene_cnt > 0
    gene_mean_ctx = np.zeros((n_panel, n_layers, d_model), dtype=np.float16)
    gene_mean_ctx[valid_g] = (gene_sum[valid_g] / gene_cnt[valid_g, None, None]).astype(np.float16)
    gene_mean_rank = np.zeros(n_panel, dtype=np.float32)
    gene_mean_rank[valid_g] = (gene_rank_sum[valid_g] / gene_cnt[valid_g]).astype(np.float32)

    np.savez_compressed(
        out_dir / "pbmc_contextual_representations.npz",
        sampled_layers=np.array(SAMPLED_LAYERS, dtype=np.int32),
        cell_mean_all=cell_mean_all.astype(np.float16),
        cell_mean_top100=cell_mean_top100.astype(np.float16),
        cell_last_tok=cell_last_tok.astype(np.float16),
        panel_genes=np.array(panel_genes),
        gene_mean_ctx=gene_mean_ctx,
        gene_cnt=gene_cnt,
        gene_mean_rank=gene_mean_rank,
    )
    np.savez_compressed(
        out_dir / "shared_gene_occurrences.npz",
        sampled_layers=np.array(SAMPLED_LAYERS, dtype=np.int32),
        occ_vecs=np.stack(shared_occ_vecs, axis=0),  # [N_occ, 14, 2560] float16
    )
    with open(out_dir / "shared_gene_occurrences_meta.json", "w") as f:
        json.dump(shared_occ_meta, f)

    summary = {
        "n_cells_extracted": n_cells,
        "n_panel_genes": int(valid_g.sum()),
        "n_shared_occurrences": len(shared_occ_meta),
        "n_tracked_shared_genes": len(tracked_shared_genes),
        "sampled_layers": SAMPLED_LAYERS,
        "peak_vram_gb": get_gpu_mem_gb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "extraction_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Stage C complete in {summary['elapsed_sec']}s | {len(shared_occ_meta)} shared occurrences saved.")
    return summary


def compute_kl_and_metrics(
    clean_logits: torch.Tensor,
    int_logits: torch.Tensor,
    gene_tids_t: torch.Tensor,
    syntax_tids_t: torch.Tensor,
) -> dict:
    # Restrict to 19,881 gene tokens for biological distribution shift
    p_gene = F.softmax(clean_logits[gene_tids_t].float(), dim=-1).clamp(min=1e-12)
    q_gene = F.softmax(int_logits[gene_tids_t].float(), dim=-1).clamp(min=1e-12)
    kl_gene = float((p_gene * (p_gene.log() - q_gene.log())).sum().item())

    # Full vocab KL
    p_full = F.softmax(clean_logits.float(), dim=-1).clamp(min=1e-12)
    q_full = F.softmax(int_logits.float(), dim=-1).clamp(min=1e-12)
    kl_full = float((p_full * (p_full.log() - q_full.log())).sum().item())

    # Syntax token KL (formatting tokens: +, -, ▁+, ▁-, <turn|>, <eos>, ▁)
    p_syn = F.softmax(clean_logits[syntax_tids_t].float(), dim=-1).clamp(min=1e-12)
    q_syn = F.softmax(int_logits[syntax_tids_t].float(), dim=-1).clamp(min=1e-12)
    kl_syntax = float((p_syn * (p_syn.log() - q_syn.log())).sum().item())

    # Top-20 gene token Jaccard overlap
    top20_clean = set(torch.topk(clean_logits[gene_tids_t], 20).indices.tolist())
    top20_int = set(torch.topk(int_logits[gene_tids_t], 20).indices.tolist())
    jaccard20 = len(top20_clean & top20_int) / max(1, len(top20_clean | top20_int))
    top1_match = int(torch.argmax(clean_logits[gene_tids_t]).item() == torch.argmax(int_logits[gene_tids_t]).item())

    # Syntax mass preservation (probability mass on '+' / '-' / '▁+' / '▁-')
    syn_mass_clean = float(p_full[syntax_tids_t[:4]].sum().item())
    syn_mass_int = float(q_full[syntax_tids_t[:4]].sum().item())

    return {
        "kl_gene": round(kl_gene, 6),
        "kl_full": round(kl_full, 6),
        "kl_syntax": round(kl_syntax, 6),
        "jaccard_top20_gene": round(jaccard20, 4),
        "top1_gene_match": top1_match,
        "syntax_sign_mass_clean": round(syn_mass_clean, 4),
        "syntax_sign_mass_int": round(syn_mass_int, 4),
    }


def stage_d_causal_interventions(model, tokenizer, controls_data, kg_sentences, decoders_bundle) -> dict:
    print("\n=== STAGE D (Phase 9): Controlled Causal Sub-Block Ablations (Attn vs MLP vs PLE) ===")
    out_dir = RAW_DIR / "exp04_causal_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(DATA_DIR / "gene_annotations.json") as f:
        annots = json.load(f)
    gene_tids_t = torch.tensor(sorted(annots["gene_to_token_id"].values()), dtype=torch.long)

    syntax_strs = ["+", "-", "\u2581+", "\u2581-", "<turn|>", "<eos>", "\u2581"]
    syntax_tids = [tokenizer.convert_tokens_to_ids(s) for s in syntax_strs]
    syntax_tids = [t for t in syntax_tids if t is not None and t >= 0]
    syntax_tids_t = torch.tensor(syntax_tids, dtype=torch.long)

    _, tahoe_md = decoders_bundle["tahoe"]
    _, k562_md = decoders_bundle["k562"]

    # Build 12 diverse benign evaluation prompts (6 k562 genetic + 6 tahoe drug) + 6 calibration prompts
    # Teacher-force with leading "+" so the next-token distribution sits directly on the 19,881 gene vocabulary!
    k562_targets = ["MYC", "TP53", "CDK4", "E2F1", "RPL5", "STAT3"]
    eval_prompts = []
    for idx, g in enumerate(k562_targets):
        genes, ctrl, base = load_control_cell(controls_data, "k562", idx, k562_md)
        p = build_prompt(f"Gene knockdown: {kg_sentences[g].strip()}", genes, ctrl, base, top_k=500)
        eval_prompts.append((f"k562_{g}", "genetic", wrap_gemma4_turn(p) + "+"))

    for idx in range(6):
        genes, ctrl, base = load_control_cell(controls_data, "tahoe", idx, tahoe_md)
        p = build_prompt(
            drug_perturbation_text("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5),
            genes,
            ctrl,
            base,
            top_k=500,
        )
        eval_prompts.append((f"tahoe_cell{idx}", "drug", wrap_gemma4_turn(p) + "+"))

    # Calibration prompts (distinct cells/targets) to estimate per-layer sub-block mean activations
    calib_prompts = []
    for idx, g in enumerate(["MAPK1", "MTOR", "HDAC1"]):
        genes, ctrl, base = load_control_cell(controls_data, "k562", 10 + idx, k562_md)
        p = build_prompt(f"Gene knockdown: {kg_sentences[g].strip()}", genes, ctrl, base, top_k=500)
        calib_prompts.append(wrap_gemma4_turn(p) + "+")
    for idx in range(3):
        genes, ctrl, base = load_control_cell(controls_data, "tahoe", 10 + idx, tahoe_md)
        p = build_prompt(
            drug_perturbation_text("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5),
            genes,
            ctrl,
            base,
            top_k=500,
        )
        calib_prompts.append(wrap_gemma4_turn(p) + "+")

    # 1. Collect calibration mean activations (last-token & sequence-mean) for each (layer, sub_block)
    print("Computing calibration means for in-distribution mean ablation...")
    mean_accum = {(l, sb_key): [] for l in CAUSAL_LAYERS for sb_key, _ in SUB_BLOCKS}
    for cp in calib_prompts:
        inputs = tokenizer(cp, return_tensors="pt", add_special_tokens=False).to(model.device)
        handles = []
        for l in CAUSAL_LAYERS:
            for sb_key, mod_attr in SUB_BLOCKS:
                mod = getattr(model.model.layers[l], mod_attr)
                def _make_cap(key):
                    def _h(_m, _i, out):
                        mean_accum[key].append(out.detach().float().mean(dim=(0, 1)).cpu())
                        return None
                    return _h
                handles.append(mod.register_forward_hook(_make_cap((l, sb_key))))
        with torch.no_grad():
            _ = model(**inputs, use_cache=False)
        for h in handles:
            h.remove()

    calib_means = {k: torch.stack(v, dim=0).mean(dim=0) for k, v in mean_accum.items()}

    # 2. Compute clean logits for all 12 eval prompts
    print("Computing clean baseline logits on 12 evaluation prompts...")
    clean_cache = []
    for pname, modality, text in eval_prompts:
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**inputs, use_cache=False).logits[0, -1, :].detach().cpu()
        clean_cache.append((pname, modality, inputs, logits))

    # 3. Sweep (layer x sub_block x method)
    rows = []
    total_conds = len(CAUSAL_LAYERS) * len(SUB_BLOCKS) * 2
    pbar = tqdm(total=total_conds, desc="Exp 4 causal sub-block ablations")
    for l in CAUSAL_LAYERS:
        layer_type = model.config.layer_types[l]
        kv_regime = "kv_producing" if l < 24 else "kv_shared"
        for sb_key, mod_attr in SUB_BLOCKS:
            mod = getattr(model.model.layers[l], mod_attr)
            mean_vec = calib_means[(l, sb_key)].to(device=model.device, dtype=torch.bfloat16)
            for method in ["mean", "zero"]:
                def _ablate(_m, _i, out, _method=method, _mv=mean_vec):
                    if _method == "zero":
                        return torch.zeros_like(out)
                    return _mv.view(1, 1, -1).expand_as(out)

                handle = mod.register_forward_hook(_ablate)
                try:
                    for pname, modality, inputs, clean_logits in clean_cache:
                        with torch.no_grad():
                            int_logits = model(**inputs, use_cache=False).logits[0, -1, :].detach().cpu()
                        m = compute_kl_and_metrics(clean_logits, int_logits, gene_tids_t, syntax_tids_t)
                        rows.append({
                            "prompt": pname,
                            "modality": modality,
                            "layer": l,
                            "layer_type": layer_type,
                            "kv_regime": kv_regime,
                            "sub_block": sb_key,
                            "method": method,
                            **m,
                        })
                finally:
                    handle.remove()
                pbar.update(1)
    pbar.close()

    # 4. Matched-magnitude random-direction noise control on 3 representative layers (5, 23, 38)
    print("Running matched-magnitude random noise control on layers [5, 23, 38]...")
    for l in [5, 23, 38]:
        layer_type = model.config.layer_types[l]
        kv_regime = "kv_producing" if l < 24 else "kv_shared"
        for sb_key, mod_attr in SUB_BLOCKS:
            mod = getattr(model.model.layers[l], mod_attr)
            def _rand_ablate(_m, _i, out):
                gen = torch.Generator(device=out.device).manual_seed(SEED + l)
                noise = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype)
                # Match per-token L2 norm exactly
                out_norm = out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                noise_norm = noise.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                return (noise.float() * (out_norm / noise_norm)).to(out.dtype)

            handle = mod.register_forward_hook(_rand_ablate)
            try:
                for pname, modality, inputs, clean_logits in clean_cache:
                    with torch.no_grad():
                        int_logits = model(**inputs, use_cache=False).logits[0, -1, :].detach().cpu()
                    m = compute_kl_and_metrics(clean_logits, int_logits, gene_tids_t, syntax_tids_t)
                    rows.append({
                        "prompt": pname,
                        "modality": modality,
                        "layer": l,
                        "layer_type": layer_type,
                        "kv_regime": kv_regime,
                        "sub_block": sb_key,
                        "method": "norm_matched_noise",
                        **m,
                    })
            finally:
                handle.remove()

    with open(out_dir / "causal_ablation_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    summary = {
        "n_rows": len(rows),
        "n_prompts": len(eval_prompts),
        "layers": CAUSAL_LAYERS,
        "peak_vram_gb": get_gpu_mem_gb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "causal_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Stage D complete in {summary['elapsed_sec']}s | {len(rows)} causal measurements saved.")
    return summary


def stage_e_kg_ablation_and_shortcuts(model, tokenizer, controls_data, decoders_bundle) -> dict:
    print("\n=== STAGE E (Phase 10): Test-Time STRING KG Ablation (H5) & Shortcut Controls (H6) ===")
    out_dir = RAW_DIR / "exp05_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(DATA_DIR / "gene_annotations.json") as f:
        annots = json.load(f)
    with open(DATA_DIR / "kg_ablation_panel.json") as f:
        kg_panel = json.load(f)
    with open(DATA_DIR / "pbmc_eval_cells.json") as f:
        pbmc_cells = json.load(f)

    gene_tids_t = torch.tensor(sorted(annots["gene_to_token_id"].values()), dtype=torch.long)
    syntax_strs = ["+", "-", "\u2581+", "\u2581-", "<turn|>", "<eos>", "\u2581"]
    syntax_tids_t = torch.tensor([tokenizer.convert_tokens_to_ids(s) for s in syntax_strs], dtype=torch.long)

    _, k562_md = decoders_bundle["k562"]
    genes0, ctrl0, base0 = load_control_cell(controls_data, "k562", 0, k562_md)

    # --- Part 1: H5 STRING KG Ablation across all 19 benign target genes ---
    kg_rows = []
    probe_layers = [0, 5, 11, 17, 23, 29, 35, 41]
    for item in tqdm(kg_panel, desc="H5 STRING KG ablation (19 targets)"):
        target = item["target_gene"]
        true_partners = set(item["true_partners"])
        decoy_partners = set(item["decoy_partners"])

        cond_texts = {
            "true_kg": item["true_kg_text"],
            "no_kg": item["no_kg_text"],
            "shuffled_kg": item["shuffled_kg_text"],
            "decoy_kg": item["decoy_kg_text"],
        }

        cond_logits = {}
        cond_hidden = {}
        cond_gen_genes = {}

        for cname, ptext in cond_texts.items():
            prompt = build_prompt(ptext, genes0, ctrl0, base0, top_k=500)
            # Forward pass at "+" boundary for exact gene-vocab logits & hidden state
            inp = tokenizer(wrap_gemma4_turn(prompt) + "+", return_tensors="pt", add_special_tokens=False).to(model.device)
            with ReadOnlyActivationCache(model, probe_layers, token_positions=[-1]) as cache:
                with torch.no_grad():
                    logits = model(**inp, use_cache=False).logits[0, -1, :].detach().cpu()
            cond_logits[cname] = logits
            cond_hidden[cname] = {l: cache.activations[l][0, 0, :].numpy() for l in probe_layers}

            # Greedy generation (max_new_tokens=64) to measure actual predicted DEGs & STRING partner copying!
            resp_text, _ = generate_response(model, tokenizer, prompt, max_new_tokens=64, temperature=0.0)
            toks = resp_text.split()
            pred_genes = [t[1:].upper() for t in toks if (t.startswith("+") or t.startswith("-")) and len(t) > 1]
            cond_gen_genes[cname] = pred_genes

        true_set = set(cond_gen_genes["true_kg"])
        for cname in ["true_kg", "no_kg", "shuffled_kg", "decoy_kg"]:
            m = compute_kl_and_metrics(cond_logits["true_kg"], cond_logits[cname], gene_tids_t, syntax_tids_t)
            gset = set(cond_gen_genes[cname])
            jaccard_gen = len(true_set & gset) / max(1, len(true_set | gset))
            n_pred = max(1, len(gset))
            true_partner_copy = len(gset & true_partners) / n_pred
            decoy_partner_copy = len(gset & decoy_partners) / n_pred
            target_self_pred = int(target in gset)
            layer_cos = {}
            for l in probe_layers:
                v0 = cond_hidden["true_kg"][l]
                v1 = cond_hidden[cname][l]
                cos = float(np.dot(v0, v1) / ((np.linalg.norm(v0) * np.linalg.norm(v1)) + 1e-12))
                layer_cos[str(l)] = round(cos, 5)
            kg_rows.append({
                "target_gene": target,
                "decoy_source_gene": item["decoy_source_gene"],
                "condition": cname,
                "n_gen_genes": len(gset),
                "gen_genes_top15": cond_gen_genes[cname][:15],
                "gen_jaccard_vs_true_kg": round(jaccard_gen, 4),
                "true_partner_copy_rate": round(true_partner_copy, 4),
                "decoy_partner_copy_rate": round(decoy_partner_copy, 4),
                "target_self_predicted": target_self_pred,
                "layer_cos_vs_true_kg": layer_cos,
                **m,
            })

    with open(out_dir / "kg_ablation_results.json", "w") as f:
        json.dump(kg_rows, f, indent=2)

    # --- Part 2: H6 Rank-order (OOD) and top-K truncation controls on 48 held-out test PBMC cells ---
    test_cells = [c for c in pbmc_cells if c["split"] == "test"]
    tid_to_gene = {v: k for k, v in annots["gene_to_token_id"].items()}
    rng = np.random.default_rng(SEED)
    ctrl_layers = [0, 5, 11, 17, 23, 29, 35, 41]
    shortcut_variants = ["canonical_500", "reversed_500_ood", "shuffled_500_ood", "canonical_250"]
    variant_cell_embs = {v: np.zeros((len(test_cells), len(ctrl_layers), 2560), dtype=np.float16) for v in shortcut_variants}

    for ci, rec in enumerate(tqdm(test_cells, desc="H6 rank/length controls (48 test cells)")):
        genes_500 = list(rec["top_genes"])
        shuf_genes = list(genes_500)
        rng.shuffle(shuf_genes)
        seqs = {
            "canonical_500": " ".join(genes_500),
            "reversed_500_ood": " ".join(genes_500[::-1]),
            "shuffled_500_ood": " ".join(shuf_genes),
            "canonical_250": " ".join(genes_500[:250]),
        }
        for vname, seq in seqs.items():
            inp = tokenizer(wrap_gemma4_turn(f"Source: {seq}\n"), return_tensors="pt", add_special_tokens=False).to(model.device)
            ids = inp["input_ids"][0].tolist()
            gpos = [pos for pos, tid in enumerate(ids) if tid in tid_to_gene]
            with ReadOnlyActivationCache(model, ctrl_layers, token_positions=gpos) as cache:
                with torch.no_grad():
                    _ = model(**inp, use_cache=False)
            for li, l in enumerate(ctrl_layers):
                variant_cell_embs[vname][ci, li] = cache.activations[l][0].mean(dim=0).numpy().astype(np.float16)

    np.savez_compressed(
        out_dir / "h6_shortcut_test_cell_embs.npz",
        ctrl_layers=np.array(ctrl_layers, dtype=np.int32),
        cell_types=np.array([c["cell_type"] for c in test_cells]),
        **variant_cell_embs,
    )

    summary = {
        "n_kg_rows": len(kg_rows),
        "n_test_cells_h6": len(test_cells),
        "peak_vram_gb": get_gpu_mem_gb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "robustness_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Stage E complete in {summary['elapsed_sec']}s.")
    return summary


async def main():
    t_start = time.time()
    set_seed(SEED)
    print(f"Starting consolidated GPU run | CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_all_gpu_experiments.py")

    t_load = time.time()
    tokenizer, model = load_cellgemma_model(MODEL_ID, dtype=torch.bfloat16)
    load_sec = round(time.time() - t_load, 2)
    print(f"Loaded {MODEL_ID} in {load_sec}s | VRAM={get_gpu_mem_gb()} GB")

    controls_data = load_hf_json("controls_sample.json")
    kg_sentences = load_hf_json("kg_sentences.json")
    decoders_bundle = {
        "tahoe": load_decoder("tahoe"),
        "k562": load_decoder("k562"),
    }

    res_a = stage_a_smoke_and_hook_gate(model, tokenizer, controls_data, decoders_bundle["tahoe"][1])
    res_b = stage_b_official_reproduction(model, tokenizer, controls_data, kg_sentences, decoders_bundle)
    res_c = stage_c_extract_representations(model, tokenizer)
    res_d = stage_d_causal_interventions(model, tokenizer, controls_data, kg_sentences, decoders_bundle)
    res_e = stage_e_kg_ablation_and_shortcuts(model, tokenizer, controls_data, decoders_bundle)

    total_sec = round(time.time() - t_start, 2)
    run_manifest = {
        "model_id": MODEL_ID,
        "load_sec": load_sec,
        "total_gpu_sec": total_sec,
        "peak_vram_gb": get_gpu_mem_gb(),
        "stage_a": res_a,
        "stage_b_status": res_b["status"],
        "stage_c": res_c,
        "stage_d": res_d,
        "stage_e": res_e,
    }
    with open(PROJ_ROOT / "results" / "manifests" / "gpu_run_manifest.json", "w") as f:
        json.dump(run_manifest, f, indent=2)

    # Record consolidated GPU run evidence in Qualia knowledge table
    table = qualia.table("gpu_experiment_runs")
    receipt = await table.write(
        [
            {
                "run_id": "cellgemma_consolidated_a100_v1",
                "gpu_device": res_a["device_name"],
                "model_load_sec": float(load_sec),
                "total_gpu_sec": float(total_sec),
                "peak_vram_gb": float(get_gpu_mem_gb()),
                "hook_max_abs_diff": float(res_a["max_abs_logit_diff"]),
                "repro_status": res_b["status"],
                "n_pbmc_cells": int(res_c["n_cells_extracted"]),
                "n_causal_rows": int(res_d["n_rows"]),
                "n_kg_rows": int(res_e["n_kg_rows"]),
            }
        ],
        row_ids=["gpu-run-v1"],
    )
    print(f"\nALL GPU STAGES COMPLETE in {total_sec}s ({total_sec/60:.1f} min) | receipt={receipt}")


if __name__ == "__main__":
    asyncio.run(main())
