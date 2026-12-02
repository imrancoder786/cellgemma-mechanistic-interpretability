"""Phase 1: Programmatic Architecture, Tokenizer, and Asset Audit for google/cellgemma-e4b.

Runs entirely on CPU using meta-device model instantiation and official Hub metadata
(config.json, model.safetensors.index.json, tokenizer, controls_sample.json,
kg_sentences.json, and ExpressionDecoder assets). Zero GPU spend.
"""

import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import qualia

MODEL_ID = "google/cellgemma-e4b"
OUT_DIR = Path("cellgemma-mechanistic-interpretability/results/processed/arch_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_hub_revision() -> dict:
    api = HfApi()
    info = api.model_info(MODEL_ID)
    files = [{"rfilename": s.rfilename, "size": s.size} for s in info.siblings]
    safetensor_files = [f for f in files if f["rfilename"].endswith(".safetensors") and "decoders/" not in f["rfilename"]]
    decoder_dirs = sorted({f["rfilename"].split("/")[1] for f in files if f["rfilename"].startswith("decoders/")})
    total_weight_bytes = sum(f["size"] or 0 for f in safetensor_files)
    return {
        "model_id": MODEL_ID,
        "sha": info.sha,
        "last_modified": str(info.last_modified),
        "license": info.card_data.license if info.card_data else None,
        "num_files": len(files),
        "safetensor_shards": safetensor_files,
        "total_weight_gb": round(total_weight_bytes / (1024**3), 3),
        "decoder_datasets": decoder_dirs,
    }


def audit_meta_model() -> dict:
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    embed_params = sum(
        p.numel() for n, p in model.named_parameters()
        if "embed_tokens" in n or "lm_head" in n
    )
    ple_embed_params = sum(
        p.numel() for n, p in model.named_parameters()
        if "embed_tokens_per_layer" in n
    )
    token_embed_params = sum(
        p.numel() for n, p in model.named_parameters()
        if n == "model.embed_tokens.weight"
    )
    backbone_params = total_params - embed_params

    # Inspect layer 0 (sliding), layer 5 (full), layer 24 (first KV-shared?), layer 41 (last full)
    sample_layers = {}
    for idx in [0, 5, 23, 24, 41]:
        layer = model.model.layers[idx]
        sample_layers[f"layer_{idx:02d}"] = {
            "layer_type": cfg.layer_types[idx],
            "submodules": {name: type(mod).__name__ for name, mod in layer.named_children()},
            "param_shapes": {name: list(p.shape) for name, p in layer.named_parameters()},
        }

    # Check top-level model.model children
    top_children = {name: type(mod).__name__ for name, mod in model.model.named_children()}

    # Count parameters per layer
    layer_param_counts = []
    for i, layer in enumerate(model.model.layers):
        n_p = sum(p.numel() for p in layer.parameters())
        has_k_proj = hasattr(layer.self_attn, "k_proj") and layer.self_attn.k_proj is not None
        has_v_proj = hasattr(layer.self_attn, "v_proj") and layer.self_attn.v_proj is not None
        layer_param_counts.append({
            "layer": i,
            "layer_type": cfg.layer_types[i],
            "params": n_p,
            "has_k_proj": has_k_proj,
            "has_v_proj": has_v_proj,
            "q_proj_shape": list(layer.self_attn.q_proj.weight.shape),
            "k_proj_shape": list(layer.self_attn.k_proj.weight.shape) if has_k_proj else None,
            "v_proj_shape": list(layer.self_attn.v_proj.weight.shape) if has_v_proj else None,
            "o_proj_shape": list(layer.self_attn.o_proj.weight.shape),
            "mlp_gate_shape": list(layer.mlp.gate_proj.weight.shape),
        })

    # Inspect actual safetensors index keys
    index_path = Path("sources/cellgemma_official/model.safetensors.index.json")
    with open(index_path) as f:
        st_index = json.load(f)
    weight_map = st_index["weight_map"]
    st_keys = sorted(weight_map.keys())
    kv_proj_layers_in_ckpt = sorted({
        int(m.group(1)) for k in st_keys
        if (m := re.search(r"layers\.(\d+)\.self_attn\.k_proj\.weight", k))
    })

    return {
        "model_class": type(model).__name__,
        "config": cfg.to_dict(),
        "total_params": total_params,
        "token_embed_params": token_embed_params,
        "ple_embed_params": ple_embed_params,
        "non_embed_backbone_params": backbone_params,
        "top_level_children": top_children,
        "sample_layers": sample_layers,
        "layer_inventory": layer_param_counts,
        "safetensors_num_tensors": len(st_keys),
        "safetensors_total_size_bytes": st_index.get("metadata", {}).get("total_size"),
        "layers_with_k_proj_in_safetensors": kv_proj_layers_in_ckpt,
        "model_repr_snippet": repr(model)[:3500],
    }


def audit_tokenizer() -> dict:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    vocab = tok.get_vocab()
    added = tok.get_added_vocab()

    # Check IDs >= 262144
    extended_tokens = {t: i for t, i in vocab.items() if i >= 262144}
    # Check how gene symbols are stored (e.g., with leading space? uppercase? bare?)
    sample_genes = ["MYC", "TP53", "CD274", "GAPDH", "ACTB", "MT-CO1", "RPL13A", "GPNMB", "BCL2L11", "EGFR"]
    gene_tok_examples = {}
    for g in sample_genes:
        bare_ids = tok.encode(g, add_special_tokens=False)
        space_ids = tok.encode(" " + g, add_special_tokens=False)
        plus_ids = tok.encode("+" + g, add_special_tokens=False)
        minus_ids = tok.encode("-" + g, add_special_tokens=False)
        space_plus_ids = tok.encode(" +" + g, add_special_tokens=False)
        gene_tok_examples[g] = {
            "bare": [(i, tok.convert_ids_to_tokens(i)) for i in bare_ids],
            "leading_space": [(i, tok.convert_ids_to_tokens(i)) for i in space_ids],
            "plus": [(i, tok.convert_ids_to_tokens(i)) for i in plus_ids],
            "minus": [(i, tok.convert_ids_to_tokens(i)) for i in minus_ids],
            "space_plus": [(i, tok.convert_ids_to_tokens(i)) for i in space_plus_ids],
        }

    # Test a realistic 10-gene cell sentence
    cell_sent = "MT-CO3 RPLP1 RPL19 MT-CO2 MT-CO1 RPS27 RPL13A RPS29 EEF1A1 RPS12"
    cs_ids = tok.encode(cell_sent, add_special_tokens=False)
    res_sent = "+BCL2L11 -OR10A4 +DDX4 -FZD6 +FAT3 -MEOX1"
    rs_ids = tok.encode(res_sent, add_special_tokens=False)

    # Check special tokens
    special_check = {
        "bos_token": (tok.bos_token, tok.bos_token_id),
        "eos_token": (tok.eos_token, tok.eos_token_id),
        "pad_token": (tok.pad_token, tok.pad_token_id),
        "turn_start": ("<|turn>", tok.convert_tokens_to_ids("<|turn>")),
        "turn_end": ("<turn|>", tok.convert_tokens_to_ids("<turn|>")),
    }

    # Inspect prefix/format of extended tokens
    ext_sorted = sorted(extended_tokens.items(), key=lambda kv: kv[1])
    ext_prefix_counts = Counter(t[0] if t else "" for t in extended_tokens)

    return {
        "tokenizer_class": type(tok).__name__,
        "vocab_size_property": tok.vocab_size,
        "len_tokenizer": len(tok),
        "num_added_vocab": len(added),
        "num_tokens_id_ge_262144": len(extended_tokens),
        "first_20_extended": ext_sorted[:20],
        "last_20_extended": ext_sorted[-20:],
        "extended_first_char_top10": ext_prefix_counts.most_common(10),
        "special_tokens": special_check,
        "gene_tokenization_examples": gene_tok_examples,
        "cell_sentence_tokens": [(i, tok.convert_ids_to_tokens(i)) for i in cs_ids],
        "residual_sentence_tokens": [(i, tok.convert_ids_to_tokens(i)) for i in rs_ids],
    }


def audit_bundled_assets() -> dict:
    controls_path = hf_hub_download(MODEL_ID, "controls_sample.json")
    kg_path = hf_hub_download(MODEL_ID, "kg_sentences.json")
    with open(controls_path) as f:
        controls = json.load(f)
    with open(kg_path) as f:
        kg = json.load(f)

    controls_summary = {}
    for ds, obj in controls.items():
        cells = obj.get("cells", [])
        genes = obj.get("genes", [])
        expr0 = np.array(cells[0]["expression"], dtype=np.float32) if cells else np.array([])
        cell_keys = list(cells[0].keys()) if cells else []
        cell_meta_sample = {k: v for k, v in cells[0].items() if k != "expression"} if cells else {}
        controls_summary[ds] = {
            "num_cells": len(cells),
            "num_genes": len(genes),
            "cell_keys": cell_keys,
            "sample_cell_meta": cell_meta_sample,
            "expr0_nonzero": int((expr0 > 0).sum()) if len(expr0) else 0,
            "expr0_max": float(expr0.max()) if len(expr0) else 0.0,
        }

    kg_lengths = [len(v.split()) for v in kg.values()]
    sample_kg_genes = [g for g in ["MYC", "TP53", "BCL2L11", "CD274", "GPNMB"] if g in kg]

    # Inspect decoders/tahoe and decoders/k562
    decoders_info = {}
    for dname in ["tahoe", "k562", "parse", "norman"]:
        cfg_p = hf_hub_download(MODEL_ID, f"decoders/{dname}/config.json")
        md_p = hf_hub_download(MODEL_ID, f"decoders/{dname}/mean_delta_global.json")
        w_p = hf_hub_download(MODEL_ID, f"decoders/{dname}/model.safetensors")
        with open(cfg_p) as f:
            dcfg = json.load(f)
        with open(md_p) as f:
            md = json.load(f)
        sd = safetensors.torch.load_file(w_p)
        decoders_info[dname] = {
            "config": dcfg,
            "num_mean_delta_genes": len(md),
            "state_dict_shapes": {k: list(v.shape) for k, v in sd.items()},
            "total_decoder_params": int(sum(v.numel() for v in sd.values())),
        }

    return {
        "controls_datasets": list(controls.keys()),
        "controls_summary": controls_summary,
        "kg_num_genes": len(kg),
        "kg_word_count_stats": {
            "min": int(min(kg_lengths)),
            "median": float(np.median(kg_lengths)),
            "mean": float(np.mean(kg_lengths)),
            "max": int(max(kg_lengths)),
        },
        "kg_samples": {g: kg[g][:400] for g in sample_kg_genes},
        "decoders_info": decoders_info,
    }


async def main():
    print("Auditing Hub metadata...")
    hub = audit_hub_revision()
    print(f"SHA: {hub['sha']} | Weights: {hub['total_weight_gb']} GB | Decoders: {len(hub['decoder_datasets'])}")

    print("Auditing meta-device model structure...")
    meta = audit_meta_model()
    print(
        f"Model class: {meta['model_class']} | Total params: {meta['total_params']:,} | "
        f"Token embed: {meta['token_embed_params']:,} | PLE embed: {meta['ple_embed_params']:,} | "
        f"Backbone: {meta['non_embed_backbone_params']:,}"
    )
    print(f"Layers with k_proj in safetensors: {meta['layers_with_k_proj_in_safetensors']}")

    print("Auditing tokenizer...")
    tok_info = audit_tokenizer()
    print(
        f"Vocab size: {tok_info['len_tokenizer']} | Extended (>=262144): {tok_info['num_tokens_id_ge_262144']} | "
        f"First 5 extended: {tok_info['first_20_extended'][:5]}"
    )

    print("Auditing bundled assets (controls_sample, kg_sentences, decoders)...")
    assets = audit_bundled_assets()
    print(f"Controls datasets: {assets['controls_datasets']} | KG genes: {assets['kg_num_genes']}")

    full_report = {
        "hub": hub,
        "meta_model": meta,
        "tokenizer": tok_info,
        "assets": assets,
    }
    out_file = OUT_DIR / "architecture_audit.json"
    with open(out_file, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"Saved audit report to {out_file}")

    # Record verified architectural constants as runtime evidence in Qualia knowledge graph
    table = qualia.table("cellgemma_architecture_audit")
    records = [
        {
            "component": "cellgemma_e4b_total",
            "model_sha": hub["sha"][:12],
            "num_layers": int(meta["config"]["num_hidden_layers"]),
            "hidden_size": int(meta["config"]["hidden_size"]),
            "vocab_size": int(tok_info["len_tokenizer"]),
            "extended_gene_tokens": int(tok_info["num_tokens_id_ge_262144"]),
            "total_params": int(meta["total_params"]),
            "non_embed_params": int(meta["non_embed_backbone_params"]),
            "ple_embed_params": int(meta["ple_embed_params"]),
            "weight_size_gb": float(hub["total_weight_gb"]),
            "num_decoders": int(len(hub["decoder_datasets"])),
            "kg_gene_count": int(assets["kg_num_genes"]),
        }
    ]
    receipt = await table.write(records, row_ids=["cellgemma-e4b-v1"])
    print("Recorded architecture audit table receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
