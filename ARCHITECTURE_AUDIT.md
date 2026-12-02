# CellGemma (`google/cellgemma-e4b`) Architecture & Implementation Audit

**Audit Date:** 2026-12-02  
**Model Repository:** `google/cellgemma-e4b` (Apache 2.0)  
**Verified Hub Revision SHA:** `6212145e0131d3744171739ea5232afc6aaa7c76` (Last modified: `2026-12-01 13:21:17 UTC`)  
**Verified Transformers Implementation:** `transformers==5.25.0`, class `Gemma4ForCausalLM` (`model_type="gemma4_text"`)  
**Audit Source:** Programmatic meta-device inspection (`scripts/audit_architecture.py`), `config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `cellgemma-inference.ipynb`, and `cellgemma-report.pdf`.

---

## 1. Executive Parameter & Memory Inventory

| Component | Exact Module Path | Shape / Spec | Parameters | % of Total | BF16 Memory |
|---|---|---|---:|---:|---:|
| Main Token Embeddings (tied with `lm_head`) | `model.embed_tokens.weight` | `[282240, 2560]` | 722,534,400 | 9.35% | 1.35 GB |
| **Per-Layer Embeddings (PLE)** | `model.embed_tokens_per_layer.weight` | `[282240, 10752]` (`42 × 256`) | **3,034,644,480** | **39.26%** | 5.65 GB |
| Non-Embedding Transformer Backbone (42 layers + projections + norms) | `model.layers[0..41]`, `per_layer_model_projection`, norms | 42 decoder layers | 3,973,352,448 | 51.40% | 7.40 GB |
| **Total Model Parameters** | `Gemma4ForCausalLM` | 665 safetensor tensors (3 shards) | **7,730,531,328** | **100.00%** | **14.40 GB** (15.46 GB on disk) |
| Stage 2 `ExpressionDecoder` (per dataset, 13 bundled) | `decoders/<dataset>/model.safetensors` | `BN(13) -> Linear(13,32) -> 2×Linear(32,32) -> Linear(32,1)` | 2,699 | <0.001% | <0.02 MB |

**Critical Architectural Observation #1 (Per-Layer Embeddings):** Nearly 40% of CellGemma's parameters (3.035B) reside in `model.embed_tokens_per_layer`, storing a dedicated 256-dimensional vector per token per layer across all 42 layers. Consequently, token identity—including all 19,881 randomly initialized protein-coding gene tokens—is re-injected directly into the residual stream at **every single layer** via a gated residual branch.

**Critical Architectural Observation #2 (KV-Cache Sharing at Layers 24–41):** Inspection of `model.safetensors.index.json` and `Gemma4ForCausalLM` confirms that `num_kv_shared_layers = 18`:
- **Layers 0–23 (24 layers):** Possess full `q_proj`, `k_proj`, `v_proj`, `o_proj` (and `q_norm`, `k_norm`, `v_norm`).
- **Layers 24–41 (18 layers):** Possess **no `k_proj` or `v_proj`** parameters at all! They compute queries `q_proj` and attend over shared KV states computed by earlier layers (`shared_kv_states`), while retaining full MLP (`2560 → 10240 → 2560`) and PLE gated residual blocks.

**Critical Architectural Observation #3 (Hybrid 5:1 Local/Global Attention & Effective Gene Span):**
- **35 Sliding-Window Layers** (`sliding_window = 512`, `head_dim = 256`, 8 Q heads, 2 KV heads, standard RoPE $\theta = 10{,}000$): layers `{0–4, 6–10, 12–16, 18–22, 24–28, 30–34, 36–40}`.
- **7 Full-Attention Layers** (`head_dim = 512`, 8 Q heads, 2 KV heads, proportional RoPE `partial_rotary_factor=0.25`, $\theta = 1{,}000{,}000$): layers `{5, 11, 17, 23, 29, 35, 41}`.
- Because of tokenization (Section 3 below), a 512-token sliding window spans only **~256 genes** in a space-separated cell sentence. Cross-section integration across a 1,000-gene `Source:`, 1,000-gene `Mean Global prediction:`, and perturbation/STRING metadata **must** route through the 7 full-attention layers (`5, 11, 17, 23, 29, 35, 41`).

---

## 2. Exact Per-Layer Module Hierarchy & Tensor Shapes

For batch size $B$ and sequence length $T$ ($d = 2560$, $d_{\text{mlp}} = 10240$, $d_{\text{ple}} = 256$):

| Layer Group | Layers | `q_proj` | `k_proj` / `v_proj` | `o_proj` | `mlp.{gate,up,down}` | `per_layer_{gate,proj}` | Params / Layer |
|---|---|---|---|---|---|---|---:|
| Sliding + KV-producing | 0–4, 6–10, 12–16, 18–22 | `[2048, 2560]` | `[512, 2560]` each | `[2560, 2048]` | `[10240,2560] ×2, [2560,10240]` | `[256,2560], [2560,256]` | 93,074,432 |
| Full + KV-producing | 5, 11, 17, 23 | `[4096, 2560]` | `[1024, 2560]` each | `[2560, 4096]` | `[10240,2560] ×2, [2560,10240]` | `[256,2560], [2560,256]` | 106,182,144 |
| Sliding + KV-shared | 24–28, 30–34, 36–40 | `[2048, 2560]` | *None (shared)* | `[2560, 2048]` | `[10240,2560] ×2, [2560,10240]` | `[256,2560], [2560,256]` | 90,452,736 |
| Full + KV-shared | 29, 35, 41 | `[4096, 2560]` | *None (shared)* | `[2560, 4096]` | `[10240,2560] ×2, [2560,10240]` | `[256,2560], [2560,256]` | 100,938,752 |

### Exact Forward Pass of `Gemma4TextDecoderLayer[l]` (Verified from `modeling_gemma4.py`)
Given input residual stream $h_l \in \mathbb{R}^{B \times T \times 2560}$ and per-layer input $p_l \in \mathbb{R}^{B \times T \times 256}$:
1. **Self-Attention Sub-Block:**
   $$a_l = \mathrm{post\_attention\_layernorm}\big(\mathrm{self\_attn}(\mathrm{input\_layernorm}(h_l))\big), \qquad h_l^{(1)} = h_l + a_l$$
2. **MLP Sub-Block (GeGLU with `GELUTanh`):**
   $$m_l = \mathrm{post\_feedforward\_layernorm}\big(\mathrm{mlp}(\mathrm{pre\_feedforward\_layernorm}(h_l^{(1)}))\big), \qquad h_l^{(2)} = h_l^{(1)} + m_l$$
3. **Per-Layer Embedding (PLE) Gated Sub-Block:**
   $$g_l = \mathrm{post\_per\_layer\_input\_norm}\big(W_{\text{proj},l}(\mathrm{GELUTanh}(W_{\text{gate},l} h_l^{(2)}) \odot p_l)\big), \qquad h_l^{(3)} = h_l^{(2)} + g_l$$
4. **Layer Scalar Scaling:**
   $$h_{l+1} = \gamma_l \cdot h_l^{(3)}$$
5. **Final Head:** `model.norm(h_42)` $\to$ tied `lm_head` (`[282240, 2560]`) with `final_logit_softcapping = 30.0` ($\text{logits} = 30 \cdot \tanh(z / 30)$).

---

## 3. Gene-Native Tokenizer Audit

Verified using `AutoTokenizer.from_pretrained("google/cellgemma-e4b")` (`GemmaTokenizer`):
- **Total vocabulary size:** `282,240` (`0..262,143` base Gemma 4 tokens; `262,144..282,239` = `20,096` extended slots comprising **19,881 canonical HGNC protein-coding gene symbols** plus `215` `<unused_extra_*>` padding slots for TPU alignment).
- **Special tokens:** `<pad>=0`, `<eos>=1`, `<bos>=2`, `<|turn>=105`, `<turn|>=106`.
- **Verified Interleaved Space Tokenization:** Added gene tokens have **no** leading SentencePiece space `▁`. Therefore:
  - Bare gene: `"MYC"` $\to$ `[277135 ('MYC')]` (1 token).
  - Space-prefixed gene: `" MYC"` $\to$ `[236743 ('▁'), 277135 ('MYC')]` (2 tokens).
  - Cell sentence `"MT-CO3 RPLP1 RPL19"` $\to$ `[278924 ('MT-CO3'), 236743 ('▁'), 275711 ('RPLP1'), 236743 ('▁'), 263393 ('RPL19')]`.
  - Residual output `"+BCL2L11 -OR10A4 +DDX4"` $\to$ `[236862 ('+'), 262270 ('BCL2L11'), 753 ('▁-'), 262386 ('OR10A4'), 900 ('▁+'), 280138 ('DDX4')]`.
- **Consequence for Interpretability:** A 1,000-gene `Source:` cell sentence occupies **1,999 tokens**; a full perturbation prompt (`Source:` + `Mean Global prediction:` + metadata/STRING) occupies **~4,100–4,500 tokens**. Activation extraction **must** filter positions strictly to token IDs belonging to the 19,881 gene vocabulary so space tokens (`236743`) never contaminate gene representations $h_l(g, c)$.

---

## 4. Separation of the Five Information Sources in CellGemma

| Stage / Source | Exact Mechanism in `google/cellgemma-e4b` | How We Isolate It Experimentally |
|---|---|---|
| 1. Input baseline cell expression | `Source:` top-1,000 rank-ordered gene symbols (`controls_sample.json` or scRNA-seq) | Exp 1 & 3: rank-matched & position-matched controls; Exp 5: reversed/shuffled rank and truncated top-K |
| 2. Perturbation & metadata conditioning | `Drug name`, `Drug SMILES`, `Concentration`, `Gene knockdown:` | Exp 3 & 5: metadata-stripped prompts (`Source:`-only or neutral prompts) vs. full prompts |
| 3. External biological knowledge (STRING) | `kg_sentences.json` (19,881 genes; median 142 words, mean 189 words, max 499 words of `GENE1 functional GENE2` triples) | Exp 5: **Test-time KG ablation** comparing True KG vs. No KG vs. Shuffled/Decoy KG on identical control cells |
| 4. Transformer parametric representations & residual DEG generation | `embed_tokens` + 42-layer `embed_tokens_per_layer` + 42 decoder layers $\to$ signed `+GENE`/`-GENE` logits | Exp 1–4: static vs. PLE vs. contextual $h_l(g,c)$ geometry, gene-disjoint probes, and sub-block causal ablations |
| 5. Continuous numerical reconstruction | `ExpressionDecoder` (`decoders/<dataset>/`, 13 datasets bundled, 2,699 params each; BN(13)+3×32 ReLU MLP+exp non-negative soft-clamp) | Phase 4: verified end-to-end reproduction; separated cleanly from Stage 1 logits in Exp 1–5 |

---

## 5. Non-Perturbing Activation Hook & Intervention Design

### Read-Only Extraction (Zero Prediction Drift)
We attach PyTorch forward hooks (`module.register_forward_hook`) returning `None` (never modifying the tensor in place, detaching and casting to `float32` on CPU only for selected gene token indices):
- **Residual stream post-layer $l$:** `model.model.layers[l]` output $\to h_{l+1} \in \mathbb{R}^{B \times T \times 2560}$.
- **Static input embedding:** `model.model.embed_tokens` output $\to h_0 \in \mathbb{R}^{B \times T \times 2560}$.
- **Sub-block outputs:**
  - Attention writer: `model.model.layers[l].post_attention_layernorm`
  - MLP writer: `model.model.layers[l].post_feedforward_layernorm`
  - PLE writer: `model.model.layers[l].post_per_layer_input_norm`
- **Verification Gate (Phase 3):** Assert `torch.equal(logits_clean, logits_hooked)` (exact bit-level equality under deterministic BF16 forward pass) before running any experiment.

### Causal Interventions (Exp 4)
Because `post_attention_layernorm`, `post_feedforward_layernorm`, and `post_per_layer_input_norm` each produce the exact additive update added to the residual stream (`residual + hidden_states`), returning a modified tensor from a forward hook on any of these three modules cleanly implements:
1. **Zero ablation:** return `torch.zeros_like(out)` (baseline OOD reference).
2. **Mean ablation (Zhang & Nanda, 2024):** return `mean_out.expand_as(out)` computed over a reference calibration batch (in-distribution control).
3. **Resample / activation patching:** replace specific token spans (e.g., perturbation/KG tokens or source cell tokens) at layer $l$ with activations from a matched donor/control prompt.
4. **Matched-magnitude random noise / random-layer control:** inject isotropic noise with identical L2 norm or ablate randomly selected layers of matched type (sliding vs. full, KV-producing vs. KV-shared) to distinguish specialized biological computation from nonspecific global degradation.

---

## 6. Architecture Diagram (Textual Schematic)

```
Input Prompt Tokens [B, T]  (e.g. T ≈ 4,200; gene tokens interleaved with '▁')
  ├──► model.embed_tokens (282240 × 2560) ────────────────────────────────► h_0 [B, T, 2560]
  └──► model.embed_tokens_per_layer (282240 × 42 × 256) + per_layer_model_proj ──► p_{0..41} [B, T, 42, 256]
                                                                                     │
  ┌───────────────────────── 42 × Gemma4TextDecoderLayer ────────────────────────────┘
  │  Layers 0–23: KV-producing  (Full Attn at 5,11,17,23; Sliding-512 elsewhere)
  │  Layers 24–41: KV-shared    (Full Attn at 29,35,41;   Sliding-512 elsewhere; NO k_proj/v_proj)
  │
  │  For each layer l:
  │    h_l ──► RMSNorm ─► SelfAttn ─► RMSNorm ──(+)──► h_l^(1)        [Hook A: post_attention_layernorm]
  │    h_l^(1) ─► RMSNorm ─► GeGLU MLP ─► RMSNorm ─(+)─► h_l^(2)      [Hook M: post_feedforward_layernorm]
  │    h_l^(2) ─► Gate(256) ⊙ p_l ─► Proj(2560) ─► RMSNorm ─(+)─► h_l^(3) [Hook P: post_per_layer_input_norm]
  │    h_{l+1} = layer_scalar[l] * h_l^(3)                             [Hook H: layers[l]]
  └──────────────────────────────────────────────────────────────────────────────────
                                         │
                                         ▼
  model.norm (RMSNorm) ──► Tied lm_head (282240 × 2560) ──► softcap(30.0) ──► Logits (+GENE / -GENE)
                                                                                     │
                                                                    [Stage 2, optional, CPU]
                                                                    ExpressionDecoder MLP (2,699 params)
                                                                    + Mean-Shift Skip Connection (x_base)
                                                                                     ▼
                                                                    Predicted Continuous Expression & LFC
```
