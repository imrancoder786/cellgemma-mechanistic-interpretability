# Educational Learning Guide: Mechanistic Interpretability of Biological Foundation Models

Written for a junior AI researcher who wants to understand, defend, and extend every mathematical, architectural, and statistical choice in this project.

---

## 1. Why CellGemma Uses Gene-Native Tokens (and Our Interleaved-Space Discovery)

Standard language-model tokenizers (BPE / SentencePiece) break human gene symbols into 3–4 arbitrary subwords (e.g., `CD274 → CD, 2, 7, 4`), inflating sequence length and scattering one gene's identity across multiple positions. CellGemma adds **19,881 dedicated protein-coding gene tokens** (`IDs 262,144–282,024`) on top of Gemma 4's `262,144` base tokens.

**What we caught by auditing the real tokenizer (`scripts/audit_architecture.py`):** Because those added tokens do not include a leading SentencePiece space `▁`, a space-separated cell sentence like `"MT-CO3 RPLP1 RPL19"` tokenizes as `[MT-CO3, ▁, RPLP1, ▁, RPL19]`. Every gene token is separated by a standalone space token (`236743`). That single implementation detail has two huge consequences:
1. A 512-token sliding attention window spans only **~256 genes**, not 512!
2. When extracting hidden states $h_l(g, c)$ for genes, you **must** filter token positions to `token_id in gene_vocab`, otherwise half your vectors are `'▁'` space tokens!

---

## 2. How Cellular Inputs Become Transformer Representations & Residual Streams

A single cell's RNA-seq count vector $x_{\text{ctrl}} \in \mathbb{R}^{19,881}$ is converted into a **rank-ordered cell sentence** listing its top-$K$ expressed genes from highest to lowest expression. At layer 0, each token ID $t_i$ looks up a 2,560-dimensional vector $h_0(i) = E[t_i]$ from `model.embed_tokens`.

Inside a Transformer, the **residual stream** $h_l \in \mathbb{R}^{T \times 2560}$ acts as a shared communication bus. In standard Transformers, each layer adds two updates (Attention + MLP). In **Gemma 4 E4B / CellGemma**, reading `modeling_gemma4.py` revealed **three** additive residual updates per layer:
$$h_l^{(1)} = h_l + \text{Attn}_l(h_l), \quad h_l^{(2)} = h_l^{(1)} + \text{MLP}_l(h_l^{(1)}), \quad h_l^{(3)} = h_l^{(2)} + \text{PLE}_l(h_l^{(2)}, e_l(t_i)), \quad h_{l+1} = \gamma_l h_l^{(3)}$$
where **Per-Layer Embeddings (PLE)** inject a token-specific 256-dim vector at *every* layer (`3.035B` parameters = `39.3%` of the model!). Furthermore, Layers `24–41` have no `k_proj`/`v_proj` weights—they reuse cached Keys and Values from Layers `0–23` (**KV-cache sharing**).

---

## 3. How Activation Hooks Work (Without Breaking Predictions)

PyTorch's `module.register_forward_hook(fn)` runs `fn(module, inputs, output)` every time a layer executes:
- **Read-only hook (`ReadOnlyActivationCache` in `src/models/cellgemma_loader.py`):** Copies `output[:, positions, :].detach().cpu()` and returns `None`. Returning `None` guarantees PyTorch leaves the forward pass untouched—which we proved with our Phase 3 gate (`max_abs_logit_diff = 0.0`, exact bit equality!).
- **Intervention hook (Exp 4):** Returning a modified tensor from `post_attention_layernorm`, `post_feedforward_layernorm`, or `post_per_layer_input_norm` replaces ONLY that sub-block's additive contribution before it is added to the residual stream.

---

## 4. Linear Probing, Selectivity, and Why Gene-Disjoint Splits Are Mandatory

A **linear probe** fits a simple regularized linear model $\hat{y} = W h_l + b$ on frozen activations $h_l$ to test whether biological property $y$ (e.g., MSigDB Hallmark pathway membership) is linearly decodable at layer $l$.

**Two classic traps we avoided:**
1. **Probe memorization (Hewitt & Liang, 2019):** A high-capacity MLP probe can memorize random labels. We therefore use L2-regularized linear probes and compute **selectivity** = $\text{AUROC}_{\text{real}} - \text{AUROC}_{\text{shuffled}}$ (our shuffled controls scored ~`0.49–0.51`, confirming genuine selectivity of `+0.318` to `+0.343`).
2. **Gene-identity leakage (Hu et al., 2026):** If gene `MYC` appears in both training and test cells, a probe only has to memorize `MYC`'s token identity to achieve high pathway accuracy! Splitting strictly by **disjoint genes** (`2,491 train / 834 val / 835 unseen test genes`) forces the probe to generalize to genes it has **never seen before**.

---

## 5. Correlation vs. Causation: Probing vs. Ablation vs. Patching

- **Probing (Exp 2)** only proves *"information is present in layer $l$."* It cannot prove the model *uses* that information to predict perturbed genes.
- **Zero ablation** sets a sub-block's output to `0`, which can push downstream LayerNorms out of distribution.
- **Mean ablation (Exp 4, Zhang & Nanda 2024)** replaces a sub-block's output with its average over a held-out calibration set, removing input-specific signal while staying in-distribution. We measure causal impact via **KL divergence** over the 19,881 gene logits:
  $$D_{\text{KL}}(P_{\text{clean}}^{\text{gene}} \| P_{\text{ablated}}^{\text{gene}}) = \sum_{g=1}^{19,881} P_{\text{clean}}(g) \log \frac{P_{\text{clean}}(g)}{P_{\text{ablated}}(g)}$$
  and compare it against **syntax-token KL** (`+`, `-`, `<turn|>`) to make sure we aren't just breaking formatting!
- **Activation patching** goes one step further by swapping activations from a clean prompt into a corrupted prompt (or vice versa) to test sufficiency.

---

## 6. How Statistical Shortcut Controls Work

Never celebrate a high biological score before trying to break it:
- **Frequency & Rank Matching (Exp 1):** Match every same-pathway pair $(g_i, g_j)$ against a non-pathway pair $(g_i, g_k)$ where $g_k$ has nearly identical expression frequency and rank as $g_j$.
- **OLS Residualization (Exp 3):** Before testing whether `GAPDH`'s hidden vector encodes T-cell vs. B-cell identity, regress out `[rank, rank², token_pos]` from $h_l(\text{GAPDH}, c)$ and probe the residual!
- **Decoy Knowledge-Graph Control (Exp 5):** Compare `true_kg` vs. `no_kg` vs. `decoy_kg` (an unrelated gene's real STRING interactome). Measuring both KL divergence (`4.40`) and **literal partner copying rate** (`0.33%`) separates dumb string-copying from genuine semantic conditioning.
- **Rank Reversal (Exp 5 / H6):** Reversing gene order collapsed cell-type F1 from `0.939` to `0.154`, proving the model relies on expression rank rather than bag-of-genes presence.

---

## 7. Script Map & Likely Reviewer Questions

- `scripts/audit_architecture.py` — Meta-device architecture & tokenizer audit (CPU)
- `src/data/build_eval_dataset.py` — PBMC 3k curation, Reactome/Hallmark/GO/STRING parsing, gene-disjoint splits (CPU)
- `scripts/run_all_gpu_experiments.py` — Single-session A100 runner for Stages A–E (GPU)
- `scripts/analyze_exp1_geometry.py`, `analyze_exp2_probing.py`, `analyze_exp3_context.py`, `analyze_exp4_5_causal_kg.py` — All statistical tests, CIs, and FDR corrections (CPU)
- `scripts/make_all_figures.py` — Reproduces Figures 1–6 in SVG and PNG (CPU)

**Questions a NeurIPS/ICLR reviewer will ask (and how to answer them honestly):**
1. *"Isn't PBMC 3k in CellGemma's pretraining data?"* — Yes, almost certainly; we explicitly scope PBMC cell-type probing to metadata-free internal separability, not unseen-donor generalization.
2. *"Could WikiCrow explain static `embed_tokens` beating co-expression?"* — Yes, 10% of Stage 1 CPT was WikiCrow text; separating WikiCrow from scRNA-seq requires an ablation checkpoint trained without WikiCrow.
3. *"What if the 42 PLE layers are redundant when ablated one at a time?"* — Valid critique; our result strictly proves minimal *single-layer* PLE sensitivity (`17.4×` below attention) and motivates simultaneous multi-layer PLE ablation as immediate follow-up work.
