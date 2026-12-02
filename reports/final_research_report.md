---
qualia: writeup
---

# From Language to Life: Architectural Bottlenecks, Depth Specialization, and In-Context Conditioning in CellGemma

## Abstract

Google DeepMind's CellGemma (`google/cellgemma-e4b`, Apache 2.0, revision `6212145e0131d3744171739ea5232afc6aaa7c76`) is the first broad-coverage autoregressive biological foundation model reported to surpass population-mean baselines across 32 perturbation evaluation settings. Because CellGemma combines 19,881 randomly initialized single-gene tokens, a 42-layer Gemma 4 E4B backbone, empirical mean-shift priors, and in-context STRING protein-protein interaction (PPI) triples, behavioral accuracy alone cannot establish whether its competence reflects internalized biological representations or statistical shortcuts. We conduct an end-to-end mechanistic interpretability study of CellGemma on a single NVIDIA A100-SXM4-80GB GPU (24.53 minutes total GPU time, ~$1.16 estimated compute cost) [[claim:C-bcec43e5400b:GPU run table]] paired with controlled CPU statistical evaluation across 240 balanced healthy human PBMC cells, 4,160 expressed genes under strict gene-disjoint splits, and 19 benign genetic knockdown targets [[claim:C-78328e941c04:dataset summary]]. Four mechanistic findings emerge:

1. **Architectural Bottlenecks:** CellGemma concentrates 39.3% of its 7.73B parameters (3.035B) in Per-Layer Embeddings (PLEs), omits `k_proj`/`v_proj` in its top 18 KV-shared layers (L24–L41), and interleaves `'▁'` space tokens between gene symbols so that each 512-token sliding window spans only ~256 genes [[claim:C-9716b2dc3bcc:architecture audit]] [[claim:C-a9119444c811:architectural finding]].
2. **Parametric Gene Function vs. Late Cell Identity:** Under strict gene-disjoint splits on 16 MSigDB Hallmarks, CellGemma's randomly initialized static `embed_tokens` (AUROC `0.8159 ± 0.0044`, PBMC rank confound $$R^2 = 0.017$$) and early layers (`L00` AUROC `0.8347`) substantially outperform empirical PBMC co-expression PCA (`0.7039`), then decay monotonically across the L23/24 KV-sharing boundary (`L29` `0.6214`) [[claim:C-c98156c214e1:Exp 2 table]] [[claim:C-1bd486069b2a:Exp 2 finding]]. Conversely, metadata-free 6-class PBMC cell-type decoding peaks in late layers (`L29` Macro F1 `0.9386`), with a sharp `+0.432` jump in last-token decoding at Layer 5 (the first full-attention layer) [[claim:C-c98156c214e1:Exp 2 table]]. Individual shared genes retain strong cell-type context after regressing out expression rank and token position (single-gene balanced accuracy `0.679` at `L08` vs. `0.167` chance), while Layers 24–41 collapse into a high-anisotropy cone (between-gene cosine `0.997–1.000`) [[claim:C-f673ca25d73c:Exp 3 table]] [[claim:C-c39d3a727c79:Exp 3 finding]].
3. **Causal Dominance of Full-Attention Layers over PLEs:** In-distribution mean ablation across 9 layers and 3 residual sub-blocks reveals an **18.7× larger** biological gene-vocabulary KL shift from full-attention layers than sliding-window layers (`2.0205` vs. `0.1078`, FDR $$q = 0.0008$$, peaking at KV-boundary Layer 23) and a **17.4× larger** shift from attention than single-layer PLE ablation (`1.1704` vs. `0.0671`, $$q = 5.7 \times 10^{-12}$$) [[claim:C-5341cae135e3:Exp 4 table]] [[claim:C-fb775a6dc5fa:Exp 4 finding]].
4. **Semantic In-Context STRING Conditioning Without Verbatim Copying:** Removing STRING triples at inference time shifts predicted residual differentially expressed genes (DEGs) strongly (`no_kg` $$D_{\text{KL}}^{\text{gene}} = 2.96$$, generated Jaccard `0.20`), and substituting an unrelated gene's interactome (`decoy_kg`) shifts predictions significantly further (`4.40`, Jaccard `0.16`, $$p = 0.00013$$ vs. `no_kg`), yet literal partner-name copying remains at baseline (`0.33%` for both true and decoy partners) [[claim:C-79ee962523a7:Exp 5 table]] [[claim:C-7de17bcf479d:Exp 5 finding]].

Limitations include single-donor PBMC evaluation with probable pretraining overlap, inability to separate WikiCrow text from scRNA-seq in static embeddings, single-layer (rather than simultaneous 42-layer) PLE ablation, and single-step logit causal evaluation (`N = 12`).

---

## 1. Introduction

Single-cell foundation models aim to learn generalizable representations of cellular state and transcriptional perturbation responses from tens to hundreds of millions of single-cell RNA sequencing (scRNA-seq) profiles. Yet systematic skeptical benchmarks in 2025 demonstrated that earlier foundation models—including Geneformer, scGPT, scFoundation, UCE, and scBERT—frequently underperformed highly variable gene (HVG) PCA on zero-shot clustering (Kedzierska et al., 2025) and failed to surpass simple linear or population-mean baselines on genetic perturbation prediction (Ahlmann-Eltze et al., 2025).

Released on December 1, 2026, Google DeepMind's **CellGemma** (`google/cellgemma-e4b`) addresses this impasse by casting perturbation prediction as two-stage autoregressive **residual differential expression modeling** over 19,881 dedicated single-gene tokens, recovering 48.9% of achievable biological Pearson $$\Delta$$ signal across 32 held-out settings compared to 32.7% for the population mean-shift baseline and 30.8% for TxPert (Wang et al., 2026). However, CellGemma's pipeline blends four distinct information sources: (i) learned parameters over 19,881 randomly initialized gene tokens and 42 Transformer layers, (ii) rank-ordered baseline control and mean-shift cell sentences, (iii) external STRING protein-protein interaction (PPI) triples injected into genetic and cytokine prompts, and (iv) a dataset-specific MLP `ExpressionDecoder`.

This study asks: **Does CellGemma internally learn biologically meaningful, causally utilized representations in its parameters, or does its performance primarily reflect gene co-occurrence, expression-rank heuristics, and in-context reading of supplied priors?** We answer this question through a pre-registered, confound-controlled mechanistic audit integrating architecture inspection, gene-disjoint representation geometry and probing, rank-residualized contextual analysis, causal sub-block ablations, and test-time STRING knowledge-graph interventions.

---

## 2. Background and Related Work

Recent mechanistic interpretability studies on earlier scFMs (Geneformer, scGPT, scFoundation, and C2S-Scale) highlight three critical methodological requirements that directly govern our experimental design:

- **Gene-Disjoint Generalization vs. Row-Split Memorization:** Hu et al. (`interpreTFM`, Nov 2026) reported in prior literature that evaluating sparse autoencoders (SAEs) on token-row splits allows randomly re-initialized models to match trained models, while held-out-gene SAE concept F1 falls sharply, whereas regularized linear probes recover unseen-gene biological concepts above co-expression and chance. We therefore enforce strict **gene-disjoint splits** and prioritize regularized linear probes with shuffled-label selectivity controls (Hewitt & Liang, 2019; Belinkov, 2022).
- **Co-Expression and Frequency Confounds:** Kendiukhov (Feb–Mar 2026, arXiv:2602.17532, 2603.02952, 2603.11940) reported that attention in Geneformer and scGPT largely reflects statistical co-expression and gene-level frequency baselines, while single-head ablations often yield negligible effects due to circuit redundancy. We therefore match all geometric controls on expression frequency and rank, include empirical PBMC co-expression PCA baselines, and ablate **architectural sub-blocks** (Attention, MLP, PLE) rather than cherry-picked single heads.
- **In-Distribution Causal Interventions:** Zhang & Nanda (2024, ICLR) demonstrated that zero ablation can produce out-of-distribution artifacts compared to mean/resample ablation. We compare both **in-distribution mean ablation** and **zero ablation** alongside norm-matched random noise and syntax-token specificity controls.

CellGemma's own technical report (Wang et al., 2026, Appendix A.3.2) reported behavioral output ablations for residual conditioning, retraining without STRING KG triples, and asymmetric decoder loss, but performed no internal representation, probing, or causal sub-block interpretability analysis.

---

## 3. CellGemma Architecture Audit

Programmatic meta-device inspection of `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `transformers==5.25.0`, SHA `6212145e0131d3744171739ea5232afc6aaa7c76`) and `modeling_gemma4.py` established three structural features that directly govern internal computation [[claim:C-9716b2dc3bcc:architecture audit]] [[claim:C-a9119444c811:architectural finding]]:

| Architectural Component | Module Path | Dimensions / Structure | Parameters | Share |
|---|---|---|---:|---:|
| Main Token Embeddings (tied `lm_head`) | `model.embed_tokens.weight` | `[282240, 2560]` | 722,534,400 | 9.35% |
| Per-Layer Embeddings (PLE) | `model.embed_tokens_per_layer.weight` | `[282240, 42, 256]` | 3,034,644,480 | 39.26% |
| 42-Layer Transformer Backbone | `model.layers[0..41]` + projections/norms | `d=2560`, `d_mlp=10240`, 8 Q / 2 KV heads | 3,973,352,448 | 51.40% |
| **Total Stage 1 Model** | `Gemma4ForCausalLM` | 665 safetensor tensors (BF16: 14.40 GB) | **7,730,531,328** | **100.0%** |
| Stage 2 `ExpressionDecoder` (13 bundled) | `decoders/<dataset>/model.safetensors` | `BN(13) -> 3×Linear(32, ReLU) -> Linear(1)` | 2,699 | <0.001% |

Table: Verified parameter and module inventory of `google/cellgemma-e4b`. [live] [[claim:C-9716b2dc3bcc]]

1. **Three Residual Writers per Layer:** Each `Gemma4TextDecoderLayer` updates the residual stream sequentially through (i) `post_attention_layernorm` (self-attention), (ii) `post_feedforward_layernorm` (GeGLU MLP), and (iii) `post_per_layer_input_norm` (gated 256-dim Per-Layer Embedding injection), followed by a scalar multiplier `layer_scalar`.
2. **KV-Cache Sharing Across Top 18 Layers:** Verified from `model.safetensors.index.json`, only Layers `0–23` possess `k_proj` and `v_proj` weights. Layers `24–41` compute fresh queries (`q_proj`) over shared KV states cached from Layers `0–23`.
3. **Interleaved Space Tokenization & 256-Gene Sliding-Window Span:** The 19,881 added HGNC protein-coding gene tokens (`IDs 262,144–282,024`, followed by 215 `<unused_extra_*>` alignment tokens) lack a leading SentencePiece space `▁`. Space-separated cell sentences therefore tokenize as alternating `(GENE, '▁')` pairs, meaning a 512-token sliding window in the 35 local layers covers only **~256 genes**. Long-range integration across a 1,000-gene `Source:`, `Mean Global prediction:`, and perturbation metadata must route through the **7 global full-attention layers** (`5, 11, 17, 23, 29, 35, 41`; `head_dim = 512`, proportional RoPE).

---

## 4. Pre-Registered Hypotheses

Before executing any GPU forward pass, six falsifiable hypotheses were locked in `HYPOTHESES.md`:
- **H1 (Gene Geometry):** CellGemma static/contextual gene representations cluster biological pathways (MSigDB Hallmark, Reactome, GO BP) beyond frequency/rank-matched random pairs and empirical PBMC co-expression PCA.
- **H2 (Layer Specialization):** Biological decodability varies systematically across depth and across the L23/24 KV-sharing boundary.
- **H3 (Context-Dependent Gene Representations):** Identical gene tokens shift across healthy PBMC cell types in a cell-type-coherent manner after removing metadata and regressing out expression rank and token position.
- **H4 (Functional Causal Dependence):** Full-attention vs. sliding-window layers and Attention vs. MLP vs. PLE sub-blocks exhibit differentiated causal effects on next-DEG gene-vocab logits beyond nonspecific syntax damage.
- **H5 (External STRING KG Dependence):** Removing or swapping STRING PPI triples at test time causally shifts predicted DEGs; we distinguish semantic steering from verbatim partner-name copying.
- **H6 (Shortcut & Confound Robustness):** Evaluate sensitivity to rank-order reversal/shuffling (explicitly labeled out-of-distribution), sequence truncation (`K=250` vs. `500`), and pooling method.

---

## 5. Methodology

### Datasets, Annotations, and Leakage Controls
All evaluation datasets and annotations were constructed on free CPU (`src/data/build_eval_dataset.py`, [[claim:C-78328e941c04:dataset summary table]]):
- **Healthy Human PBMC 3k Panel:** From `scanpy.datasets.pbmc3k_processed()` (full raw transcriptome `adata.raw`, 11,046 genes aligned to CellGemma's 19,881 vocabulary, `0` exact duplicate cells), we stratified **240 balanced healthy cells** (`40` per class across 6 major immune cell types: CD4 T, CD14+ Monocytes, B, CD8 T, NK, FCGR3A+ Monocytes; split `144 train / 48 val / 48 test`; max pairwise cosine `0.7551`). Prompts used strictly metadata-free `Source: <top-500 ranked genes>` formatting.
- **Independent Biological Annotations & Gene-Disjoint Splits:** Parsed official Reactome (`2026-10-19`, 1,194 pathways, CC0 1.0), MSigDB Hallmarks (`2020`, 50 pathways), and GO Biological Process (`2023`, 1,681 terms), strictly independent of `kg_sentences.json` (19,043 STRING-annotated genes). All 19,881 CellGemma genes were partitioned **60/20/20 (`11,928 / 3,976 / 3,977`) with asserted zero gene overlap** across train, validation, and test splits.
- **Benign Genetic Knockdown KG Panel:** 19 canonical human genes (`MYC`, `TP53`, `CDK4`, `E2F1`, `RPL5`, `RPS6`, `HSP90AA1`, `STAT3`, `BCL2L1`, `MAPK1`, `MTOR`, `HDAC1`, `EP300`, `BRCA1`, `ATM`, `MDM2`, `CCND1`, `NPM1`, `GAPDH`/`ACTB`) paired with `true_kg`, `no_kg`, `shuffled_kg`, and a zero-partner-overlap `decoy_kg`.

### Representation Extraction, Probing, and Causal Interventions
- **Non-Perturbing Extraction:** Forward hooks on `model.model.layers[l]` captured exact gene-token positions (strictly excluding `'▁'` spaces) across 14 layers `[0, 3, 5, 8, 11, 14, 17, 20, 23, 24, 29, 35, 38, 41]`.
- **Exp 1 (Geometry):** Frequency- and rank-matched same-pathway vs. control pairs across `2,396` genes expressed in $$\ge 10$$ PBMC cells; 1,000-resample gene-clustered bootstrap 95% CIs, Wilcoxon tests with Benjamini–Hochberg FDR, k-NN precision@10, and Linear CKA (Kornblith et al., 2019).
- **Exp 2 (Layer-Wise Probing):** Multi-seed (`42, 137, 2026`) L2-regularized closed-form linear probes (regularization tuned on validation) on `4,160` expressed genes (`2,491 train / 834 val / 835 held-out test`) across 16 MSigDB Hallmarks with shuffled-label selectivity, secondary MLP probes, and expression-rank confound Ridge $$R^2$$.
- **Exp 3 (Contextual Analysis):** Across 40 shared multi-cell-type genes (`8,381` occurrences), computed within- vs. between-cell-type cosine gaps (raw, rank-matched `|Δrank| ≤ 30`, and OLS-residualized on `[rank, rank², token_pos]`) plus 3-fold CV single-gene cell-type balanced accuracy (`RidgeClassifier`).
- **Exp 4 (Causal Sub-Block Ablations):** On `N = 12` benign prompts (`6 k562` genetic + `6 tahoe` drug, teacher-forced at `+` so next-token logits sit directly on the 19,881 gene vocabulary), ablated `post_attention_layernorm`, `post_feedforward_layernorm`, and `post_per_layer_input_norm` across 9 architectural layers (`2, 5, 14, 17, 23, 24, 29, 38, 41`) using both in-distribution mean ablation (calibrated on 6 held-out prompts) and zero ablation, plus norm-matched Gaussian noise controls on layers `[5, 23, 38]`. Measured biological gene-vocab $$D_{\text{KL}}^{\text{gene}}$$ vs. syntax-token $$D_{\text{KL}}^{\text{syntax}}$$ (`+`, `-`, `▁+`, `▁-`, `<turn|>`, `<eos>`, `▁`).

---

## 6. Experimental Setup and Validity Gates

All GPU experiments executed in a single consolidated session on **1× NVIDIA A100-SXM4-80GB** (`a100x1-4c32g`, `$2.84/hr` on-demand, CUDA 12.8, PyTorch 2.11.0+cu128, BF16) with model weights loaded once (`120.11s`, peak VRAM `20.938 GB`, total GPU wall time `1,472.02s = 24.53 min`, estimated cost `~$1.16` out of `$54.00` available credits) [[claim:C-bcec43e5400b:GPU run table]]. The GPU shut down automatically after completion; all downstream statistical analyses and plotting ran on free CPU.

- **Phase 3 Smoke & Hook Invariance Gate (PASSED):** On the 4,128-token official Tahoe Panobinostat prompt, read-only forward hooks across 8 layers produced **exact bit-level logit identity** (`exact_bit_equal = True`, `max_abs_logit_diff = 0.0`) [[claim:C-bcec43e5400b:GPU run table]].
- **Phase 4 Official Reproduction Gate (PASSED):** Reproduced Tahoe Panobinostat (`0.5 uM`, `+32/-32` DEGs: `+H3-3B`, `+H1-0`, `+HSP90AA1`, `-MDM2`, `-SERPINE1`), K562 MYC knockdown (`+32/-32`: erythroid markers `+BLVRB`, `+HBZ`, `+HBG2`, ribosome biogenesis `-RRP9`, `-ABCE1`, `-NOLC1`), and K562 TP53 knockdown (`+32/-32`), all passing `ExpressionDecoder` non-negativity (`min_expr = 0.0`) [[claim:C-bcec43e5400b:GPU run table]]. Diagnostic note: under `max_new_tokens = 128`, reconstructed continuous LFC top-10 rankings in `k562` were dominated by the dataset-wide `mean_delta_global` skip connection rather than the ~64 generated residual DEGs.

---

## 7. Results

### 7.1 Gene Representation Geometry (Exp 1 — H1 Supported with PLE Qualification)

On frequency- and rank-matched MSigDB Hallmark pairs (`2,396` expressed genes), CellGemma's randomly initialized static `embed_tokens` achieved **AUROC `0.6203`** (`Δcos = +0.0111`, 95% CI `[+0.0090, +0.0121]`, `kNN@10 = 0.3089`), substantially outperforming empirical PBMC co-expression PCA-64 (`AUROC = 0.5507`, `kNN@10 = 0.2060`), random Gaussian embeddings (`0.5007`), and shuffled labels (`0.4911`) [[claim:C-0dcdb6b12a8e:Exp 1 table]] [[claim:C-18da7f89766f:Exp 1 finding]]. Best contextualized representations (`L00`, `AUROC = 0.6075`, `kNN@10 = 0.3087`) closely tracked static embeddings, whereas Per-Layer Embeddings encoded weak pathway geometry (`best L05 AUROC = 0.5388`, `kNN@10 = 0.1721`) [[claim:C-0dcdb6b12a8e:Exp 1 table]]. Layer-to-layer Linear CKA revealed a sharp representational reorganization across the Layer 23/24 KV-sharing boundary, with Layers 29–41 forming a tightly coupled late block (pairwise CKA `0.74–0.92`, vs. `0.20–0.40` against Layer 0).

[[figure:C-acbe0a7a6902]]

Figure: (A) Frequency- and rank-matched MSigDB Hallmark pair AUROC across CellGemma representations and baselines (`N = 2,396` expressed genes). (B) 14×14 layer-to-layer Linear CKA matrix showing the abrupt representational transition at the Layer 23/24 KV-sharing boundary (red dashed line).

[[figure:C-afce661462aa]]

Figure: Cosine-metric UMAP of CellGemma's static `embed_tokens` (`N = 2,396` expressed PBMC genes), illustrating coherent spatial clustering of Interferon Gamma Response, Allograft Rejection, Oxidative Phosphorylation, and Myc Targets V1.

### 7.2 Layer-Wise Biological Probing & Depth Specialization (Exp 2 — H2 Strongly Supported)

| Representation / Layer | Gene-Disjoint Hallmark AUROC (mean ± SD) | Shuffled Control AUROC | Selectivity ($\Delta$AUROC) | PBMC Rank Confound $R^2$ |
|---|---:|---:|---:|---:|
| Freq + Rank Baseline | 0.5858 ± 0.0007 | 0.4884 | +0.0975 | 0.9973 |
| PBMC Co-expression PCA-64 | 0.7039 ± 0.0031 | 0.4886 | +0.2153 | 0.5211 |
| Static `embed_tokens` | **0.8159 ± 0.0044** | 0.4975 | **+0.3184** | **0.0172** |
| Contextual Hidden `L00` (Peak) | **0.8347 ± 0.0050** | 0.4921 | **+0.3426** | 0.7166 |
| Contextual Hidden `L11` (Full-Attn) | 0.8119 ± 0.0027 | 0.4996 | +0.3123 | 0.9894 |
| Contextual Hidden `L23` (KV Boundary) | 0.7266 ± 0.0034 | 0.5158 | +0.2108 | 0.8891 |
| Contextual Hidden `L29` (KV-Shared) | 0.6214 ± 0.0147 | 0.5098 | +0.1116 | 0.9915 |
| Per-Layer Embedding `L35` (Best PLE) | 0.7546 ± 0.0031 | 0.5088 | +0.2459 | 0.3103 |

Table: Gene-disjoint MSigDB Hallmark probing (`N = 4,160` genes: `2,491 train / 834 val / 835 test`, 3 seeds) and expression-rank confound diagnostics. [live] [[claim:C-c98156c214e1]]

Exp 2 reveals a striking **functional inversion across depth** [[claim:C-c98156c214e1:Exp 2 table]] [[claim:C-1bd486069b2a:Exp 2 finding]]:
- **Gene-level biological function** peaks in static embeddings (`0.8159`, with near-zero PBMC rank confounding $$R^2 = 0.0172$$) and earliest layers (`L00 = 0.8347`, `L03 = 0.8321`), outperforming PBMC co-expression PCA (`0.7039`) by `+0.131` AUROC and secondary MLP probes (`contextual_L0 = 0.7769`, `static = 0.6924`). Across depth, gene-function AUROC decays monotonically into the KV-shared regime (`L29 = 0.6214`, `L41 = 0.6461`), where late Per-Layer Embeddings (`L35 PLE = 0.7546`) actually surpass the contextualized residual stream (`L35 = 0.6700`).
- **Cell-level immune identity** (metadata-free 6-class PBMC classification, `48` held-out test cells) shows the opposite trajectory: `all_gene_mean` rises from `0.8491` at `L00` to **`0.9386` Macro F1** (`BalAcc = 0.9375`, selectivity `+0.7537`) at `L29`. Most revealingly, `last_token` decoding jumps **+0.432 in a single layer** from `L03` (`0.4039`) to `L05` (`0.8362`)—the exact first full-attention layer able to attend past the 256-gene sliding-window horizon to the top-expressed marker genes!

[[figure:C-1ba0ab072b9d]]

Figure: (A) Gene-disjoint MSigDB Hallmark AUROC across 14 layers showing early-layer peak (`L00 = 0.835`) and decay across the L23/24 KV-sharing boundary, while late PLEs retain gene-identity signal. (B) Metadata-free 6-class PBMC cell-type Macro F1 across pooling methods, highlighting the `+0.43` last-token jump at Layer 5 (first full-attention layer).

### 7.3 Contextual Gene Representations and Late-Layer Anisotropy (Exp 3 — H3 Supported)

Across 40 shared multi-cell-type genes (`8,381` occurrences in metadata-free PBMC prompts), a single gene's contextualized vector $$h_l(g, c)$$ predicts its host cell's 6-class immune type far above `0.167` chance: raw balanced accuracy rises from `0.591` (`L00`) to `0.816` (`L35`) [[claim:C-f673ca25d73c:Exp 3 table]] [[claim:C-c39d3a727c79:Exp 3 finding]]. Crucially, after OLS-residualizing out `[expr_rank, expr_rank², token_pos]`, single-gene balanced accuracy remains **`0.679` at Layer 8** and `0.670` at Layers 23 and 29 (`Δ_ctx,resid = +0.3711`, 95% CI `[+0.3266, +0.4170]`, FDR $$q < 10^{-10}$$), proving genuine contextualization beyond position or rank. Simultaneously, Layers 24–41 undergo severe **anisotropy collapse**: mean between-gene centroid cosine similarity climbs from `0.561` (`L00`) to `0.997–1.000` (`L29–L41`), explaining why raw cosine gaps shrink to `+0.0003` while centered linear directions retain strong cell-type separability.

[[figure:C-77c19a24d319]]

Figure: (A) Mean single-gene 6-class PBMC cell-type balanced accuracy across 40 shared genes before and after regressing out expression rank and token position. (B) Within-gene vs. between-gene cosine similarity revealing late-layer KV-shared anisotropy collapse (`cos ≥ 0.997`).

### 7.4 Causal Sub-Block Ablations (Exp 4 — H4 Supported with Architectural Specificity)

In-distribution mean ablation across 9 layers × 3 residual sub-blocks × 12 perturbation prompts (`756` total causal measurements) demonstrates sharp causal specialization [[claim:C-5341cae135e3:Exp 4 table]] [[claim:C-fb775a6dc5fa:Exp 4 finding]]:
- **Full-Attention vs. Sliding-Window (18.7× Asymmetry):** Mean-ablating a single full-attention layer (`5, 17, 23, 29, 41`) produces $$D_{\text{KL}}^{\text{gene}} = 2.0205$$ (top-20 DEG Jaccard `0.5035`, peaking at KV-boundary Layer 23), whereas sliding-window attention (`2, 14, 24, 38`) produces only `0.1078` (Jaccard `0.8260`; paired Wilcoxon $$p = 0.00049$$, FDR $$q = 0.00081$$).
- **Attention vs. MLP vs. PLE (17.4× Dissociation):** Averaged across all 9 layers, mean-ablating Attention (`KL_gene = 1.1704`, 95% CI `[0.68, 1.77]`) and MLP (`0.6037`, `[0.33, 0.91]`) far exceed single-layer PLE ablation (`0.0671`, `[0.046, 0.090]`; Attn vs. PLE $$q = 5.7 \times 10^{-12}$$, MLP vs. PLE $$q = 1.1 \times 10^{-15}$$). Moreover, Attention ablation shifts biological gene logits **3.3× more** than syntax/sign tokens (`1.1704` vs. `0.3515`), whereas PLE ablation shows no biological specificity (`0.0671` vs. `0.0805`).
- **KV-Producing vs. KV-Shared Shift:** In KV-producing Layers `0–23`, Attention dominates MLP (`1.4933` vs. `0.4925`, 3.0×); in KV-shared Layers `24–41`, MLP matches Attention (`0.7427` vs. `0.7667`).
- **Ablation Method Sensitivity:** In-distribution mean ablation produced significantly larger biological KL shifts than zero ablation (`0.6137` vs. `0.4125`, FDR $$q = 0.0037$$), validating Zhang & Nanda's (2024) warning that ablation choice materially affects localization magnitudes.

[[figure:C-d356eaffb067]]

Figure: (A) Layer-wise mean ablation $$D_{\text{KL}}^{\text{gene}}$$ across Attention, MLP, and PLE sub-blocks (95% bootstrap CIs, `N = 12` prompts), showing sharp causal spikes at full-attention layers L05, L23 (KV boundary), and L29. (B) Aggregate biological gene-vocab KL vs. syntax-token KL across architectural regimes.

### 7.5 External STRING KG Conditioning & Shortcut Controls (Exp 5 — H5 & H6 Supported)

| KG Condition (`N = 19` K562 Targets) | Gene-Vocab KL vs. True KG (95% CI) | Generated DEG Jaccard (95% CI) | True-Partner Copy Rate | Decoy-Partner Copy Rate | Target Self-Pred Rate |
|---|---:|---:|---:|---:|---:|
| `true_kg` (reference) | 0.0000 | 1.0000 | 0.0033 | 0.0066 | 0.2105 |
| `no_kg` (gene symbol only) | 2.9603 [2.03, 4.08] | 0.1993 [0.14, 0.28] | 0.0066 | 0.0033 | 0.0526 |
| `shuffled_kg` (random partners) | 4.4407 [3.12, 5.91] | 0.1930 [0.14, 0.25] | 0.0099 | 0.0049 | 0.2632 |
| `decoy_kg` (unrelated interactome) | **4.3959 [3.61, 5.35]** | **0.1558 [0.10, 0.22]** | 0.0049 | **0.0033** | 0.2632 |

Table: Test-time STRING knowledge-graph ablation across 19 benign K562 knockdown targets. [live] [[claim:C-79ee962523a7]]

- **H5 (Semantic Non-Copying KG Steering):** Stripping STRING triples (`no_kg`) shifts 80% of generated DEGs (`Jaccard = 0.1993`, `KL = 2.9603`), and replacing them with an unrelated real gene's interactome (`decoy_kg`) increases divergence significantly further (`KL = 4.3959`, `p = 0.000126` vs. `no_kg`, `Jaccard = 0.1558`) [[claim:C-79ee962523a7:Exp 5 table]] [[claim:C-7de17bcf479d:Exp 5 finding]]. Crucially, literal copying of decoy partners into predicted DEGs does **not** increase (`0.33%` under `decoy_kg` vs. `0.66%` under `true_kg`, $$p = 0.258$$). CellGemma therefore reads STRING triples as a **semantic functional conditioning cue** rather than performing verbatim name copying.
- **H6 (Rank-Order Dependence & Length Robustness):** Zero-shot transfer of `canonical_500` PBMC cell-type probes to `canonical_250` (half sequence length) preserves **100% of late-layer accuracy** (`L29 Macro F1 = 0.9386`), whereas randomly shuffling the exact same 500 genes (`shuffled_500_ood`) drops F1 to `0.678–0.768`, and reversing rank order (`reversed_500_ood`, OOD diagnostic) collapses F1 to near chance (`0.085–0.192`) [[claim:C-8d862aa7bb23:H6 figure]] [[claim:C-c98156c214e1:Exp 2 table]]. CellGemma relies heavily on descending expression-rank order rather than bag-of-genes presence alone.

[[figure:C-8d862aa7bb23]]

Figure: (A) Test-time STRING KG ablation (`N = 19` K562 knockdown targets) showing large output divergence under `no_kg`, `shuffled_kg`, and `decoy_kg` despite baseline (`≤ 0.99%`) literal partner copying. (B) Zero-shot PBMC cell-type transfer under truncation (`canonical_250`), shuffling, and rank reversal (`OOD`).

---

## 8. Mechanistic Interpretation

Taken together, Experiments 1–5 support a coherent three-stage mechanistic model of how CellGemma computes cellular responses:
1. **Parametric Gene-Function Encoding at the Input (`embed_tokens` + Early Layers L0–L11):** Despite random initialization, CellGemma's 19,881 gene tokens acquire strong functional pathway geometry (`0.8159` gene-disjoint Hallmark AUROC, rank $$R^2 = 0.017$$), outperforming PBMC co-expression PCA (`0.7039`). However, because Stage 1 CPT included 10% WikiCrow text, this parametric knowledge likely blends multi-tissue transcriptomic co-occurrence with literature-derived functional priors.
2. **Global Full-Attention Routing Across the 256-Gene Window Bottleneck (L5, L11, L17, L23):** Interleaved `'▁'` tokenization restricts all 35 sliding-window layers to ~256 genes. Consequently, global integration of top-expressed cell-type markers (`+0.43` last-token jump at `L05`) and cross-section perturbation/STRING conditioning (`KL = 2.02` vs. `0.11`, peaking at KV-boundary `L23`) is causally concentrated in the 7 full-attention layers.
3. **KV-Shared Cell-State Refinement & Semantic KG Steering (L24–L41):** Past Layer 23, KV projections freeze (`shared_kv_states`), the residual stream shifts from gene-identity space into a high-anisotropy cell-state/generation cone (`cos ≥ 0.997`), MLPs match attention in causal importance (`0.74` vs. `0.77`), and STRING triples act as semantic cues steering downstream effector DEGs without literal partner copying. Meanwhile, single-layer PLE injections (`39.3%` of model parameters) exhibit weak pathway geometry and `17.4×` smaller single-layer causal impact, acting primarily as a distributed late-layer gene-identity anchor (`L35 PLE = 0.755` vs. residual `0.670`).

---

## 9. Discussion & Comparison with Prior Work

Our results bridge the apparent contradiction between skeptical scFM benchmarks (Ahlmann-Eltze et al., 2025; Kedzierska et al., 2025; Kendiukhov, 2026) and CellGemma's benchmark gains (Wang et al., 2026). Consistent with Hu et al. (`interpreTFM`, 2026), we find that **regularized linear probes on gene-disjoint splits** uncover genuine distributed biological representations well beyond local co-expression (`0.816–0.835` vs. `0.704`). Yet consistent with skeptical analyses, we also show that (i) CellGemma's perturbation predictions depend heavily on in-context STRING conditioning at test time (shifting 80–84% of predicted DEGs when removed or swapped), (ii) short-horizon continuous reconstructions are dominated by the empirical `mean_delta_global` skip connection, and (iii) internal cell-state representations collapse under out-of-distribution rank reversal.

---

## 10. Limitations

All major caveats identified in our adversarial internal peer review (`reports/internal_peer_review.md` and `LIMITATIONS.md`) bound our conclusions:
1. **Single-donor PBMC 3k & probable pretraining overlap:** Cell-type probing (`0.939` F1) establishes metadata-free internal separability, not unseen-donor generalization.
2. **WikiCrow pretraining confound:** Frozen-checkpoint probing cannot separate scRNA-seq pretraining from the 10% WikiCrow text mixture inside static `embed_tokens`.
3. **Single-step causal scope (`N = 12`):** Exp 4 measures single-step `+GENE` logit divergence, not full 8,192-token Pearson $$\Delta$$ rollouts.
4. **Single-layer PLE ablation:** Multi-layer simultaneous PLE ablation was not tested; cross-layer redundancy across 42 PLE blocks remains possible.
5. **No base Gemma 4 E4B control checkpoint:** Isolating CPT vs. SFT contributions requires comparing against `google/gemma-4-E4B-it`.

---

## 11. Ethics and Responsible Research

All experiments used publicly licensed, de-identified healthy reference single-cell data (10x Genomics PBMC 3k, CC BY 4.0), official Apache 2.0 CellGemma bundled controls, and canonical non-sensitive human biology genes. No clinical patient data, pathogenic targets, or actionable biological intervention designs were generated or evaluated.

---

## 12. Conclusion

CellGemma is neither a pure black-box "emergent biologist" nor a pure statistical lookup table. Its parameters encode substantial gene-level biological structure in static and early-layer gene tokens (`0.816–0.835` gene-disjoint Hallmark AUROC, independent of PBMC rank) [[claim:C-1bd486069b2a:Exp 2 finding]] and rank-controlled contextual cell-type representations (`0.679` single-gene balanced accuracy) [[claim:C-c39d3a727c79:Exp 3 finding]], while causally routing cross-section perturbation computation through its 7 global full-attention layers (`18.7×` over sliding windows) [[claim:C-fb775a6dc5fa:Exp 4 finding]] and using in-context STRING triples as semantic steering cues (`KL = 4.40`, `0.33%` literal copying) [[claim:C-7de17bcf479d:Exp 5 finding]].

---

## Appendices

- **Appendix A (Configurations):** `configs/{smoke_test, baseline, representation, probing, causal_ablation, robustness}.yaml`
- **Appendix B (Verified Evidence Registry):** Knowledge tables `C-9716b2dc3bcc` (architecture), `C-78328e941c04` (dataset), `C-bcec43e5400b` (GPU run), `C-0dcdb6b12a8e` (Exp 1), `C-c98156c214e1` (Exp 2), `C-f673ca25d73c` (Exp 3), `C-5341cae135e3` (Exp 4), `C-79ee962523a7` (Exp 5).
- **Appendix C (Budget Accounting):** `$1.16` estimated GPU cost (`24.53 min` on `a100x1-4c32g` at `$2.84/hr`); `~$52.84` remaining of `$54.00` credits (see `BUDGET.md`).
- **Appendix D (Reproduction & Learning Guides):** See `reports/reproduction_guide.md` and `reports/learning_guide.md`.
