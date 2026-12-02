# One-Page Executive Research Summary

**Title:** From Language to Life: Architectural Bottlenecks, Depth Specialization, and In-Context Conditioning in CellGemma  
**Model Audited:** `google/cellgemma-e4b` (Apache 2.0, SHA `6212145e0131d3744171739ea5232afc6aaa7c76`, BF16)  
**Compute Spent:** `24.53 min` on 1× A100 80GB (`~$1.16` estimated of `$54.00` credits; all analyses/plots on free CPU)  
**Contribution Classification:** **Causally supported mechanistic finding** (pilot-scale causal `N=12–19`, single-donor healthy PBMC panel)

## Research Question
Does CellGemma's benchmark advantage over population-mean baselines stem from internally learned, causally utilized biological representations, or from gene co-occurrence, expression-rank heuristics, and in-context STRING knowledge-graph conditioning?

## Key Verified Findings

1. **Three Structural Bottlenecks in CellGemma-E4B (`C-9716b2dc3bcc`, `C-a9119444c811`):**
   - `39.3%` of all 7.73B parameters (`3.035B`) sit in Per-Layer Embeddings (`embed_tokens_per_layer`) injected via a third residual sub-block in all 42 layers.
   - Layers `24–41` (18 layers) omit `k_proj`/`v_proj` and attend over shared KV states from Layers `0–23`.
   - Interleaved `'▁'` space tokens between gene symbols halve each 512-token sliding window to ~256 genes, forcing long-range reasoning through the 7 global full-attention layers (`5, 11, 17, 23, 29, 35, 41`).
2. **Parametric Gene Function Beats Co-Expression, Then Inverts to Cell Identity Across Depth (`C-0dcdb6b12a8e`, `C-c98156c214e1`):**
   - Under strict gene-disjoint splits (`N = 4,160` genes, 16 MSigDB Hallmarks), static `embed_tokens` (`AUROC = 0.8159`, PBMC rank $$R^2 = 0.017$$) and early layers (`L00 = 0.8347`) beat empirical PBMC co-expression PCA (`0.7039`) by `+0.11–0.13` AUROC, then decay across the L23/24 KV-sharing boundary (`L29 = 0.6214`).
   - Conversely, metadata-free 6-class PBMC cell-type Macro F1 peaks at `L29` (`0.9386`), with last-token decoding jumping `+0.432` in one layer at `L05` (first full-attention layer).
3. **Rank-Controlled Contextualization & Late-Layer Anisotropy (`C-f673ca25d73c`):**
   - Single shared genes retain `0.679` 6-class balanced accuracy (`L08`, vs. `0.167` chance) even after regressing out expression rank and token position, while late KV-shared layers collapse into a high-anisotropy cone (`between-gene cos ≥ 0.997`).
4. **18.7× Causal Dominance of Full-Attention Layers over Sliding Windows & 17.4× over PLEs (`C-5341cae135e3`):**
   - Mean-ablating full-attention layers shifts biological gene-vocab logits `18.7×` more than sliding-window layers (`KL = 2.0205` vs. `0.1078`, $$q = 0.0008$$, peaking at KV-boundary `L23`), and attention ablation shifts logits `17.4×` more than single-layer PLE ablation (`1.1704` vs. `0.0671`, $$q = 5.7 \times 10^{-12}$$).
5. **Semantic In-Context STRING Conditioning Without Literal Copying (`C-79ee962523a7`):**
   - Removing (`no_kg`: `KL = 2.96`, `Jaccard = 0.20`) or swapping (`decoy_kg`: `KL = 4.40`, `Jaccard = 0.16`, $$p = 0.00013$$ vs. `no_kg`) STRING triples heavily steers predicted DEGs, yet literal partner-name copying stays at baseline (`0.33%` for both true and decoy partners).
6. **Rank-Order Sensitivity:** Truncating cell sentences from 500 to 250 genes preserves `100%` of late-layer cell-type F1 (`0.9386`), whereas reversing rank order (`OOD`) collapses F1 to `0.085–0.192`.

## Principal Caveats
Single-donor PBMC 3k likely overlaps Stage 1 pretraining; WikiCrow (10% of CPT) may contribute to static gene-embedding pathway structure; Exp 4 measured single-step `+GENE` logit shifts (`N = 12`) and single-layer (not simultaneous 42-layer) PLE ablations.
