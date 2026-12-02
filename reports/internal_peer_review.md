# Independent Internal Peer Review (`reports/internal_peer_review.md`)

**Reviewer Role:** Skeptical NeurIPS / ICLR Mechanistic Interpretability & Computational Biology Reviewer  
**Date:** 2026-12-02  
**Manuscript Audited:** *From Language to Life: Mechanistic Interpretability of CellGemma*

---

## Overall Assessment

This study provides a genuine, empirically grounded, and budget-disciplined mechanistic audit of Google DeepMind's newly released **CellGemma (`google/cellgemma-e4b`)**. Its strongest contributions are the architectural-mechanistic links tying CellGemma's Gemma 4 E4B design (interleaved `'▁'` tokenization halving sliding-window gene span to ~256 genes, 39.3% Per-Layer Embedding parameters, and 18 KV-shared top layers) directly to measured layer-wise probing transitions (`+0.43` last-token cell-type jump at Layer 5; gene-function decay across L23/24) and causal sub-block ablations (18.7× full- vs. sliding-attention causal dominance; 17.4× attention vs. PLE dominance), alongside test-time STRING KG ablation showing strong semantic steering (`KL = 4.40`) with near-zero literal partner copying (`0.33%`).

However, several methodological limitations must be stated plainly and claims narrowed accordingly before any external dissemination.

---

## Classification of Issues

### Critical Issues (Must Be Addressed or Claims Explicitly Downgraded)

1. **Single-Donor PBMC 3k Dataset & Likely Pretraining Overlap (H1, H2, H3, H6):**
   - *Critique:* 10x Genomics PBMC 3k derives from a single healthy human donor and is almost certainly present in CZ CELLxGENE / scBaseCount (CellGemma's Stage 1 CPT corpus). Therefore, `0.9386` Macro F1 on metadata-free cell-type probing demonstrates **internal representational separability without prompt metadata**, **NOT** zero-shot generalization to unseen donors or unseen tissues.
   - *Resolution in Report:* Explicitly downgrade all cell-type claims to "representational separability on a canonical healthy immune reference (likely seen during pretraining)" and list multi-donor / cross-tissue replication as the #1 priority for a follow-up budget.

2. **WikiCrow Pretraining Confound in Static `embed_tokens` (H1, H2):**
   - *Critique:* Static `embed_tokens` achieved `0.8159` gene-disjoint AUROC on MSigDB Hallmarks (vs. `0.7039` PBMC co-expression PCA) with near-zero PBMC rank confounding (`R^2 = 0.017`). However, CellGemma's Stage 1 CPT mixture included **10% WikiCrow** (literature-derived functional gene summaries) alongside 90% single-cell transcriptomes. Our study cannot separate how much of the `+0.112` AUROC gain over PBMC co-expression comes from **564M multi-tissue single-cell co-expression** vs. **WikiCrow textual gene descriptions**.
   - *Resolution in Report:* State this alternative explanation explicitly in Section 8 and Section 10; do not claim that static gene geometry was learned purely from scRNA-seq alone.

### Major Issues

3. **Causal Interventions Measured at Next-Token `+GENE` Logit Boundary Rather Than Full 1,000-Gene Expression Reconstruction (H4):**
   - *Critique:* Stage D measured biological gene-vocab KL divergence and top-20 Jaccard at the first `+GENE` prediction position across `N = 12` prompts (`6 k562 + 6 tahoe`). While this cleanly isolates single-step causal computation and compares biological vs. syntax KL, it does not directly measure end-to-end Pearson $\Delta$ degradation after generating 1,000 residual DEGs and running `ExpressionDecoder`.
   - *Resolution in Report:* Frame Exp 4 claims strictly as **single-step next-DEG logit causal sensitivity** (not full-transcriptome Pearson $\Delta$ ablation) and note `N = 12` sample size alongside 95% bootstrap CIs.

4. **Mean-Shift Dominance in Phase 4 Continuous Reconstruction (Engineering Observation):**
   - *Critique:* In Phase 4 (`reproduction_results.json`), K562 MYC knockdown and K562 TP53 knockdown produced distinct residual DEG tokens, yet their top-10 reconstructed continuous LFC genes (`TXNIP +0.302`, `BTG1 +0.293`, `PTMA -0.260`) were nearly identical because `max_new_tokens = 128` generates only ~64 residual DEGs while the dataset-wide `mean_delta_global` skip connection dominates unpredicted genes.
   - *Resolution in Report:* Report this transparently as an empirical diagnostic of Stage 2 reconstruction under short generation budgets (`128` vs. benchmark `8192` tokens).

5. **Single-Layer vs. Multi-Layer PLE Ablation (H4):**
   - *Critique:* Ablating a **single** layer's PLE sub-block caused minimal shift (`KL = 0.0671`), whereas PLEs exist in **all 42 layers** (`3.035B` parameters). Redundancy across 42 PLE layers could mask their cumulative contribution when ablated one layer at a time.
   - *Resolution in Report:* Explicitly qualify the PLE conclusion: **single-layer** PLE ablation has 17.4× smaller causal effect than single-layer attention ablation; testing simultaneous multi-layer PLE ablation remains essential future work.

### Minor Issues

6. **MLP Probe Convergence Warnings:** In `analyze_exp2_probing.py`, secondary `MLPClassifier(max_iter=60)` emitted convergence warnings (`contextual_L0 = 0.7769`, `static = 0.6924`, `coexpr = 0.6888`), all lower than regularized closed-form linear Ridge (`0.8347`, `0.8159`, `0.7039`). This reflects high-dimensional overfitting ($d=2560, N_{\text{train}}=2491$) and confirms why regularized linear probes are the primary estimator.
7. **GitHub Remote Push Unavailable:** Automated GitHub repository creation returned `HTTP 403 Resource not accessible by integration`. All commits are verified in the local Git repository and artifacts are uploaded to the private Hugging Face dataset repository.

### Future Work (Prioritized)
- Simultaneous multi-layer PLE ablation vs. single-layer ablation.
- Multi-donor, cross-tissue PBMC / Tabula Sapiens replication and comparison against base Gemma 4 E4B (pre-CPT) to isolate CPT vs. SFT effects.
- Full-sequence (`max_new_tokens=512–1024`) activation patching of STRING triples through Layer 5 and Layer 23 full-attention heads.

---

## Contribution Verdict
**Classification:** **Causally supported mechanistic finding (with pilot-scale causal sample size, N=12–19, and single-donor cell panel).**  
**Justification:** Goes well beyond engineering reproduction or correlational visualization by discovering and causally testing three architecture-specific mechanisms in CellGemma-E4B (interleaved space tokenization + full-attention bottleneck, early-gene vs. late-cell depth reorganization across the L23/24 KV-sharing boundary, and semantic non-copying STRING KG steering), while honestly documenting single-donor, WikiCrow, and single-layer PLE caveats.
