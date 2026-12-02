# Research Journal — From Language to Life: Mechanistic Interpretability of CellGemma

Chronological record of verified observations, engineering decisions, negative/unexpected findings, and next steps.

---

## 2026-12-02 — Entry 1: Initialization, Integrations & Official Sources

- **Credit balance:** `$54.00` available; currently operating on free workspace CPU (4 vCPUs, 15 GB RAM).
- **Hugging Face:** Authenticated as `imrancoder`; created private dataset repository `https://huggingface.co/datasets/imrancoder/cellgemma-interpretability-results` (`ID: 6b1042a184279374259160ef`).
- **GitHub:** Authenticated as `imrancoder786`, but the connected GitHub integration returned `HTTP 403: Resource not accessible by integration` on `POST /user/repos`. Decision: maintain full local Git repository with clean commits under `cellgemma-mechanistic-interpretability/` and document exact push instructions in `FINAL_HANDOFF.md`.
- **Primary sources fetched:** Official 92-page technical report (`sources/docs/cellgemma-report.pdf`, dated `2026-12-01`), `config.json`, `tokenizer_config.json`, `generation_config.json`, `model.safetensors.index.json`, `README.md`, and Google's official `cellgemma-inference.ipynb`.
- **Environment:** Installed `transformers==5.25.0`, `huggingface_hub`, `safetensors`, `pyyaml`, `umap-learn` on CPU. Verified `hasattr(transformers, "Gemma4ForCausalLM") == True`.

## 2026-12-02 — Entry 2: Phase 0 Literature Review Completed

- Completed systematic literature review across biological foundation models, mechanistic interpretability, computational biology confounders, and 2025–2026 scFM interpretability studies (`literature/literature_review.md`, `paper_comparison.csv`, `references.bib`, `research_gap.md`).
- **Key findings shaping our design:**
  1. CellGemma was released on `2026-12-01`; no interpretability study of CellGemma exists yet.
  2. CellGemma's own Appendix A.3.2 already reports behavioral ablations for residual conditioning, training+inference STRING KG removal, and asymmetric decoder loss — so we must NOT claim novelty for those behavioral results.
  3. Hu et al. (`interpreTFM`, bioRxiv Nov 25, 2026) showed that token-row splits severely inflate biological interpretability metrics (even randomly re-initialized models match trained SAE concept F1 on row splits, while held-out-gene SAE F1 collapses to 0.01–0.12), whereas linear probes generalize to held-out genes (AUROC 0.66–0.75 vs 0.59–0.61 co-expression). **Decision:** Enforce strict **gene-disjoint splits** for all biological annotation experiments (Exp 1 & 2) and prioritize regularized linear probes + causal interventions over full-model SAEs.
  4. Kendiukhov (Feb–Mar 2026, arXiv:2602.17532, 2603.02952, 2603.11940) showed attention in Geneformer/scGPT largely reflects co-expression and gene-level frequency baselines, and single-head ablations often yield zero effect due to massive redundancy. **Decision:** Always include gene-frequency, expression-rank, and co-expression baselines, and test **aggregate architectural sub-blocks** (attention vs. MLP vs. PLE; local vs. global; KV-producing vs. KV-shared) with global KL degradation controls.

## 2026-12-02 — Entry 3: Phase 1 Programmatic Architecture Audit Completed

- Executed `scripts/audit_architecture.py` on CPU (`model_sha = 6212145e0131d3744171739ea5232afc6aaa7c76`), recording constants in Qualia knowledge table `C-9716b2dc3bcc`.
- **Three high-impact architectural discoveries from the real checkpoint & `modeling_gemma4.py`:**
  1. **Per-Layer Embeddings (PLE) account for 39.26% of total parameters (`3,034,644,480 / 7,730,531,328`):** Every decoder layer has a **third residual sub-block** (`post_per_layer_input_norm`) injecting a gated 256-dim token-specific gene vector at every layer. This creates a clean three-way causal decomposition inside every layer: Attention (`post_attention_layernorm`) vs. MLP (`post_feedforward_layernorm`) vs. PLE (`post_per_layer_input_norm`).
  2. **18 KV-Shared Top Layers (Layers 24–41):** Confirmed from `model.safetensors.index.json` that only Layers `0–23` possess `k_proj` and `v_proj`; Layers `24–41` reuse earlier KV states. This creates a sharp natural boundary at Layer 23/24 to test in H2 & H4!
  3. **Interleaved Space Tokenization:** Because the 19,881 added gene tokens lack a leading `▁`, space-separated cell sentences tokenize as alternating `(GENE_TOKEN, '▁')` pairs. Thus a 512-token sliding window spans only ~256 genes, forcing cross-section reasoning (`Source:` ↔ `Mean Global prediction:` ↔ perturbation metadata) through the 7 global full-attention layers (`5, 11, 17, 23, 29, 35, 41`), and requiring exact gene-token masking during activation extraction.
- **Next step:** Pre-register falsifiable hypotheses H1–H6 (`HYPOTHESES.md`) and construct the curated, publicly licensed, gene- and donor-disjoint evaluation dataset with GO, Reactome, STRING, and cell-type annotations (Phase 2 & Phase 5 on CPU).

## 2026-12-02 — Entry 4: Phase 2 & Phase 5 Completed on CPU

- Locked `HYPOTHESES.md` (H1–H6) and 6 YAML configs (`configs/*.yaml`).
- Built curated evaluation dataset (`src/data/build_eval_dataset.py`, `DATA_CARD.md`, `C-78328e941c04`): 240 balanced healthy PBMC 3k cells across 6 immune cell types (`144/48/48`, `0` exact duplicates, `11,046` aligned genes), 50 MSigDB Hallmarks, 1,194 Reactome pathways (`2026-10-19`), 1,681 GO BP terms, strict 60/20/20 gene-disjoint splits, empirical co-expression PCA-64 baseline, and 19 benign `k562` STRING KG ablation targets. Local git commit `8e76a64`.

## 2026-12-02 — Entry 5: Consolidated A100 GPU Suite (Phases 3, 4, 6–10) Completed

- Allocated dedicated GPU agent on 1× `NVIDIA A100-SXM4-80GB` (`a100x1-4c32g`, `$2.84/hr`) while keeping coordinator on free CPU. Loaded `google/cellgemma-e4b` once in BF16 (`120.1s`, peak VRAM `20.938 GB`, total GPU runtime `1,472.02s = 24.53 min`, est. cost `~$1.16`, `C-bcec43e5400b`). GPU automatically shut down afterward.
- **Phase 3 Smoke & Hook Gate:** PASSED (`max_abs_logit_diff = 0.0`, exact bit equality on 4,128-token prompt).
- **Phase 4 Official Reproduction:** PASSED across Tahoe Panobinostat (`+32/-32`), K562 MYC (`+32/-32`), and K562 TP53 (`+32/-32`) with non-negative `ExpressionDecoder` outputs. Noted mean-shift dominance in short-horizon (`128`-token) K562 LFC top-10 rankings.

## 2026-12-02 — Entry 6: CPU Statistical Analyses (Exp 1–5), Figures, Peer Review & Final Synthesis

- **Exp 1 (`C-0dcdb6b12a8e`, `C-18da7f89766f`):** Static `embed_tokens` beat PBMC co-expression PCA on freq+rank-matched MSigDB Hallmark pairs (`AUROC 0.6203` vs `0.5507`; `kNN@10 0.3089` vs `0.2060`); PLEs carry weak pathway geometry (`0.5388`).
- **Exp 2 (`C-c98156c214e1`, `C-1bd486069b2a`):** Gene-disjoint Hallmark AUROC peaks at `L00` (`0.8347`) and static (`0.8159`, rank `R^2 = 0.017`) vs co-expression (`0.7039`), decaying across L23/24 (`L29: 0.6214`). Metadata-free 6-class PBMC cell-type F1 peaks at `L29` (`0.9386`), with `+0.432` last-token jump at `L05` (first full-attention layer).
- **Exp 3 (`C-f673ca25d73c`, `C-c39d3a727c79`):** Single-gene cell-type balanced accuracy reaches `0.679` at `L08` after OLS residualizing out rank and position (`Δ_ctx,resid = +0.3711`); late KV-shared layers collapse into an anisotropic cone (`between-gene cos >= 0.997`).
- **Exp 4 (`C-5341cae135e3`, `C-fb775a6dc5fa`):** Full-attention mean ablation causes `18.7x` larger biological KL shift than sliding-window (`2.0205` vs `0.1078`, `q = 0.0008`) and `17.4x` larger than single-layer PLE (`1.1704` vs `0.0671`, `q = 5.7e-12`).
- **Exp 5 (`C-79ee962523a7`, `C-7de17bcf479d`):** Test-time STRING KG ablation shifts DEGs strongly (`no_kg KL = 2.96`, `decoy_kg KL = 4.40`, `p = 0.00013`), yet literal partner copying stays at baseline (`0.33%`). H6 rank reversal (`OOD`) collapses cell-type F1 to `0.085–0.192`, while `canonical_250` preserves `100%` (`0.9386`).
- Generated and visually verified all 6 SVG+PNG figures (`C-acbe0a7a6902`, `C-1ba0ab072b9d`, `C-77c19a24d319`, `C-d356eaffb067`, `C-8d862aa7bb23`, `C-afce661462aa`), completed adversarial internal peer review (`reports/internal_peer_review.md`), compiled Markdown/LaTeX/PDF reports and educational learning guide, and synchronized results to Hugging Face Hub.
