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
