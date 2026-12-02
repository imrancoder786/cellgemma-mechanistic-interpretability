# Research Plan: From Language to Life — Mechanistic Interpretability of CellGemma

## Central Research Question
Does Google DeepMind's CellGemma (`google/cellgemma-e4b`) internally learn biologically meaningful, causally utilized representations of gene function and cellular context in its parameters, or does its performance primarily arise from statistical gene co-occurrence, expression-rank/positional heuristics, empirical mean-shift priors, and in-context STRING knowledge-graph conditioning?

## Phased Execution Architecture

| Phase | Compute | Primary Deliverables | Validity / Decision Gate |
|---|---|---|---|
| **Phase 0: Literature Review** | Free CPU | `literature/{literature_review.md, paper_comparison.csv, references.bib, research_gap.md}` | 25 verified papers; novelty claims bounded |
| **Phase 1: Architecture Audit** | Free CPU | `ARCHITECTURE_AUDIT.md`, `BUDGET.md`, `scripts/audit_architecture.py` | Exact module names, shapes, tokenizer behavior, hook targets verified |
| **Phase 2: Hypothesis Pre-Registration** | Free CPU | `HYPOTHESES.md`, `configs/*.yaml` | Falsifiable H1–H6, metrics, splits, statistical tests locked before GPU runs |
| **Phase 5: Dataset & Annotation Curation** | Free CPU | `DATA_CARD.md`, `src/data/`, curated healthy PBMC + CellGemma control panels + GO/Reactome/STRING annotations | Strict gene-disjoint & donor/sample-disjoint splits; zero leakage checks pass |
| **Phase 3 & 4: GPU Smoke Test & Official Reproduction** | Single GPU (A100 80GB) | `experiments/exp00_environment/`, `experiments/exp01_reproduction/` | **HARD GATE:** BF16 load succeeds, `logits_clean == logits_hooked`, Tahoe drug & K562 MYC knockdown + ExpressionDecoder reproduce cleanly |
| **Phase 6–8: Exp 1–3 (Geometry, Layer Probes, Context)** | Same GPU (extraction) + Free CPU (probes/stats) | `experiments/exp02_representations/`, `exp03_probing/`, `src/interpretability/`, `src/statistics/` | Multi-seed gene-disjoint probes, matched frequency/rank/co-expression/shuffled controls, BH-FDR CIs |
| **Phase 9–10: Exp 4–5 (Causal Interventions & Shortcut/KG Controls)** | Same GPU | `experiments/exp04_causal_analysis/`, `exp05_robustness/` | Attention vs. MLP vs. PLE & Local vs. Global & KV-producing vs. KV-shared ablations (mean + zero + random); Test-time STRING KG present/absent/swapped ablation |
| **Review, Report & Verification** | Free CPU | `reports/{internal_peer_review.md, final_research_report.md, manuscript.tex, technical_report.pdf, reproduction_guide.md, learning_guide.md}`, `FINAL_HANDOFF.md`, HF upload | Adversarial review resolves or downgrades every major issue; all artifacts verified on disk & Hub |
