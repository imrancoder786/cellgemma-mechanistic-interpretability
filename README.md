# From Language to Life: Mechanistic Interpretability of CellGemma

An end-to-end, falsifiable mechanistic interpretability investigation of Google DeepMind's **CellGemma** (`google/cellgemma-e4b`, Apache 2.0, revision `6212145e0131d3744171739ea5232afc6aaa7c76`).

## Central Research Question

Does CellGemma internally learn biologically meaningful, causally utilized representations of gene function and cellular context in its parameters, or does its performance primarily arise from statistical gene co-occurrence, expression-rank heuristics, empirical mean-shift priors, and in-context STRING knowledge-graph conditioning?

## Key Documents

- `RESEARCH_PLAN.md` — Phased execution architecture and decision gates
- `ARCHITECTURE_AUDIT.md` — Verified module inventory, tensor shapes, tokenizer audit, and hook design
- `HYPOTHESES.md` — Pre-registered falsifiable hypotheses (H1–H6), splits, metrics, and statistical rules
- `DATA_CARD.md` — Evaluation dataset, biological annotations, licenses, and leakage controls
- `BUDGET.md` — Verified GPU pricing, budget ceilings, and running cost ledger
- `RESEARCH_JOURNAL.md` — Chronological log of observations, decisions, and outcomes
- `literature/` — Phase 0 literature review, 25 verified references (`references.bib`, `paper_comparison.csv`), and research gap audit
- `reports/` — Internal peer review, technical report (Markdown, LaTeX, PDF), reproduction guide, and educational learning guide

## Artifacts & Storage

- **Hugging Face results dataset (private):** `https://huggingface.co/datasets/imrancoder/cellgemma-interpretability-results`
- **Local Git repository:** Maintained under `cellgemma-mechanistic-interpretability/` (automated GitHub repo creation returned HTTP 403 due to integration scope; see `FINAL_HANDOFF.md` for manual push instructions).
