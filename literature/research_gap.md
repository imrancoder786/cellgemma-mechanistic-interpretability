# Research Gap & Novelty Assessment

**Date:** 2026-12-02  
**Literature cutoff verified:** Up to December 2, 2026 (one day after CellGemma's public release on December 1, 2026).

## 1. Comprehensive Novelty Audit

A systematic search across arXiv, bioRxiv, Nature/Springer, OpenReview, and GitHub as of December 2, 2026 confirms:
- **Zero** published or preprint mechanistic interpretability studies exist on **CellGemma (`google/cellgemma-e4b`)** (released December 1, 2026).
- Substantial interpretability work **does** exist on earlier single-cell foundation models (**Geneformer, scGPT, scFoundation, and C2S-Scale**), notably Schuster et al. (2025/2026), Kendiukhov (Feb–Mar 2026: arXiv:2602.17532, 2603.02952, 2603.10261, 2603.11940), and Hu et al. (`interpreTFM`, Nov 2026, bioRxiv `10.64898/2026.11.16.767062v2`).
- CellGemma's own technical report (Wang et al., Dec 1, 2026, Appendix A.3.2) already reports **behavioral output ablations** for:
  1. Residual formulation conditioning (MLP Residual vs. CellGemma across 32 splits).
  2. Training-and-inference STRING KG removal (`CellGemma without KG`: Pearson $\Delta$ 0.444 $\to$ 0.429; DEG $R^2(k=20)$ normalized recovery 0.552 $\to$ 0.377).
  3. Asymmetric decoder loss ($\alpha=50$ vs. $\alpha=1$).

Therefore, we explicitly separate our planned experiments into **known/replicated**, **adapted transfers**, and **genuinely novel investigations**.

---

## 2. Classification of Proposed Experiments

| Experiment / Analysis | Classification | Prior Work / Overlap | What Is Genuinely New Here |
|---|---|---|---|
| **Official inference reproduction (Phase 4)** | **Engineering replication** | Wang et al. (2026) & `cellgemma-inference.ipynb` | Independent verification of BF16 forward pass, residual DEG generation, and `ExpressionDecoder` reconstruction; establishes validity gate. |
| **Static gene-native embedding geometry (`embed_tokens` + 42-layer PLE)** | **Novel for CellGemma** | Analogous to gene-embedding audits in scGPT/Geneformer, but never done on Gemma 4 E4B's randomly initialized 19,881 gene tokens + 42 Per-Layer Embeddings | Tests whether *randomly initialized* single-gene tokens learned purely via CPT/SFT acquire GO/Reactome/STRING geometry beyond gene frequency & co-expression, and whether Per-Layer Embeddings (PLE) specialize by layer depth. |
| **Gene-disjoint layer-wise linear probing across 42 layers (Exp 2)** | **Methodological transfer to novel architecture** | Extends Hu et al. (`interpreTFM`, Nov 2026) gene-disjoint probing from 6–12 layer scFMs/C2S-Scale to 42-layer hybrid Gemma 4 E4B | Maps biological decodability across CellGemma's unique 5:1 sliding-window vs. full-attention layers and 18 KV-shared top layers, controlling for static embeddings, expression rank, frequency, co-expression, and shuffled labels (Hewitt & Liang selectivity). |
| **Contextual gene representation analysis controlling for rank & position (Exp 3)** | **Novel for CellGemma** | Related to context-sensitivity checks in Geneformer/scGPT | Tests whether the exact same gene token $g$ shifts meaningfully across healthy cell types / contexts in CellGemma's causal decoder after strictly matching expression rank, sequence position, and stripping metadata. |
| **Functional causal interventions: layer/attention/MLP/local-vs-global ablations (Exp 4)** | **Novel for CellGemma** | Extends Zhang & Nanda (2024) best-practice patching and Kendiukhov (2026) ablation skepticism to CellGemma | Tests whether specific layer groups (early/mid/late, full-attention vs. sliding-window, attention vs. MLP, KV-shared vs. unshared) causally drive biological DEG prediction vs. causing nonspecific global degradation, using mean/resample and magnitude-matched controls alongside zero ablation. |
| **Test-time STRING KG conditioning ablation (present vs. absent vs. swapped/shuffled KG) (Exp 5)** | **Novel mechanistic extension** | Wang et al. (2026) Appendix A.3.2 retrained a model without KG; did **not** test inference-time KG removal/swapping on the released checkpoint or measure internal representation shifts | Directly separates **parametric biological knowledge** encoded in CellGemma's weights from **in-context STRING copying** at inference time, measuring both output KL divergence / DEG overlap and hidden-state shifts when STRING triples are removed, permuted, or swapped with a decoy gene's interactome. |
| **Statistical shortcut & confound battery (Exp 5)** | **Rigorous replication + extension** | Inspired by Ahlmann-Eltze et al. (2025), Kedzierska et al. (2025), Kendiukhov (2026) | Tests sensitivity to rank order reversal/permutation, top-K truncation length, metadata dropout, and expression-rank confounding directly inside CellGemma's residual prompt regime. |

---

## 3. Core Scientific Gap Addressed

CellGemma is currently the **only** broad-coverage foundation model reported to surpass population-mean baselines across all 32 perturbation evaluation settings (Wang et al., 2026). Yet its architecture combines four distinct sources of biological signal:
1. **Parametric representations** learned into 19,881 randomly initialized gene tokens and 42 Transformer + PLE layers from 564M single cells and WikiCrow.
2. **In-context baseline expression & mean-shift priors** (`Source:` and `Mean Global prediction:` top-1,000 ranked gene lists).
3. **In-context external biological knowledge** (STRING top-20 PPI triples and drug SMILES/descriptions).
4. **Post-hoc numerical calibration** via dataset-specific MLP `ExpressionDecoder`s.

Existing literature cannot tell us whether CellGemma's breakthrough stems from **genuinely internalized, causally utilized biological representations** or primarily from **statistical co-occurrence, expression-rank heuristics, and in-context reading of empirical priors and STRING triples**. Answering that question with falsifiable hypotheses, strict gene- and sample-disjoint splits, matched confound baselines, and causal interventions is the exact gap this project targets.
