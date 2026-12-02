# Phase 0 Literature Review: Mechanistic Interpretability of Biological Foundation Models

**Date:** 2026-12-02  
**Scope:** Biological foundation models (single-cell transcriptomics), mechanistic interpretability methodology, computational biology confounders, and existing interpretability studies of single-cell foundation models (scFMs). Every citation below is verified against primary publications, technical reports, and preprints (see `literature/references.bib` and `literature/paper_comparison.csv`).

---

## 1. Biological Foundation Models for Single-Cell Transcriptomics

Single-cell foundation models (scFMs) differ fundamentally in how they tokenize genes, encode expression magnitude, incorporate external biological priors, and structure pretraining and perturbation tasks:

| Model | Backbone / Scale | Gene & Expression Representation | External Priors | Perturbation Formulation |
|---|---|---|---|---|
| **scBERT** (Yang et al., 2022) | Performer encoder | Gene2Vec + binned expression tokens | Gene2Vec co-expression | Not natively generative |
| **Geneformer** (Theodoris et al., 2023) | BERT encoder (6–20 layers) | Rank-ordered gene tokens (no values) | None during pretraining | In silico gene deletion / rank shift |
| **scGPT** (Cui et al., 2024) | Generative Transformer (12 layers) | Gene ID + binned expression value tokens | None during pretraining | Masked/generative perturbation fine-tuning |
| **scFoundation** (Hao et al., 2024) | Asymmetric encoder-decoder (100M) | Continuous value projection over non-zero genes | Read-depth-aware objective | Downstream head on cell embeddings |
| **UCE** (Rosen et al., 2023) | Transformer encoder | ESM-2 protein embeddings sampled by expression | ESM-2 protein sequence embeddings | Linear/downstream decoders |
| **GeneCompass** (Yang et al., 2024) | 6-layer Transformer (cross-species) | Gene + expression + 4 prior embeddings | Promoter, co-expression, family, GRN | Fine-tuned perturbation heads |
| **Cell2Sentence** (Levine et al., 2024) | Causal LLM (GPT-2 / Pythia) | Rank-ordered gene names as BPE text | Natural language pretraining | Textual cell-sentence generation |
| **C2S-Scale** (Rizvi et al., 2025) | Causal LLM (Gemma 2, 410M–27B) | Rank-ordered gene names as BPE text | Biological text & abstracts | Autoregressive cell-sentence generation |
| **TxPert** (Wenkel et al., 2026) | Graph Attention Network | Gene nodes over multi-KG message passing | PPI, GO, pathway KGs | Direct expression shift prediction |
| **CellGemma** (Wang et al., 2026) | **Gemma 4 E4B** (4.5B eff / 7.73B total, 42 layers, PLE + hybrid local/global attention) | **19,881 dedicated single-gene tokens** (randomly initialized) in rank-ordered top-1,000 cell sentences | **WikiCrow** (10% of CPT) + **STRING PPI triples** in genetic/cytokine prompts + **empirical mean-shift baseline** | Two-stage: autoregressive signed residual DEGs (`+GENE`/`-GENE`) + dataset-specific MLP `ExpressionDecoder` |

### Critical Evaluation of Single-Cell Foundation Models
A major skeptical thread in 2025–2026 demonstrated that apparent benchmark strength often collapses under strict baselines:
- **Kedzierska et al. (2025, *Genome Biology*)** showed that zero-shot Geneformer and scGPT embeddings frequently underperform simple highly variable gene (HVG) selection, Harmony, and scVI on cell-type clustering and batch integration.
- **Ahlmann-Eltze, Huber, and Anders (2025, *Nature Methods*)** showed that seven deep-learning and foundation models (scGPT, scFoundation, Geneformer, scBERT, UCE, GEARS, CPA) did not reliably outperform simple linear or additive mean baselines on genetic perturbation prediction.
- **CellGemma (Wang et al., Dec 1, 2026)** directly targets this failure mode by decomposing perturbation prediction into an empirical mean-shift baseline ($\bar{\Delta}$) plus an autoregressive residual sequence ($\delta_{\text{res}}$), achieving 48.9% normalized Pearson $\Delta$ recovery across 32 held-out settings vs. 32.7% for the mean-shift baseline and 30.8% for TxPert. Crucially, however, CellGemma's own Appendix A.3.2 ablations show that (i) merely giving the same residual baseline to a 2-layer MLP jumps its Pearson $\Delta$ from 0.164 to 0.352, and (ii) removing STRING knowledge-graph sentences lowers DEG $R^2 (k=20)$ normalized recovery across genetic/cytokine benchmarks from 0.552 to 0.377. This makes disentangling **parametric biological representations** from **empirical priors and in-context STRING triples** the defining scientific question for CellGemma.

---

## 2. Mechanistic Interpretability Methodology

Modern mechanistic interpretability distinguishes three levels of evidence, ordered from weakest to strongest:

1. **Representational Geometry (Correlational):** Cosine similarity, nearest-neighbor enrichment, dimensionality reduction (PCA/UMAP), and **Centered Kernel Alignment (CKA; Kornblith et al., 2019)** quantify how hidden states $h_l(g, c) \in \mathbb{R}^d$ organize across layers. Geometry alone cannot separate learned functional representations from statistical co-occurrence or frequency artifacts.
2. **Controlled Linear Probing (Decodability):** **Hewitt & Liang (2019)** demonstrated that expressive probes can memorize arbitrary label mappings from representations that carry no structured task geometry, introducing **control tasks** and **selectivity** ($\text{Perf}_{\text{task}} - \text{Perf}_{\text{control}}$). **Belinkov (2022)** formalized the epistemic gap between *"property $Z$ is linearly decodable from layer $l$"* and *"the network causally uses $Z$ to compute its outputs."*
3. **Causal Interventions (Functional Utilization):** **Meng et al. (2022)** (causal tracing / ROME) and **Zhang & Nanda (2024, ICLR)** (*Towards Best Practices of Activation Patching*) established that causal claims require intervening inside the forward pass while avoiding out-of-distribution (OOD) artifacts. In particular, Zhang & Nanda (2024) showed that naive zero ablation and high-variance Gaussian noise can yield misleading localization compared with **mean/resample ablation** and distribution-level divergence metrics ($D_{\text{KL}}(P_{\text{clean}} \| P_{\text{intervened}})$) paired with matched-magnitude random controls.
4. **Sparse Autoencoders (SAEs) vs. Linear Probes:** While SAEs (Cunningham et al., 2023) can uncover superposed features, recent evaluations (including DeepMind's own 2025–2026 assessments and Hu et al., 2026) show that SAEs frequently underperform regularized linear probes on out-of-distribution concept generalization and are prohibitively expensive to train across 42 layers of an 8B model. Consequently, controlled geometry + gene-disjoint linear probing + targeted causal interventions deliver far higher scientific information per GPU-dollar for CellGemma.

---

## 3. Computational Biology Foundations and Confounders

Single-cell RNA-seq (scRNA-seq) introduces severe statistical confounds that routinely masquerade as "emergent biological knowledge" in neural representations:
- **Expression frequency and housekeeping dominance:** Mitochondrial (`MT-*`), ribosomal (`RPL*`, `RPS*`), and housekeeping genes (`ACTB`, `GAPDH`, `MALAT1`, `EEF1A1`) dominate the top positions of rank-ordered cell sentences. Because many GO terms (e.g., translation, oxidative phosphorylation) correlate strongly with average expression rank, an embedding that merely memorizes gene frequency or sequence position will appear to "cluster pathways."
- **Statistical co-expression vs. functional regulation:** Genes expressed in the same cell type (e.g., T-cell markers vs. B-cell markers) co-occur in cell sentences. Any word2vec-like or PCA representation of co-occurrence matrices recovers co-expression modules without learning causal regulatory logic.
- **Circularity with external knowledge graphs:** CellGemma uses **WikiCrow** during continued pretraining (10% of tokens) and explicitly injects **STRING** top-20 PPI triples into genetic/cytokine prompts. Evaluating gene-pair similarity on STRING while conditioning on STRING prompts would be circular unless STRING inputs are explicitly stripped, swapped, or separated from held-out functional annotations (e.g., independent GO/Reactome memberships).
- **Non-independence across cells, genes, and donors:** Multiple occurrences of the same gene across cells—or multiple cells from the same donor/cell line—violate i.i.d. assumptions. Rigorous evaluation requires **gene-disjoint splits** for gene-level biological annotation tasks, **donor/sample-disjoint splits** for cell-identity tasks, and **clustered/hierarchical bootstrap resampling** with Benjamini–Hochberg FDR correction across layers and tasks.

---

## 4. Existing Interpretability Research on Biological Foundation Models (2025–2026)

Four landmark 2025–2026 studies directly define the state of the art and methodological pitfalls in scFM interpretability:

1. **Schuster et al. (bioRxiv Oct 2025 / Mar 2026, `10.1101/2025.10.22.681631v2`):** Applied SAEs to intermediate token activations of scGPT, scFoundation, and Geneformer V2, finding richer pathway associations in intermediate gene tokens than in final pooled cell embeddings. *Limitation:* Correlational evaluation without gene-disjoint splits or random-weight controls.
2. **Kendiukhov (Feb 2026, arXiv:2602.17532):** Conducted 37 analyses and 153 statistical tests on scGPT and Geneformer attention. Found layer-specific biological organization (PPI in early layers, TF regulation in late layers), **but** trivial gene-level frequency/expression baselines outperformed both attention and correlation edges (AUROC 0.81–0.88 vs. 0.70), and causal ablation of "regulatory" heads caused **zero** perturbation degradation.
3. **Kendiukhov (Mar 2026, arXiv:2603.02952, 2603.10261, 2603.11940):** Built SAE atlases of Geneformer and scGPT (29–59% annotated features, U-shaped layer profiles, massive redundancy and heavy-tailed hub circuits), concluding that scFMs encode **organized biological co-expression knowledge with minimal causal regulatory logic**, while also showing a localized hematopoietic manifold in scGPT head L2H5 after donor/tissue residualization.
4. **Hu et al. — `interpreTFM` (Nov 25, 2026, bioRxiv `10.64898/2026.11.16.767062v2`):** Evaluated scGPT, Geneformer, and C2S-Scale under both token-row splits and **strict gene-disjoint splits** alongside randomly re-initialized weights. Crucially, they found that on row splits, randomly re-initialized models achieved the same SAE concept F1 as trained models, and on held-out genes SAE concept F1 collapsed to **0.01–0.12**—proving that SAE concept labels largely memorize gene identity. By contrast, **linear probes on hidden states recovered unseen-gene biological concepts (AUROC 0.66–0.75 vs. 0.59–0.61 for co-expression, and chance for random weights)**, demonstrating that distributed biological information is genuinely learned.

### Summary Takeaway for Our Study
No published study has yet performed mechanistic interpretability on **CellGemma** (released Dec 1, 2026), whose architecture differs sharply from Geneformer, scGPT, and C2S-Scale in four ways:
1. **19,881 randomly initialized gene-native single tokens** (no subword fragmentation and no ESM-2/Gene2Vec pre-seeding).
2. **Gemma 4 E4B hybrid architecture** (42 layers, 5:1 sliding-window 512 vs. global attention with 512-dim full-attention heads, Per-Layer Embeddings of dim 256, and 18 KV-shared top layers).
3. **Residual perturbation objective** conditioned on empirical mean shifts.
4. **Explicit in-context STRING PPI conditioning** for genetic/cytokine perturbations.

Our experimental design directly integrates the hardest methodological lessons from Hu et al. (2026), Kendiukhov (2026), Ahlmann-Eltze et al. (2025), Hewitt & Liang (2019), and Zhang & Nanda (2024): **strict gene-disjoint splits, matched frequency/rank/co-expression baselines, shuffled-label probe selectivity, mean/resample vs. zero ablations with global degradation checks, and explicit test-time STRING KG ablation.**
