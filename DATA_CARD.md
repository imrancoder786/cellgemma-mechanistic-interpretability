# Dataset Card (`DATA_CARD.md`)

**Created:** 2026-12-02  
**Builder Script:** `src/data/build_eval_dataset.py`  
**Knowledge Graph Record:** `C-78328e941c04` (`eval_dataset_summary`)  
**Seed:** `42`

---

## 1. Sources, Versions, and Licenses

| Resource | Source / Version | License | Role in Project |
|---|---|---|---|
| **Healthy Human PBMC 3k** | 10x Genomics PBMC 3k (`scanpy.datasets.pbmc3k_processed()`, 2,638 cells, full raw expression matrix via `adata.raw`) | Public / CC BY 4.0 (10x Genomics reference) | Metadata-free healthy cellular contexts for Exp 1 (geometry), Exp 2 (cell-type & gene-function probing), Exp 3 (context sensitivity), Exp 5 (rank/length/pooling controls) |
| **CellGemma Bundled Controls** | `google/cellgemma-e4b` (`controls_sample.json`: 100 `tahoe` + 100 `k562` cells) | Apache 2.0 | Phase 4 official inference reproduction, Exp 4 causal interventions, Exp 5 STRING KG ablation |
| **CellGemma STRING KG Sentences** | `google/cellgemma-e4b` (`kg_sentences.json`: 19,881 human protein-coding genes) | Apache 2.0 / STRING CC BY 4.0 | Exp 5 (H5) test-time KG ablation (`true_kg`, `no_kg`, `shuffled_kg`, `decoy_kg`) & circularity audit |
| **MSigDB Hallmarks** | `MSigDB_Hallmark_2020.gmt` via Enrichr (50 canonical human hallmark pathways) | CC BY 4.0 | Independent functional gene annotations (Exp 1 & Exp 2) |
| **Reactome Pathways** | Official `ReactomePathways.gmt` (dated `2026-10-19`, 1,194 pathways with 20–300 aligned genes) | CC0 1.0 Public Domain | Independent curated biological pathway annotations (Exp 1 & Exp 2) |
| **Gene Ontology (BP)** | `GO_Biological_Process_2023.gmt` via Enrichr (1,681 terms with 25–300 aligned genes) | CC BY 4.0 | Independent functional ontology annotations (Exp 1 & Exp 2) |

---

## 2. Preprocessing, Alignment, and Filtering

1. **Gene Vocabulary Alignment:** All expression matrices and gene sets are mapped to uppercase canonical HGNC symbols and intersected with CellGemma's exact **19,881 protein-coding gene tokens** (`token_id >= 262144`, excluding 215 `<unused_extra_*>` padding tokens).
   - PBMC 3k aligned genes: **11,046** expressed genes (`8,952` expressed in $\ge 15$ cells).
2. **Stratified Healthy Cell Panel (`pbmc_eval_cells.json`):**
   - Selected **240 balanced healthy PBMC cells** (`40` per class across the 6 major immune cell types: `CD4 T cells`, `CD14+ Monocytes`, `B cells`, `CD8 T cells`, `NK cells`, `FCGR3A+ Monocytes`), requiring $\ge 300$ expressed aligned genes per cell.
   - Top-$K$ (`K = 500`) rank-ordered gene sentences constructed strictly from nonzero expression magnitudes (descending), with **zero cell-type or donor metadata** included in the prompt.
   - Unique genes observed in the 240-cell top-500 panel: **8,415** (`2,396` appearing in $\ge 10$ cells).
3. **Statistical Confound Baselines (`pbmc_coexpression_baselines.npz`):**
   - Computed empirical gene-by-cell co-expression PCA (64 components across all 2,638 PBMC cells, capturing `10.14%` of standardized single-cell variance), gene expression prevalence, mean expression, and panel-specific frequency and mean rank.
4. **Benign Genetic Knockdown KG Panel (`kg_ablation_panel.json`):**
   - 19 canonical, non-sensitive human genes (`MYC`, `TP53`, `CDK4`, `E2F1`, `RPL5`, `RPS6`, `HSP90AA1`, `STAT3`, `BCL2L1`, `MAPK1`, `MTOR`, `HDAC1`, `EP300`, `BRCA1`, `ATM`, `MDM2`, `CCND1`, `NPM1`, `GAPDH`, `ACTB` — 19 present with complete STRING triples). Each paired with `no_kg`, `shuffled_kg`, and a `decoy_kg` verified to have **zero** STRING partner overlap with the target gene.

---

## 3. Data Leakage Controls & Known Limitations

- **Exact & Near-Duplicate Check:** `0` exact duplicate cell profiles across PBMC 3k; maximum pairwise cosine similarity among the 240 selected cells is `0.7551`.
- **Strict Gene-Disjoint Splits (`gene_annotations.json`):** All 19,881 CellGemma genes are partitioned **60% train / 20% val / 20% test** (`11,928 / 3,976 / 3,977`), stratified by PBMC panel membership, with asserted **zero gene overlap** across splits. All biological annotation probes (Exp 2) train and evaluate strictly on disjoint gene sets (avoiding the row-split memorization artifact documented by Hu et al., 2026).
- **Stratified Cell-Disjoint Splits:** The 240 PBMC cells are partitioned **144 train / 48 val / 48 test** (24/8/8 per cell type).
- **Single-Donor & Pretraining-Overlap Caveat (Explicit Limitation):** 10x PBMC 3k originates from a single healthy human donor and is a widely distributed public dataset likely included in CZ CELLxGENE / scBaseCount pretraining. Therefore, we **never** describe PBMC 3k as "unseen" by CellGemma; cell-type classification tests **internal representational separability without metadata**, not donor-disjoint clinical generalization.
- **Non-Circular Annotation Evaluation:** All primary Exp 1 & Exp 2 evaluations use MSigDB Hallmarks, Reactome, and GO BP (never supplied in PBMC prompts), while STRING overlap is evaluated separately as an explicit circularity diagnostic.
