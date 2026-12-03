# From Language to Life
### Mechanistic Interpretability of CellGemma

**What does a language model trained on living cells actually learn about biology — and which parts of its architecture influence its predictions?**

[![Model](https://img.shields.io/badge/Model-CellGemma--E4B-4285F4)](https://huggingface.co/google/cellgemma-e4b) [![Report](https://img.shields.io/badge/Research-Technical%20Report-334155)](reports/technical_report.pdf) [![Qualia](https://img.shields.io/badge/Research%20with-Qualia-7357C6)](https://quadrillion.ai/) ![Status](https://img.shields.io/badge/Status-Exploratory%20Study-orange)

**Imran Khan** · Independent undergraduate AI research · December 2026

[Technical report (PDF)](reports/technical_report.pdf) · [One-page summary](reports/one_page_summary.md) · [Reproduction guide](reports/reproduction_guide.md) · [Learning guide](reports/learning_guide.md)

---

## Overview

[CellGemma](https://huggingface.co/google/cellgemma-e4b), developed by Google DeepMind, adapts a Gemma Transformer to model gene-expression responses to biological interventions. Instead of treating gene names as ordinary text alone, it uses dedicated gene tokens and ranked gene-expression sequences to represent cellular states.

This project examines **what information is represented inside CellGemma, how that information changes across layers, and how selected internal computations affect its output distribution**. The pretrained model is frozen throughout; only lightweight downstream probes are trained.

The study was conducted with [Qualia by Quadrillion AI](https://app.quadrillion.ai/) as an AI-assisted research workflow, from hypothesis formulation and architecture inspection to implementation, experimentation, statistical analysis, visualization and technical reporting.

> **Main takeaway:** Gene-function information is more linearly decodable from static embeddings and early layers than from many later layers. Later hidden states support strong cell-type decoding, particularly at the last token. In pilot interventions, full-attention sub-blocks show much larger next-gene output sensitivity than sliding-window attention or individual per-layer embedding sub-blocks.
>
> These are preliminary computational findings, not evidence of biological causality, clinical validity or improved perturbation-prediction accuracy.

## Research at a glance

| Experiment scale | Recorded value |
| --- | ---: |
| Core experiments | 5 |
| Model layers / sampled layers | 42 / 14 |
| Healthy PBMC cells / cell types | 240 / 6 |
| Genes in pathway probing | 4,160 |
| Shared-gene context occurrences | 8,381 |
| Internal intervention records / distinct prompts | 756 / 12 |
| GPU | 1 × NVIDIA A100-SXM4-80GB |
| Total recorded GPU runtime | 24.53 minutes |
| Peak GPU memory | 20.938 GB |
| Estimated GPU cost | **~$1.16** |

The cost is calculated from recorded GPU runtime at $2.84/hour; it is not a total platform billing statement. See the [GPU run manifest](results/manifests/gpu_run_manifest.json) and [budget ledger](BUDGET.md).

## Key findings

### 1. Learned gene embeddings capture biological structure

Can genes that participate in related biological functions be distinguished using CellGemma's internal representations?

The study compares pathway-pair similarity in learned gene embeddings against matched controls, expression-frequency/rank baselines and empirical PBMC co-expression PCA. It also measures layer-to-layer representation similarity using centered kernel alignment (CKA).

| Representation | Matched Hallmark pathway-pair AUROC |
| --- | ---: |
| Learned static gene embeddings | **0.6203** |
| Best contextual hidden representation | 0.6075 |
| PBMC co-expression PCA | 0.5507 |
| Best per-layer embedding representation | 0.5388 |
| Frequency/rank baseline | 0.4998 |

![Gene representation geometry and layer CKA](figures/fig1_gene_geometry_and_cka.png)

*Figure 1. Matched-control pathway-pair discrimination and layer-to-layer representation similarity. AUROC of 0.5 corresponds to chance discrimination.*

The static embeddings contain detectable functional structure beyond the tested co-expression baseline. This does not establish that the model has recovered a biological regulatory mechanism, nor isolate transcriptomic learning from literature-derived knowledge.

[Geometry results](results/processed/exp01_geometry/exp1_geometry_results.csv) · [CKA summary](results/processed/exp01_geometry/exp1_cka_summary.json)

### 2. From gene function to cellular context across depth

Regularized linear probes evaluate whether functional pathway membership can be decoded from gene representations using **strict gene-disjoint splits** across 4,160 genes and 16 Hallmark pathways. Separate probes predict six immune cell types from metadata-free PBMC prompts.

| Representation | Held-out gene-function AUROC |
| --- | ---: |
| Expression frequency/rank | 0.5858 |
| PBMC co-expression PCA | 0.7039 |
| Static gene embeddings | 0.8159 ± 0.0044 |
| Layer 0 hidden states | **0.8347 ± 0.0050** |
| Layer 29 hidden states | 0.6214 |

The reported standard deviations are across probe seeds. The best all-gene mean-pooled cell-type probe achieves **0.9386 Macro F1** at layer 29. Last-token cell-type decoding increases from **0.4039 at layer 3 to 0.8362 at layer 5**, the first full-attention layer.

![Layer-wise gene function and cell-type probing](figures/fig2_layer_probing_specialization.png)

*Figure 2. Gene-function decoding, cell-type decoding and pooling comparisons across 14 sampled layers.*

**Interpretation:** The pattern suggests depth-dependent contextual integration, rather than a strict separation of gene and cell information. Cell identity is already strongly decodable with top-100 gene pooling at layer 0 (Macro F1 = 0.9373). A probe measures accessible information, not whether the model necessarily uses that information for its primary task.

[Gene-disjoint probe results](results/processed/exp02_probing/exp2_gene_disjoint_pathway_probes.csv) · [Cell-type probe results](results/processed/exp02_probing/exp2_celltype_probes.csv)

### 3. The same gene can carry different cellular context

The context experiment examines 40 shared genes across 8,381 occurrences. Single-gene cell-type decoding reaches approximately **0.679 balanced accuracy** at layer 8 after rank/position residualization, compared with six-class chance of 0.167. Late-layer between-gene cosine similarities are reported near 0.997–1.000, indicating substantial anisotropy.

![Contextual gene representations and anisotropy](figures/fig3_contextual_representations_anisotropy.png)

*Figure 3. Context-dependent representations and late-layer cosine alignment.*

This result is exploratory: rank/position residualization was performed before cross-validation and should be refitted inside each training fold in follow-up work. High cosine similarity does not establish that gene information has disappeared.

[Context results](results/processed/exp03_context/exp3_context_by_layer.csv)

### 4. Full-attention components show greater causal output sensitivity

CellGemma combines sliding-window attention, full attention and per-layer embeddings (PLEs). The architecture audit identifies 42 layers, with seven full-attention layers and cross-layer KV sharing in the final 18 layers. PLE tables account for approximately 39.3% of the audited parameter count.

Controlled mean and zero ablations, together with norm-matched noise controls, produced 756 intervention measurements across nine sampled layers and 12 prompts. The primary metric is KL divergence between the original and intervened next-token gene-vocabulary distributions.

| Mean-ablation comparison | Mean gene-vocabulary KL |
| --- | ---: |
| Full-attention sub-blocks | **2.0205** |
| Sliding-window attention sub-blocks | 0.1078 |
| Attention (all sampled attention sub-blocks) | 1.1704 |
| MLP | 0.6037 |
| Individual per-layer embedding sub-blocks | 0.0671 |

**18.7×** larger mean output shift for full attention versus sliding-window attention; **17.4×** larger mean output shift for attention versus single-layer PLE ablation.

![Causal sub-block ablations](figures/fig4_causal_subblock_ablations.png)

*Figure 4. Effects of controlled internal interventions on the model's next-gene output distribution.*

The full-versus-sliding attention comparison has a reported paired Wilcoxon p-value of 0.000488 (FDR-adjusted q = 0.000814). The effects establish sensitivity to the tested neural-network interventions, not improvements or reductions in biological accuracy. Individual PLE ablation cannot establish that the full PLE system is dispensable; repeated measurements within prompts also require appropriate grouped statistical treatment.

[Raw intervention records](results/raw/exp04_causal_analysis/causal_ablation_results.json) · [Summary table](results/processed/exp04_05_causal_kg/exp4_causal_summary.csv) · [Statistical contrasts](results/processed/exp04_05_causal_kg/exp4_causal_contrasts.csv)

### 5. Gene order and external knowledge influence the model

CellGemma's gene sequences encode relative expression through ordering. A probe trained on canonically ranked cell sequences is evaluated under alternative input lengths and orderings.

| Input condition (layer 29) | Cell-type Macro F1 |
| --- | ---: |
| Canonical top 500 genes | **0.9386** |
| Canonical top 250 genes | **0.9386** |
| Shuffled order | 0.7281 |
| Reversed order | 0.1916 |

The study also observes changes in output distributions under modifications to external knowledge conditioning. Literal copying alone does not explain the reported sensitivity, but the experiment does not establish semantic understanding.

![External knowledge conditioning and rank sensitivity](figures/fig5_string_kg_and_shortcuts.png)

*Figure 5. Input-conditioning sensitivity and gene-order controls. Shuffled and reversed sequences are out-of-distribution diagnostics, not evidence of biological prediction failure on valid inputs.*

[Rank/length results](results/processed/exp02_probing/exp2_h6_shortcut_transfer.csv)

### Exploring the learned gene representation space

![UMAP of learned static gene embeddings](figures/fig6_gene_umap_embedding.png)

*Figure 6. A two-dimensional UMAP projection of pretrained gene-token embeddings, colored by selected functional annotations. This is exploratory visualization, not proof of biological mechanisms.*

## Experimental workflow

```mermaid
flowchart TD
    A[CellGemma checkpoint] --> B[Architecture and tokenizer audit]
    B --> C[Smoke test and inference sanity checks]
    C --> D[Frozen-model activation extraction]
    E[Public PBMC and functional annotations] --> D
    D --> F[Representation geometry and linear probes]
    D --> G[Context and anisotropy analysis]
    C --> H[Controlled neural-network interventions]
    C --> I[Input robustness analysis]
    F --> J[Statistical analysis and figures]
    G --> J
    H --> J
    I --> J
    J --> K[Technical report and limitations]
```

The workflow includes a literature review, pre-specified hypotheses, an architecture audit, a read-only hook-invariance gate, inference sanity checks, frozen-model analysis and an internal AI-assisted critical review. Read-only instrumentation produced **zero maximum absolute logit difference** on the recorded smoke-test input. Three short inference/reconstruction examples passed the engineering checks; this is not a reproduction of the full published benchmark.

[Hypotheses](HYPOTHESES.md) · [Architecture audit](ARCHITECTURE_AUDIT.md) · [Smoke test](results/raw/exp00_smoke_test/smoke_test_result.json) · [Research journal](RESEARCH_JOURNAL.md)

## Data and methodology

| Dataset / resource | Research role |
| --- | --- |
| 10x Genomics PBMC 3k | Healthy immune-cell representation analysis |
| MSigDB Hallmark | Functional pathway annotations and gene-disjoint probing |
| Reactome and Gene Ontology | Additional functional annotation comparisons |
| Official CellGemma assets | Engineering checks and controlled model-output analysis |
| STRING | Analysis of external knowledge conditioning |

The PBMC panel contains 40 cells per class across six immune cell types. Cell-level train/validation/test splits contain 144/48/48 cells; the Hallmark probe uses 2,491/834/835 genes. The gene-disjoint split prevents overlap between probe-training and test genes, not overlap with model pretraining. Probe seeds are 42, 137 and 2026.

See the [dataset card](DATA_CARD.md) for source versions, preprocessing, split construction, licenses and known leakage risks.

## Reproducibility and artifacts

**Inspect the results without a GPU:** the repository includes processed CSV tables, raw intervention records, a GPU manifest and six figures in PNG and SVG formats.

```bash
git clone https://github.com/imrancoder786/cellgemma-mechanistic-interpretability.git
cd cellgemma-mechanistic-interpretability
```

- [Reproduction guide](reports/reproduction_guide.md): environment, original execution workflow and expected outputs.
- [GPU manifest](results/manifests/gpu_run_manifest.json): hardware, runtime, memory and stage status.
- [Requirements](requirements.txt): core Python dependencies.
- [Processed results](results/processed/): experiment-specific metrics and tables.
- [Raw results](results/raw/): saved JSON records for engineering checks and interventions.

The recorded run used Python 3.12.15, PyTorch 2.11.0+cu128, Transformers 5.25.0, CUDA 12.8 and BF16 precision. The reported model revision is `6212145e0131d3744171739ea5232afc6aaa7c76`.

**Reproduction caveat:** the original scripts use Qualia APIs and some paths assume the original workspace layout. Large activation caches and several generated dataset files are excluded from Git. A fresh run outside Qualia requires adapting its integration calls, reconstructing those artifacts and explicitly pinning the model revision in the loader. The published requirements alone are not a fully locked environment. The original private [Hugging Face results repository](https://huggingface.co/datasets/imrancoder/cellgemma-interpretability-results) may require authorization; the GitHub tables remain the public evidence for this study.

## Repository structure

```text
.
├── ARCHITECTURE_AUDIT.md       # Model, tokenizer and module inventory
├── HYPOTHESES.md              # Research hypotheses and evaluation criteria
├── DATA_CARD.md               # Data sources, preprocessing and splits
├── RESEARCH_JOURNAL.md        # Research decisions and progress
├── BUDGET.md                  # Recorded compute and estimated costs
├── LIMITATIONS.md             # Scientific limitations
├── configs/                   # Experiment configurations
├── src/
│   ├── data/                  # Dataset construction
│   └── models/                # Model loader and instrumentation
├── scripts/                   # Experiments, analysis and figure generation
├── results/
│   ├── manifests/             # GPU execution evidence
│   ├── raw/                   # Saved experimental records
│   └── processed/             # Statistical summaries and metrics
├── figures/                   # Six research figures (PNG and SVG)
├── literature/                # Related work and BibTeX references
└── reports/                   # Report, manuscript, review and guides
```

## Research documents

| Document | Description |
| --- | --- |
| [Technical report (PDF)](reports/technical_report.pdf) | Complete research report |
| [Full research report](reports/final_research_report.md) | Markdown write-up with results |
| [One-page summary](reports/one_page_summary.md) | Main findings at a glance |
| [Internal critical review](reports/internal_peer_review.md) | AI-assisted review of scientific limitations |
| [Literature review](literature/literature_review.md) | Related work and background |
| [Research gap](literature/research_gap.md) | Motivation and proposed contributions |
| [Learning guide](reports/learning_guide.md) | Educational explanation of the methods |
| [LaTeX manuscript](reports/manuscript.tex) | Manuscript source |

## Limitations and future directions

This is an exploratory, AI-assisted study rather than a peer-reviewed publication. Important qualifications include:

- **Single donor and possible pretraining overlap:** the PBMC reference dataset cannot establish cross-donor or out-of-distribution generalization.
- **Source of learned knowledge:** transcriptomic data and literature-derived pretraining knowledge cannot be disentangled from a single frozen checkpoint.
- **Pilot causal scope:** the intervention experiment uses 12 prompts and next-token distribution shifts, rather than full biological response accuracy.
- **Architectural attribution:** alignment with the first full-attention layer and KV-sharing boundary is suggestive, not a controlled demonstration that those architectural choices cause all representational changes.
- **Statistical and preprocessing controls:** grouped uncertainty estimates and fold-local residualization are priorities for validation.
- **Model comparisons:** no matched base Gemma or alternative biological foundation model comparison has been completed.

Future work should prioritize independent healthy-cell datasets, fold-local preprocessing, stronger statistical controls and centered representation analysis before extending the mechanistic claims.

See [LIMITATIONS.md](LIMITATIONS.md) for the original study's caveats. No wet-lab or clinical validation is claimed.

## Citation

If you reference this repository, please cite it as an exploratory research software/report artifact (not a published paper):

```bibtex
@misc{khan2026cellgemma,
  author = {Khan, Imran},
  title  = {From Language to Life: Mechanistic Interpretability of CellGemma},
  year   = {2026},
  howpublished = {GitHub repository},
  url    = {https://github.com/imrancoder786/cellgemma-mechanistic-interpretability},
  note   = {Exploratory AI-assisted research study}
}
```

## Acknowledgments

- **Google DeepMind** for releasing [CellGemma](https://huggingface.co/google/cellgemma-e4b) and its accompanying [technical report](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf).
- **Quadrillion AI / Qualia** for the AI-assisted research environment used for this investigation, conducted in the context of the [Qualia Autoresearch Challenge](https://quadrillion.ai/challenge).
- **10x Genomics, Reactome, MSigDB, Gene Ontology and STRING** for the public resources used in the experiments.

The upstream CellGemma model is distributed under Apache 2.0. Source datasets and annotations retain their respective terms. No repository-wide license file was present in the audited snapshot; do not infer a license for this repository from the upstream model license.

**Feedback is welcome**, especially on representation analysis, experimental controls and the interpretation of architectural effects. Please open an issue in this repository to discuss the results or report a reproducibility problem.
