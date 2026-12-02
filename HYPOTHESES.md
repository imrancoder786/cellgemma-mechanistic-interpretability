# Pre-Registered Research Hypotheses (`HYPOTHESES.md`)

**Registration Date:** 2026-12-02 (Locked prior to any GPU execution, activation extraction, or model inference)  
**Target Model:** `google/cellgemma-e4b` (`SHA: 6212145e0131d3744171739ea5232afc6aaa7c76`, BF16)  
**Epistemic Principle:** Confirmatory tests below are evaluated on locked held-out splits with pre-specified baselines, statistical tests, and Benjamini–Hochberg FDR correction ($\alpha = 0.05$). Any post-hoc discoveries will be explicitly labeled **exploratory**.

---

## H1: Biological Representation Geometry Hypothesis

- **Statement:** Contextualized CellGemma gene representations $h_l(g, c) \in \mathbb{R}^{2560}$ and learned gene-native token embeddings (`embed_tokens` + 42-layer PLE) encode known biological functional relationships (Reactome pathways, GO Biological Process, and MSigDB Hallmarks) significantly beyond what is explained by gene expression frequency, expression rank, sequence position, and empirical scRNA-seq co-expression.
- **Null Hypothesis ($H_{1,0}$):** Within-pathway cosine similarity minus matched-control cosine similarity ($\Delta \cos_l$) and linear-CKA alignment to biological annotation kernels do not exceed (a) frequency- and expression-rank-matched random gene pairs, (b) empirical scRNA-seq co-expression representations (PCA / correlation), or (c) shuffled biological labels.
- **Primary Metrics:**
  - $\Delta \cos_l = \overline{\cos}(h_l(g_i), h_l(g_j))_{\text{same-pathway}} - \overline{\cos}(h_l(g_i), h_l(g_k))_{\text{freq+rank-matched}}$
  - Gene-level k-NN pathway precision@10 and AUROC for same-pathway pair discrimination (excluding STRING-prompted genes in non-circular check)
  - Linear CKA between layer representations and (i) co-expression PCA, (ii) static `embed_tokens`, (iii) random projection baseline.
- **Statistical Test & Decision Rule:** Paired gene-clustered bootstrap (1,000 resamples over genes) + 1,000-permutation label test, BH-FDR corrected across layers. **Support requires** $\Delta \cos_l > 0$ with 95% CI excluding 0, FDR $q < 0.05$, AND AUROC exceeding both static embeddings (or frequency/rank-matched random pairs) and empirical co-expression baseline by a non-trivial margin ($\ge 0.02$ AUROC).

---

## H2: Layer Specialization & Architectural Regime Hypothesis

- **Statement:** Biological functional decodability (Reactome/GO/Hallmark classes and healthy cell-type identity) varies systematically across CellGemma's 42 layers, exhibiting measurable transitions across (a) early vs. middle vs. late depth, (b) KV-producing Layers `0–23` vs. KV-shared Layers `24–41`, and (c) local sliding-window vs. global full-attention layers (`5, 11, 17, 23, 29, 35, 41`).
- **Null Hypothesis ($H_{2,0}$):** Linear-probe performance (Macro F1 / AUROC) and selectivity ($\text{AUROC}_{\text{real}} - \text{AUROC}_{\text{shuffled}}$) are flat across depth and show no statistically significant difference between static embeddings, KV-producing layers, and KV-shared layers.
- **Primary Metrics:**
  - **Gene-disjoint** multilabel/multiclass linear probe AUROC and Macro F1 for biological functional categories (evaluated strictly on held-out genes never seen during probe training, following Hu et al., 2026).
  - **Cell-disjoint / stratified** linear probe Macro F1 and Balanced Accuracy for healthy PBMC cell-type classification (8 classes) using metadata-free `Source:`-only cell sentences.
  - **Hewitt & Liang Selectivity:** $\text{Sel}_l = \text{Perf}_l(\text{true}) - \text{Perf}_l(\text{shuffled})$, averaged over 3 probe seeds (`42, 137, 2026`).
  - **Confound diagnostic probes:** Linear probe $R^2$ for expression rank and token position at each layer.
- **Statistical Test & Decision Rule:** Non-parametric paired bootstrap across test genes/cells comparing peak layer vs. Layer 0 (static) and vs. co-expression/rank baselines, plus Friedman/Wilcoxon tests across architectural regimes (KV-producing vs. KV-shared) with BH-FDR $q < 0.05$.

---

## H3: Context-Dependent Gene Representation Hypothesis

- **Statement:** Contextualized representations $h_l(g, c)$ of the **exact same gene token $g$** differ across distinct healthy cellular identities (e.g., T cells vs. B cells vs. Monocytes vs. NK cells) in a cell-type-coherent manner that persists **after strictly controlling for expression rank, sequence position, sequence length, and prompt metadata**.
- **Null Hypothesis ($H_{3,0}$):** After matching gene $g$ across cells on expression rank/position (and removing all cell-type metadata from the prompt), within-cell-type similarity $\overline{\cos}(h_l(g, c_1), h_l(g, c_2))_{t(c_1)=t(c_2)}$ does not exceed between-cell-type similarity $\overline{\cos}(h_l(g, c_1), h_l(g, c_3))_{t(c_1)\neq t(c_3)}$.
- **Primary Metrics:**
  - Within-cell-type vs. between-cell-type cosine similarity gap $\Delta_{\text{ctx}}(g, l)$ for shared genes appearing in $\ge 3$ cell types.
  - Partial $R^2$ / residualized silhouette and linear-probe balanced accuracy predicting cell type from **single-gene** representations $h_l(g, c)$ after regressing out token position and expression rank.
- **Statistical Test & Decision Rule:** Paired Wilcoxon signed-rank test and gene-clustered bootstrap across shared genes (BH-FDR $q < 0.05$). **Support requires** positive $\Delta_{\text{ctx}}$ surviving strict rank/position matching with 95% CI $> 0$.

---

## H4: Functional Causal Dependence Hypothesis (Attention vs. MLP vs. PLE & Global vs. Local)

- **Statement:** Specific architectural sub-blocks inside CellGemma—namely (i) global full-attention layers vs. local sliding-window layers, (ii) KV-producing Layers `0–23` vs. KV-shared Layers `24–41`, and (iii) Attention (`post_attention_layernorm`) vs. MLP (`post_feedforward_layernorm`) vs. Per-Layer Embedding injection (`post_per_layer_input_norm`)—exert differentiated causal effects on biological residual DEG prediction that cannot be reduced to nonspecific uniform model damage.
- **Null Hypothesis ($H_{4,0}$):** Mean-ablating or zero-ablating candidate biological/global/PLE sub-blocks causes either negligible change ($D_{\text{KL}} \approx 0$) or strictly identical degradation to matched-layer random controls and nonspecific language fluency collapse.
- **Primary Metrics:**
  - Output distribution divergence on next-token gene logits: $D_{\text{KL}}(P_{\text{clean}} \| P_{\text{intervened}})$ over the 19,881 gene vocabulary at the `Target:` generation boundary and teacher-forced DEG positions.
  - Top-20 predicted DEG Jaccard overlap and sign-agreement accuracy vs. clean generation.
  - **Specificity check (anti-global-damage control):** Ratio of biological DEG logit shift vs. general syntax/formatting token (`+`, `-`, `'▁'`) probability degradation, plus comparison of **mean ablation** (in-distribution) against **zero ablation** (OOD reference).
- **Statistical Test & Decision Rule:** Paired bootstrap across evaluation prompts comparing targeted sub-block ablations against matched random-layer / magnitude-matched controls (BH-FDR $q < 0.05$). If an ablation destroys syntax/formatting equally with biological tokens, it is classified as **nonspecific global degradation**, not a specialized biological circuit.

---

## H5: External Knowledge (STRING KG) Dependence Hypothesis

- **Statement:** A substantial portion of CellGemma's biological accuracy on genetic perturbations arises from **in-context reading of serialized STRING PPI triples** (`kg_sentences.json`) supplied in the prompt at inference time, rather than solely from parametric gene-regulatory knowledge stored in model weights.
- **Null Hypothesis ($H_{5,0}$):** Removing STRING triples (`No-KG`), shuffling partner identities (`Shuffled-KG`), or substituting an unrelated decoy gene's STRING interactome (`Decoy-KG`) at inference time produces negligible change in predicted residual DEG distributions or internal hidden states of the target gene.
- **Primary Metrics:**
  - $D_{\text{KL}}(P_{\text{True-KG}} \| P_{\text{No-KG}})$, $D_{\text{KL}}(P_{\text{True-KG}} \| P_{\text{Decoy-KG}})$, and $D_{\text{KL}}(P_{\text{True-KG}} \| P_{\text{Shuffled-KG}})$.
  - Top-K predicted DEG Jaccard overlap and fraction of predicted DEGs directly copied from the supplied STRING partner list (measuring **in-context copying rate** for True-KG vs. Decoy-KG!).
  - Cosine shift in target-gene and final-position hidden states across layers when KG triples are ablated vs. swapped.
- **Statistical Test & Decision Rule:** Paired tests across $N \ge 20$ diverse benign genetic knockdown prompts (`k562` controls × 20 well-characterized targets across pathways). **Support for strong external-knowledge dependence** if `Decoy-KG` shifts predictions significantly more than `No-KG` or induces elevated copying of decoy-KG partners into predicted DEGs.

---

## H6: Statistical Shortcut & Confound Robustness Hypothesis

- **Statement:** Apparent biological structure in CellGemma's representations and predictions is partially confounded by (a) expression-rank / token-position ordering, (b) input sequence length (`top_k`), (c) gene prevalence/frequency, and (d) prompt metadata framing.
- **Test Protocol:** Quantify representation stability and output divergence under controlled perturbations:
  1. Reversing or randomly permuting `Source:` gene rank order (out-of-distribution diagnostic, explicitly labeled OOD).
  2. Truncating `Source:` sequence length ($K \in \{250, 500, 1000\}$).
  3. Comparing cell-sentence-only prompts (zero metadata) vs. full perturbation prompts.
  4. Comparing pooling strategies (mean over all gene tokens vs. top-100 expressed genes vs. last-token `Target:` representation).
  5. Checking gene-disjoint vs. token-row splits (replicating the Hu et al., 2026 leakage diagnostic on CellGemma).
- **Decision Rule:** Report both robust effects (surviving controls) and fragile effects (collapsing under controls) transparently in `LIMITATIONS.md` and the final report.
