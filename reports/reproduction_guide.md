# Reproduction Guide (`reports/reproduction_guide.md`)

## 1. Environment & Verified Versions

- **Model:** `google/cellgemma-e4b` (Apache 2.0), verified revision SHA `6212145e0131d3744171739ea5232afc6aaa7c76`
- **Python:** `3.12.15`
- **GPU Run Environment:** 1× `NVIDIA A100-SXM4-80GB` (`a100x1-4c32g`), CUDA `12.8`, `torch==2.11.0+cu128`, `transformers==5.25.0`, BF16 (`peak VRAM = 20.938 GB`, total runtime `24.53 min`)
- **CPU Analysis Environment:** 4 vCPUs, 15 GB RAM, `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `statsmodels==0.15.0`, `scanpy==1.12.6`, `umap-learn`
- **Random Seed:** `42` (plus probe seeds `42, 137, 2026`)

## 2. Step-by-Step End-to-End Reproduction

Run all commands from the workspace root containing `cellgemma-mechanistic-interpretability/`:

```bash
# 0. Install dependencies
pip install -r cellgemma-mechanistic-interpretability/requirements.txt scanpy anndata

# 1. Phase 1: CPU Architecture, Tokenizer & Asset Audit (~15 sec, $0)
python cellgemma-mechanistic-interpretability/scripts/audit_architecture.py

# 2. Phase 5: Download Public Biological Annotations & Build Curated PBMC Dataset (~20 sec, $0)
mkdir -p sources/bio_data
curl -sL "https://reactome.org/download/current/ReactomePathways.gmt.zip" -o sources/bio_data/ReactomePathways.gmt.zip
curl -sL "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020" -o sources/bio_data/MSigDB_Hallmark_2020.gmt
curl -sL "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023" -o sources/bio_data/GO_Biological_Process_2023.gmt
python cellgemma-mechanistic-interpretability/scripts/build_eval_dataset.py   # located at src/data/build_eval_dataset.py
```
*(Exact path for step 2: `python cellgemma-mechanistic-interpretability/src/data/build_eval_dataset.py`.)*

```bash
# 3. Phases 3, 4, 6-10 (GPU Stages A-E): Single Consolidated A100 Session (~24.5 min, ~$1.16)
HF_HOME=/home/user/.cache/huggingface python cellgemma-mechanistic-interpretability/scripts/run_all_gpu_experiments.py

# 4. CPU Statistical Analyses (Exp 1-5, ~3-4 min total, $0)
python cellgemma-mechanistic-interpretability/scripts/analyze_exp1_geometry.py
OMP_NUM_THREADS=4 python cellgemma-mechanistic-interpretability/scripts/analyze_exp2_probing.py
OMP_NUM_THREADS=2 python cellgemma-mechanistic-interpretability/scripts/analyze_exp3_context.py
python cellgemma-mechanistic-interpretability/scripts/analyze_exp4_5_causal_kg.py

# 5. Publication Figures (SVG + PNG, ~15 sec, $0)
python cellgemma-mechanistic-interpretability/scripts/make_all_figures.py
```

## 3. Expected Key Verification Outputs

- `results/raw/exp00_smoke_test/smoke_test_result.json` → `"status": "PASSED"`, `"max_abs_logit_diff": 0.0`
- `results/raw/exp01_reproduction/reproduction_results.json` → `"status": "PASSED"` (3/3 cases non-negative)
- `results/processed/exp01_geometry/exp1_geometry_results.csv` → Static `embed_tokens` Hallmark AUROC `0.6203` vs. Co-expr PCA `0.5507`
- `results/processed/exp02_probing/exp2_gene_disjoint_pathway_probes.csv` → `L00` AUROC `0.8347`, Static `0.8159`, `L29` `0.6214`
- `results/processed/exp03_context/exp3_context_by_layer.csv` → `L08` rank-residualized single-gene balanced accuracy `0.679`
- `results/processed/exp04_05_causal_kg/exp4_causal_summary.csv` → Full-Attn KL `2.0205` vs. Sliding `0.1078`; PLE `0.0671`
- `results/processed/exp04_05_causal_kg/exp5_kg_ablation_summary.csv` → `no_kg` KL `2.9603`, `decoy_kg` KL `4.3959`, copy rate `0.0033`
- `figures/fig1..fig6.{svg,png}` → All 6 publication figures
