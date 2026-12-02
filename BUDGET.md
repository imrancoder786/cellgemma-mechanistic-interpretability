# Compute Budget & Financial Accounting (`BUDGET.md`)

**Initial Credit Balance (verified 2026-12-02):** `$54.00` Quadrillion compute credits  
**Current Session Spend:** `$0.00` (all Phase 0, Phase 1, Phase 2, and Phase 5 work executed on free workspace CPU: 4 vCPUs, 15 GB RAM)  
**Hard Policy:** Zero personal funds, zero external paid Hugging Face Jobs or paid endpoints, single consolidated GPU session reusing loaded BF16 weights, immediate GPU shutdown/idling once GPU experiments finish.

---

## 1. Verified Platform GPU Pricing & Hardware Sizing

CellGemma (`google/cellgemma-e4b`) weights are **15.46 GB on disk** (`14.40 GB` pure BF16 tensors across 665 parameters). With 4,200-token prompts in `torch.no_grad()` BF16 inference, total peak VRAM is ~18–20 GB.

| Machine Offer | GPU / VRAM | vCPUs / RAM | Pricing | Suitability for CellGemma-E4B |
|---|---|---|---|---|
| `l4x1-8c32g` | 1× L4 (24 GB) | 8 vCPUs, 32 GB RAM | `$0.94/hr` reserved / `$1.16/hr` on-demand / `$0.70/hr` spot | Tight VRAM (~4 GB headroom for 4.2k tokens); slower matmuls |
| **`a100x1-4c32g`** | **1× A100 (80 GB)** | **4 vCPUs, 32 GB RAM** | **`$2.84/hr` on-demand** | **Optimal cost-speed-headroom balance:** 60+ GB free VRAM, ~3–4× faster than L4, zero OOM risk on batched extraction & activation patching |
| `a100x1-12c170g` | 1× A100 (80 GB) | 12 vCPUs, 170 GB RAM | `$2.87/hr` reserved | Backup if on-demand unavailable |

**Cost Efficiency Analysis:** A consolidated 60–90 minute GPU session on 1× A100 80GB (`a100x1-4c32g` at `$2.84/hr`) costs only **`$2.84–$4.26` total** for ALL GPU forward passes (smoke test + inference reproduction + static/PLE embedding extraction + contextual activations across 300–500 cells + causal ablations + STRING KG ablations), while all linear probes, PCA/UMAP, CKA, permutation tests, bootstrap CIs, and plotting run on **free CPU**!

---

## 2. Budget Ceilings vs. Actual Spending

| Phase | Max Allocation (PI Ceiling) | Estimated Cost (Consolidated A100) | Actual Cost (Est.) | Status |
|---|---:|---:|---:|---|
| Phase 0–2 & 5: Literature, Architecture Audit, Hypotheses, Dataset Curation | `$0.00` (CPU) | `$0.00` | `$0.00` | COMPLETED (CPU) |
| Phase 3: GPU environment validation & smoke tests | `$3.00` | `$0.40` | `$0.10` (~2.0 min incl. load) | COMPLETED (A100) |
| Phase 4: Baseline & official inference reproduction | `$7.00` | `$0.50` | `$0.09` (~1.9 min) | COMPLETED (A100) |
| Phase 6–8: Representation extraction & probing (extraction on GPU; probing on CPU) | `$12.00` | `$1.50` | `$0.21` (~4.5 min GPU + free CPU) | COMPLETED |
| Phase 9: Controlled causal interpretability interventions | `$15.00` | `$1.50` | `$0.15` (~3.1 min GPU + free CPU) | COMPLETED |
| Phase 10: Robustness, shortcut & STRING KG controls | `$8.00` | `$1.00` | `$0.61` (~12.9 min GPU + free CPU) | COMPLETED |
| Emergency reserve | `$5.00` | `$0.00` | `$0.00` | UNUSED |
| **Total** | **`$50.00`** (of `$54.00` avail.) | **`~$4.90`** | **`~$1.16` (24.53 min @ $2.84/hr)** | **97.7% UNDER CEILING (~$52.84 left)** |

---

## 3. Running Ledger

| Timestamp (UTC) | Event | Hardware | Duration | Est. Cost | Cumulative Cost | Remaining Credits |
|---|---|---|---:|---:|---:|---:|
| 2026-12-02 16:07 | Session start, Phase 0–2 & Phase 5 CPU work | Workspace CPU | ~52 min | `$0.00` | `$0.00` | `$54.00` |
| 2026-12-02 17:04 | Consolidated Stages A–E (`run_all_gpu_experiments.py`, GPU auto-stopped after run) | 1× A100 80GB (`a100x1-4c32g`) | `24.53 min` (`1,472s`) | `~$1.16` | `~$1.16` | `~$52.84` |
| 2026-12-02 17:29 | Exp 1–5 CPU stats, 6 publication figures, peer review, reports, HF sync | Workspace CPU | ~55 min | `$0.00` | `~$1.16` | `~$52.84` |
