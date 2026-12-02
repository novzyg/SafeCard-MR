# SafeCard-MR: Safe and Cardinality-Accurate Medication Recommendation via Discrete Diffusion

This repository contains the official implementation of **SafeCard-MR**, a discrete diffusion framework for safe and cardinality-accurate medication recommendation organized into two unidirectional modules: **Discrete Set Diffusion Modeling** and **Multi-Expert Safe Decision**.

## ✨ Overview

Medication recommendation from longitudinal Electronic Health Records (EHRs) aims to assemble personalized multi-drug regimens that ensure therapeutic coverage, suppress drug–drug interactions (DDIs), and maintain accurate prescription cardinality across evolving patient states. Existing methods struggle to model fine-grained co-prescription distributions, and static penalties or naive DDI guidance merely depress conflicting drugs without promoting safer therapeutic alternatives; moreover, homogeneous predictors with independent thresholding falter across cold-start initial visits and chronic follow-ups while overlooking pairwise conflicts.

**SafeCard-MR** addresses these challenges through a two-module architecture:

1. **Module 1: Discrete Set Diffusion Modeling**
   - **Clinical Context Encoding**:
     - *Hierarchical Visit Encoding*: Fuses each clinical code with its coarser ICD-9/ICD-9-PCS prefix levels via learnable softmax weights and low-rank projection ($d_c < d$), followed by cardinality-aware multi-view visit pooling (mean, $\sqrt{|S_j|}$-scaled sum, attention-weighted pooling, and explicit log-cardinality) and intra-visit code dropout.
     - *Longitudinal Memory Encoding*: Models temporal disease progression via dual GRUs ($\mathrm{GRU}_D, \mathrm{GRU}_P$) and scaled dot-product attention over strictly earlier visits ($j < t$), paired with a 9-dimensional permutation-equivariant historical medication vector $f_{t,i}^{\rm hist}$ and right-shifted prescription memory ($\mathrm{GRU}_M$) with visit-level history dropout.
     - *Graph-Enhanced Drug Representation*: Combines drug identity and multi-level ATC taxonomy embeddings ($L \in \{3, 4\}$) with residual propagation over row-normalized training-only co-occurrence ($\tilde{A}_{\rm co}$) and DDI ($\tilde{W}$) graphs.
   - **Permutation-Equivariant Diffusion Denoising**:
     - *Cross-Attention Diffusion Denoiser*: Adopts an absorbing-mask discrete diffusion process over $x_\tau \in \{0, 1, \texttt{MASK}\}^m$ ($\tau \in \{1,\ldots,T\}$), where drug tokens query a full-history clinical memory $M_t$ via $L_{\rm cross}$ multi-head cross-attention layers before joint processing by a position-free bidirectional Transformer and a context-gated continuation head $\psi_{\rm cont}$.
     - *Balanced DDI-Free Training Objective*: Optimizes masked and full-mask ($\tau = T$) BCE losses, Soft-Jaccard losses ($\lambda_{\rm jac}$), and a Gaussian-smoothed ordinal count loss ($\lambda_{\rm count}$) while omitting DDI penalties during training.
   - **Orthogonal Safety Guidance**:
     - *Conflict-Driven Selective Remasking*: Selectively remasks ($x_{\tau, i} \leftarrow \texttt{MASK}$ for $\tau > 1$) only drugs participating in active DDI conflicts, preserving conflict-free medications.
     - *Closed-Form Orthogonal Complement Projection & Trajectory Fusion*: Projects the negative soft-risk gradient onto the zero-sum orthogonal complement ($\mathbf{1}_{J_\tau}^\top d_\tau = 0$) with box clipping and backtracking line search to shift probability mass toward clinically indicated safe substitutes without shrinking soft cardinality, then blends initial ($\tau = T$) and final unmasked guided probabilities via $\alpha_{\rm blend}$.

2. **Module 2: Multi-Expert Safe Decision**
   - **Patient-Conditioned Routing**:
     - *Heterogeneous Expert Pool*: Instantiates $E$ heterogeneous diffusion experts partitioned into a zero-history **Diagnosis-Only Expert** (`Diag-Expert`, specializing in cold-start initial visits and acute diagnostic shifts) and multi-view **Longitudinal Prescription Experts** (leveraging strictly prior $j < t$ historical attention, sequential ranking, and graph neighborhood views).
     - *Uncertainty-Aware Gating Router*: Routes experts via a 7-dimensional longitudinal clinical profile and $2E$-dimensional per-expert predictive uncertainty (mean binary entropy and log probability mass) using a temperature-scaled residual gating network $\pi(z_t)$ supporting both Soft-MoE ($K = E$) and sparse Top-$K$ routing ($K < E$), trained via 5-fold patient-level out-of-fold (OOF) cross-validation on the validation set.
   - **Safe Set Decoding — Cardinality-Constrained Soft-Risk Decoding (CCSD)**:
     - Estimates calibrated prescription cardinality $\widehat{k}_t = \operatorname{clip}(\operatorname{round}(\sum_{i=1}^m p_{t,i}^{\rm MoE} + b_k), 1, K_{\max})$ and solves an always-feasible linearized soft-risk integer linear program over the top-$M$ induced candidate subgraph ($M = \min(m, \max(72, 2\widehat{k}_t + 24))$) to produce complete, conflict-free prescriptions $\widehat{y}_t$.

Target visit medication labels $y_t$ serve strictly as supervision and never enter any encoder, routing feature, or history buffer (initial visits have all prior-medication features zeroed).

<div align="center">
  <img src="fig/framework.png" alt="Overall framework of SafeCard-MR: Module 1 (Discrete Set Diffusion Modeling) and Module 2 (Multi-Expert Safe Decision)." width="100%" />
</div>

## 🏆 Key Contributions

- We propose **Discrete Set Diffusion Modeling** in **SafeCard-MR**, pairing masked cross-attention denoising with conflict-only remasking and orthogonal projection to model fine-grained co-prescription distributions and shift probabilities to safe substitutes.
- We devise **Multi-Expert Safe Decision**, routing a zero-history diagnosis-and-procedure expert and multi-view longitudinal experts via clinical profiles and predictive uncertainty across heterogeneous visits, with induced-subgraph **CCSD** for complete, conflict-free prescribing.
- Extensive experiments across two real-world EHR datasets (**MIMIC-III** and **MIMIC-IV** under **ATC-3** and **ATC-4** granularities) demonstrate that **SafeCard-MR** consistently outperforms state-of-the-art baselines in both recommendation accuracy and DDI safety.

---

## 📊 Experimental Results

### Overall Performance

Held-out test comparison across `MIMIC-III-ATC3`, `MIMIC-IV-ATC3`, `MIMIC-III-ATC4`, and `MIMIC-IV-ATC4` (reported as mean ± standard deviation across five random seeds under `4:1:1` patient-level train/validation/test splits):

| Benchmark | Jaccard (%) ↑ | PRAUC (%) ↑ | F1 (%) ↑ | DDI (%) ↓ |
|:---|---:|---:|---:|---:|
| `MIMIC-III-ATC3` | **46.22 ± 0.18** | **71.54 ± 0.15** | **61.75 ± 0.17** | **53.65 ± 0.09** |
| `MIMIC-IV-ATC3` | **50.27 ± 0.11** | **75.84 ± 0.10** | **65.53 ± 0.10** | **44.50 ± 0.05** |
| `MIMIC-III-ATC4` | **38.39 ± 0.19** | **62.49 ± 0.17** | **53.27 ± 0.19** | **23.74 ± 0.11** |
| `MIMIC-IV-ATC4` | **43.06 ± 0.12** | **66.55 ± 0.10** | **59.80 ± 0.11** | **21.68 ± 0.04** |

- **Consistent superiority across accuracy and safety**: SafeCard-MR ranks first on every metric across all four benchmarks with low cross-seed variance, outperforming the strongest baselines by **+1.62%–2.35%** in Jaccard, **+1.39%–2.38%** in F1, and **+0.81%–2.46%** in PRAUC while reducing DDI by **0.93%–2.95%** (down to `23.74%` and `21.68%` on ATC-4).
- **Reconciling accuracy, DDI safety, and regimen completeness**: Coupling orthogonal safety guidance with CCSD maintains calibrated prescription size without shrinkage (Avg. #Med `16.95` vs. ground-truth `16.61` on `MIMIC-III-ATC4`; `20.70` vs. `19.91` on `MIMIC-IV-ATC4`; zero fallbacks).

### Ablation Study (`MIMIC-III-ATC4`)

| Variant | Jaccard (%) ↑ | F1 (%) ↑ | PRAUC (%) ↑ | DDI (%) ↓ |
|:---|---:|---:|---:|---:|
| *System-Level Ablations (Full Multi-Expert Framework)* | | | | |
| w/o MoE Router | 37.46 | 52.94 | 62.42 | 25.09 |
| w/o Diagnosis-Only Expert | 38.14 | 53.00 | 62.42 | 24.35 |
| w/o Prior-Visit History | 35.72 | 50.57 | 58.10 | 25.28 |
| w/o CCSD (Threshold 0.5) | **41.08** | **55.83** | **62.48** | 37.14 |
| **SafeCard-MR (Full)** | 38.39 | 53.27 | **62.48** | **23.74** |
| *Single-Expert Architectural Ablations* | | | | |
| w/o Cross-Attention | 35.92 | 51.65 | 60.87 | **23.85** |
| w/o ATC Hierarchy | 35.57 | 51.25 | 60.17 | 24.19 |
| w/o Orthogonal Guidance | 36.27 | 51.96 | 61.19 | 25.29 |
| **Single Expert (Full)** | **37.04** | **52.80** | **62.09** | 24.49 |

---

## ⚙️ Implementation Settings

Default architecture, training, routing, and decoding settings matching the paper:

| Module | Setting | Value |
|:---|:---|:---|
| **Diffusion Expert** | Code / Hidden dimension ($d_c, d$) | $128,\ 256$ |
| | Cross-attention layers ($L_{\rm cross}$) / Diffusion steps ($T$) | $2,\ 16$ |
| | Optimizer & precision | AdamW (`bfloat16`, cosine schedule, EMA $0.97$) |
| | Code dropout / History dropout | $[0.15, 0.20]$ / $[0.05, 0.15]$ |
| | Loss weights ($\lambda_{\rm jac}, \lambda_{\rm count}, \sigma_k$) | $0.45,\ 0.03,\ 1.5$ (DDI-free training) |
| **Orthogonal Guidance** | Step size ($\eta$) & line search | $\eta = 0.2$ (up to $12$ backtracking steps) |
| | Trajectory fusion ($\alpha_{\rm blend}$) & remasking | $\alpha_{\rm blend} = 0.9$, conflict-only selective remasking |
| **Multi-Expert Routing** | Expert pool ($E = 8$) | $1$ `Diag-Expert` + $7$ longitudinal experts (varying in history horizons, graph views, and $\lambda_{\rm jac}$) |
| | Uncertainty-aware OOF router | 5-fold patient-level OOF (16-dim MLP, dropout $0.3$, weight decay $0.1$, fold-averaged at test time) |
| **Safe Set Decoding (CCSD)** | Candidate subgraph size ($M$) | $\min(m, \max(72, 2\widehat{k}_t + 24))$ |
| | Count offset ($b_k$) & ILP solver | $b_k$ (default $-0.5$) and $\gamma$ tuned on validation; SciPy HiGHS ($1.0\text{ s/visit}$ limit) |

---

## 📖 Usage

### Installation

Clone the repository, install dependencies, and run the core unit tests (verifying orthogonal projection, CCSD decoding, strict target isolation, and drug permutation equivariance):

```bash
git clone https://github.com/novzyg/SafeCard-MR.git
cd SafeCard-MR
pip install -r requirements.txt
PYTHONPATH=. python tests/test_core.py
```

### Data Preparation

Due to PhysioNet Data Use Agreement (DUA) restrictions, raw and processed MIMIC-III/IV datasets are **not** included in this repository. Each preprocessed dataset directory under `data/<dataset>/` must contain:

| File | Contents |
|:---|:---|
| `records_final.pkl` | Patient visit sequences containing diagnosis, procedure, and medication indices |
| `voc_final.pkl` | Diagnosis (`diag_voc`), procedure (`pro_voc`), and medication (`med_voc`, ATC-3/ATC-4) vocabularies |
| `ddi_A_final.pkl` | Symmetric binary medication DDI adjacency matrix |

Preprocessed dataset statistics across the four benchmarks (retaining both single-visit and follow-up admissions under the full curated DDI matrix, split `4:1:1` into train/validation/test sets):

| Benchmark | Patients | Visits | Diagnoses | Procedures | Medications |
|:---|---:|---:|---:|---:|---:|
| `MIMIC-III-ATC3` | 6,359 | 16,974 | 4,672 | 1,420 | 148 |
| `MIMIC-III-ATC4` | 6,359 | 16,974 | 4,672 | 1,420 | 317 |
| `MIMIC-IV-ATC3` | 8,946 | 24,100 | 11,029 | 4,810 | 158 |
| `MIMIC-IV-ATC4` | 8,946 | 24,100 | 11,029 | 4,810 | 348 |

Set the root directory of your prepared datasets (defaults to `data`):

```bash
export DATA_ROOT=/absolute/path/to/data
export PYTHON_BIN=python
```

### Training and Evaluation

1. **Train the heterogeneous diffusion expert pool, fit the 5-fold patient-level OOF router, and evaluate CCSD:**

   ```bash
   # Usage: bash scripts/run_dataset.sh <dataset> <device> <ddi_cap> <pareto_gammas...>
   bash scripts/run_dataset.sh mimic-iii_atc4_all cuda:0 0.240 0.0 0.10 0.20 0.30 0.40 0.55 0.75
   bash scripts/run_dataset.sh mimic-iv_atc4_all  cuda:0 0.220 0.0 0.10 0.20 0.30 0.40 0.55 0.75
   bash scripts/run_dataset.sh mimic-iii_atc3_all cuda:0 0.540 0.0 0.05 0.15 0.30 0.45 0.60 0.80 1.00
   bash scripts/run_dataset.sh mimic-iv_atc3_all  cuda:0 0.450 0.0 0.05 0.15 0.30 0.45 0.60 0.80 1.00
   ```

   Checkpoints are saved under `checkpoints/<dataset>/` and evaluation artifacts (`val_metrics.json`, `test_metrics.json`, `val_pareto.json`, `test_pareto.json`, `test_predictions.npz`, `router.pt`) under `results/<dataset>/`.

2. **Evaluate Soft-MoE ($K = E$) or Sparse Top-$K$ MoE ($K < E$) from trained checkpoints:**

   ```bash
   DATASET=mimic-iii_atc4_all DEVICE=cuda:0 DDI_CAP=0.240 bash scripts/eval_moe.sh
   DATASET=mimic-iii_atc4_all DEVICE=cuda:0 DDI_CAP=0.240 bash scripts/eval_moe_top4.sh
   ```

3. **Train a single diffusion expert directly via CLI:**

   ```bash
   python run.py train --data "$DATA_ROOT/mimic-iii_atc4_all" --output runs/single_expert --device cuda:0
   python run.py --help
   python moe_router.py --help
   ```

4. **Reproduce ablation and sensitivity studies (on `MIMIC-III-ATC4`):**

   ```bash
   bash scripts/run_all_ablations.sh         # System-level and single-expert architectural ablations
   python scripts/hyperparam_sweep.py        # Inference & routing hyperparameter sensitivity
   bash scripts/run_train_sweep.sh           # Training & architecture hyperparameter sensitivity
   ```

---

## 🏗️ Project Structure

```text
SafeCard-MR/
├── fig/
│   └── framework.png            # Overall framework diagram of SafeCard-MR
├── src/
│   ├── data.py                  # Data loading, 4:1:1 patient splits, strictly prior-visit (j < t) history
│   ├── model.py                 # Cross-attention discrete set diffusion denoiser with continuation gate
│   ├── experts/                 # Heterogeneous expert pool (Diag-Expert and longitudinal experts)
│   ├── inference.py             # Orthogonal safety guidance and induced-subgraph CCSD decoding
│   └── metrics.py               # Jaccard, PRAUC, F1, DDI rate, and prescription cardinality metrics
├── run.py                       # Single-expert training and evaluation CLI
├── moe_router.py                # 5-fold patient-level OOF gating router and CCSD evaluation
├── scripts/
│   ├── run_dataset.sh           # End-to-end multi-expert training, OOF routing, and CCSD evaluation
│   ├── eval_moe.sh              # Soft-MoE + CCSD evaluation
│   ├── eval_moe_top4.sh         # Sparse Top-K MoE + CCSD evaluation
│   ├── run_all_ablations.sh     # System-level and single-expert ablation suite
│   ├── hyperparam_sweep.py      # Inference and routing sensitivity analysis
│   └── run_train_sweep.sh       # Training and architecture sensitivity analysis
├── tests/
│   └── test_core.py             # Unit tests for orthogonal projection, CCSD, target isolation, and equivariance
├── requirements.txt
├── .gitignore
└── README.md
```

Datasets, checkpoints, training logs, and binary prediction dumps are excluded from Git via `.gitignore`.

**Evaluation Protocol.** Patients are split `4:1:1` into train, validation, and test sets with zero patient overlap across splits. The uncertainty-aware gating router is trained exclusively on the validation split via 5-fold patient-level OOF cross-validation (fold-averaged at test time), and CCSD hyperparameters ($\gamma, b_k$) are selected on validation OOF predictions before held-out test evaluation. We report Jaccard, F1, and PRAUC for recommendation accuracy and DDI rate for the proportion of known interacting medication pairs within predicted sets across five random seeds.

---

## 📄 Paper

**SafeCard-MR: Safe and Cardinality-Accurate Medication Recommendation via Discrete Diffusion**

Yeguang Zhen, Cong Wang, Tianzhi Gao, Lianghao Yu, Min Xiao, Ruixiang Jia, Weiyu Guo, Wenpeng Lu.

The framework description, experimental settings, dataset statistics, and benchmark results above correspond to the accompanying manuscript. Formal publication and citation metadata will be added upon acceptance.
