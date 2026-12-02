# SafeCard-MR: Safe and Cardinality-Accurate Medication Recommendation via Discrete Diffusion

This repository contains the official implementation of **SafeCard-MR**, a discrete diffusion framework for safe and cardinality-accurate medication recommendation that couples **Discrete Set Diffusion Modeling** (cross-attention masked denoising with conflict-only remasking and zero-sum orthogonal safety guidance) with **Multi-Expert Safe Decision** (uncertainty-aware heterogeneous Mixture-of-Experts routing and induced-subgraph Cardinality-Constrained Soft-Risk Decoding, CCSD).

## ✨ Overview

Medication recommendation from longitudinal Electronic Health Records (EHRs) aims to assemble personalized multi-drug regimens that ensure therapeutic coverage, suppress drug–drug interactions (DDIs), and maintain accurate prescription cardinality across evolving patient states. Existing methods struggle to capture fine-grained co-prescription distributions, and static penalties or naive DDI guidance merely depress conflicting drugs without promoting safer alternatives; moreover, homogeneous predictors with independent thresholding falter across cold-start initial visits and chronic follow-ups while overlooking pairwise conflicts.

**SafeCard-MR** operates as a unidirectional two-module pipeline:
1. **Discrete Set Diffusion Modeling**:
   - *Clinical Context Encoding*: Fuses longitudinal diagnoses and procedures via ICD-9/ICD-9-PCS prefix hierarchy sharing, cardinality-aware multi-view visit pooling, dual GRUs, and strictly prior-visit ($j < t$) prescription memory, paired with multi-level ATC ($L \in \{3, 4\}$) drug embeddings and residual propagation over training-only co-occurrence and DDI graphs.
   - *Permutation-Equivariant Denoising*: Employs full-history drug-to-code cross-attention and a position-free bidirectional Transformer denoiser trained under a balanced DDI-free objective (masked/full-mask BCE, Soft-Jaccard, and Gaussian-smoothed ordinal count losses).
   - *Orthogonal Safety Guidance*: Pairs conflict-driven selective remasking with closed-form zero-sum orthogonal complement projection ($\mathbf{1}_{J_\tau}^\top d_\tau = 0$) and trajectory fusion during reverse diffusion, shifting probability mass from conflicting drugs toward clinically indicated low-conflict substitutes without shrinking soft cardinality.
2. **Multi-Expert Safe Decision**:
   - *Patient-Conditioned Routing*: Dynamically routes a zero-history diagnosis-and-procedure expert (`v3_diag`) alongside multi-view longitudinal prescription experts (`v4_hist`, `v5_rank`, `v6_nbr`) using leakage-free clinical profiles and per-expert predictive uncertainty via 5-fold patient-level out-of-fold (OOF) gating.
   - *Cardinality-Constrained Soft-Risk Decoding (CCSD)*: Estimates calibrated prescription size $\widehat{k}_t = \operatorname{clip}(\operatorname{round}(\sum_{i=1}^m p_{t,i}^{\rm MoE} + b_k), 1, K_{\max})$ and solves an always-feasible soft-risk integer linear program over a top-$M$ induced candidate subgraph ($M = \min(m, \max(72, 2\widehat{k}_t + 24))$) to deliver complete, low-conflict prescriptions.

Target visit medication labels $y_t$ serve strictly as supervision and never enter any encoder, routing feature, or history buffer (initial visits have all prior-medication features zeroed).

## 🏆 Key Contributions

- We propose **Discrete Set Diffusion Modeling** in **SafeCard-MR**, pairing masked cross-attention denoising with conflict-only remasking and closed-form orthogonal projection to model fine-grained co-prescription distributions and shift probabilities toward safe substitutes.
- We devise **Multi-Expert Safe Decision**, routing a zero-history diagnosis-and-procedure expert and multi-view longitudinal experts via clinical profiles and predictive uncertainty across heterogeneous visits, coupled with induced-subgraph **CCSD** for complete, conflict-free prescribing.
- Extensive experiments across four **MIMIC-III** and **MIMIC-IV** (**ATC-3** and **ATC-4**) benchmarks demonstrate that **SafeCard-MR** consistently outperforms state-of-the-art baselines in both recommendation accuracy and DDI safety.

---

## 📊 Experimental Results

### Overall Performance

Held-out test results across four MIMIC-III and MIMIC-IV benchmarks at the ATC-3 and ATC-4 levels (in percent, reported as mean ± standard deviation across five random seeds under `4:1:1` patient-level splits):

| Dataset | Jaccard (%) ↑ | PRAUC (%) ↑ | F1 (%) ↑ | DDI (%) ↓ |
|:---|---:|---:|---:|---:|
| MIMIC-III (ATC-3) | **46.22 ± 0.18** | **71.54 ± 0.15** | **61.75 ± 0.17** | **53.65 ± 0.09** |
| MIMIC-IV (ATC-3) | **50.27 ± 0.11** | **75.84 ± 0.10** | **65.53 ± 0.10** | **44.50 ± 0.05** |
| MIMIC-III (ATC-4) | **38.39 ± 0.19** | **62.49 ± 0.17** | **53.27 ± 0.19** | **23.74 ± 0.11** |
| MIMIC-IV (ATC-4) | **43.06 ± 0.12** | **66.55 ± 0.10** | **59.80 ± 0.11** | **21.68 ± 0.04** |

- **Consistent superiority across accuracy and safety**: SafeCard-MR ranks first on every metric across all four benchmarks, outperforming the strongest baselines by **+1.62%–2.35%** in Jaccard, **+1.39%–2.38%** in F1, and **+0.81%–2.46%** in PRAUC while reducing DDI rate by **0.93%–2.95%** (down to `23.74%` and `21.68%` on ATC-4).
- **Calibrated regimen completeness**: By coupling orthogonal safety guidance with CCSD, SafeCard-MR suppresses DDI conflicts without shrinking prescriptions (Avg. #Med `16.95` vs. ground-truth `16.61` on `MIMIC-III-ATC4`; `20.70` vs. `19.91` on `MIMIC-IV-ATC4`; zero solver fallbacks).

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

Preprocessed dataset statistics across the four benchmarks used in our experiments (retaining both single-visit and follow-up admissions under the full curated DDI matrix):

| Dataset | Patients | Visits | Diagnoses | Procedures | Medications |
|:---|---:|---:|---:|---:|---:|
| MIMIC-III (ATC-3) | 6,359 | 16,974 | 4,672 | 1,420 | 148 |
| MIMIC-III (ATC-4) | 6,359 | 16,974 | 4,672 | 1,420 | 317 |
| MIMIC-IV (ATC-3) | 8,946 | 24,100 | 11,029 | 4,810 | 158 |
| MIMIC-IV (ATC-4) | 8,946 | 24,100 | 11,029 | 4,810 | 348 |

Set the root directory of your prepared datasets (defaults to `data`):

```bash
export DATA_ROOT=/absolute/path/to/data
export PYTHON_BIN=python
```

### Training and Evaluation

1. **Train the multi-expert pool, fit the 5-fold OOF MoE router, and export CCSD Pareto curves:**

   ```bash
   # Usage: bash scripts/run_dataset.sh <dataset> <device> <ddi_cap> <pareto_gammas...>
   bash scripts/run_dataset.sh mimic-iii_atc4_all cuda:0 0.240 0.0 0.10 0.20 0.30 0.40 0.55 0.75
   bash scripts/run_dataset.sh mimic-iv_atc4_all  cuda:0 0.220 0.0 0.10 0.20 0.30 0.40 0.55 0.75
   bash scripts/run_dataset.sh mimic-iii_atc3_all cuda:0 0.540 0.0 0.05 0.15 0.30 0.45 0.60 0.80 1.00
   bash scripts/run_dataset.sh mimic-iv_atc3_all  cuda:0 0.450 0.0 0.05 0.15 0.30 0.45 0.60 0.80 1.00
   ```

   Checkpoints are saved under `checkpoints/<dataset>/` and evaluation artifacts (`val_metrics.json`, `test_metrics.json`, `val_pareto.json`, `test_pareto.json`, `test_predictions.npz`, `router.pt`) under `results/<dataset>/`.

2. **Evaluate Soft-MoE or Sparse Top-K MoE from trained checkpoints:**

   ```bash
   DATASET=mimic-iii_atc4_all DEVICE=cuda:0 DDI_CAP=0.240 bash scripts/eval_moe.sh
   DATASET=mimic-iii_atc4_all DEVICE=cuda:0 DDI_CAP=0.240 bash scripts/eval_moe_top4.sh
   ```

3. **Train a single expert directly via CLI:**

   ```bash
   python run.py train --arch v6 --data "$DATA_ROOT/mimic-iii_atc4_all" --output runs/v6_single --device cuda:0
   python run.py --help
   python moe_router.py --help
   ```

4. **Reproduce hyperparameter sensitivity and ablation studies (on `mimic-iii_atc4_all`):**

   ```bash
   python scripts/hyperparam_sweep.py        # Inference & routing hyperparameters
   bash scripts/run_train_sweep.sh           # Training & architecture hyperparameters
   bash scripts/run_all_ablations.sh         # Full MoE, CCSD, guidance & architecture ablations
   ```

---

## 🏗️ Project Structure

```text
SafeCard-MR/
├── src/
│   ├── data.py                  # Data loading, 4:1:1 patient splits, strictly prior-visit (j < t) history
│   ├── model.py                 # Flagship v6 denoiser (cross-attention + graph priors + continuation gate)
│   ├── experts/                 # Heterogeneous experts (v3_diag, v4_hist, v5_rank, v6_nbr)
│   ├── inference.py             # Orthogonal DDI-guided reverse diffusion and CCSD decoding
│   └── metrics.py               # Patient/visit Jaccard, F1, Precision, Recall, PRAUC, DDI, Count MAE
├── run.py                       # Single-expert training and evaluation CLI
├── moe_router.py                # 5-fold patient-level OOF MoE router and Pareto curve exporter
├── scripts/
│   ├── run_dataset.sh           # End-to-end multi-expert training, MoE routing, and Pareto evaluation
│   ├── eval_moe.sh              # Soft-MoE + CCSD evaluation
│   ├── eval_moe_top4.sh         # Sparse Top-4 MoE + CCSD evaluation
│   ├── hyperparam_sweep.py      # Inference and routing hyperparameter sensitivity sweep
│   ├── run_train_sweep.sh       # Training and architecture hyperparameter sweep
│   ├── eval_train_sweep.py      # Held-out CCSD evaluation for training sweep
│   ├── run_all_ablations.sh     # Complete ablation suite runner
│   ├── ablation_batch1.py       # MoE routing, CCSD, remasking, and orthogonal guidance ablations
│   └── eval_ablation_batch2.py  # Architecture, knowledge hierarchy, and loss ablations
├── tests/
│   └── test_core.py             # Unit tests for projection, CCSD, target isolation, and equivariance
├── requirements.txt
├── .gitignore
└── README.md
```

Datasets, checkpoints, training logs, and binary prediction dumps are excluded from Git via `.gitignore`.

**Evaluation Protocol.** Patients are split `4:1:1` into train, validation, and test sets with zero patient overlap across splits. The MoE router is trained exclusively on the validation split via 5-fold patient-level OOF cross-validation (fold-averaged at test time), and CCSD hyperparameters ($\gamma, b_k$) are selected on validation OOF predictions before held-out test evaluation. Accuracy metrics (`jaccard`, `f1`, `prauc`) are averaged across patients, and `ddi` measures the proportion of known interacting medication pairs within predicted sets.

---

## 📄 Paper

**SafeCard-MR: Safe and Cardinality-Accurate Medication Recommendation via Discrete Diffusion**

Yeguang Zhen, Cong Wang, Tianzhi Gao, Lianghao Yu, Min Xiao, Ruixiang Jia, Weiyu Guo, Wenpeng Lu.

The method description, dataset statistics, and experimental results above correspond to the accompanying manuscript. Formal publication and citation metadata will be added upon acceptance.
