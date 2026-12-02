# SafeCard-MR: Cardinality-Preserving Multi-Expert Discrete Set Diffusion for Safe Medication Recommendation

This repository contains the research code for **SafeCard-MR**, a medication recommendation framework combining patient-conditioned heterogeneous Mixture-of-Experts (MoE) discrete set diffusion, cardinality-preserving orthogonal DDI guidance, and Cardinality-Calibrated Safe Set Decoding (CC-SSD).

## ✨ Overview

Safe medication recommendation must simultaneously match a patient's polypharmacy treatment needs, preserve realistic prescription cardinality, and control known drug–drug interactions (DDIs). Standard threshold-based discriminative models often suffer from systematic under- or over-prescribing under long-tail drug vocabularies and require retraining to adjust safety–accuracy trade-offs.

**SafeCard-MR** addresses these challenges through four coupled designs:
1. **Hierarchical Patient & Graph-Enhanced Drug Modeling**: Encodes longitudinal diagnoses and procedures with ICD-9 prefix hierarchy sharing, multi-view visit pooling, dual GRUs, and strictly prior-visit ($j < t$) prescription memory, paired with 4-level ATC drug embeddings and training-only co-occurrence/DDI residual graph propagation.
2. **Patient-Conditioned Discrete Set Diffusion & Orthogonal Safety Guidance**: Models full medication sets via a permutation-equivariant bidirectional Transformer denoiser with full-history drug-to-code cross-attention. During reverse sampling, conflict-only remasking and closed-form orthogonal projection reduce soft DDI risk while strictly preserving soft drug cardinality ($\mathbf{1}^\top d_\tau = 0$).
3. **Patient-Conditioned Heterogeneous MoE Routing**: Dynamically routes between a diagnosis-only expert (`v3_diag`) and longitudinal history experts (`v4_hist`, `v5_rank`, `v6_nbr`) using zero-leakage clinical profiles and expert uncertainty via 5-fold patient-level out-of-fold (OOF) gating, enabling emergent first-visit vs. follow-up clinical triage.
4. **Cardinality-Calibrated Safe Set Decoding (CC-SSD)**: Estimates target prescription length from calibrated fused probability sums ($\widehat{k}_t = \operatorname{round}(\sum_i p_{t,i}^{\rm MoE} + b_k)$) and jointly maximizes log-odds utility while soft-penalizing known DDI pairs on a top-$M$ candidate subgraph, exposing a continuous inference-time Pareto frontier via $\gamma$ without retraining.

Target visit medication labels $y_t$ serve strictly as supervision and never enter any encoder, routing feature, or history buffer (first visits have all prior-medication features zeroed). Known DDI rate reductions reflect fewer documented binary interaction pairs in the knowledge base rather than direct estimates of clinical adverse-event probabilities.

## 🏆 Key Contributions

- We propose **SafeCard-MR**, a patient-conditioned multi-expert discrete set diffusion framework that decouples representation learning from inference-time safety control.
- We introduce **Cardinality-Preserving Orthogonal DDI Guidance** with conflict-only remasking and trajectory blending, lowering soft DDI risk without collapsing predicted drug counts.
- We design a **Patient-Conditioned Heterogeneous MoE Router** trained via 5-fold patient-level OOF cross-validation that automatically prioritizes diagnosis-only reasoning on first visits and longitudinal memory on follow-up visits.
- We develop **Cardinality-Calibrated Safe Set Decoding (CC-SSD)** on a top-$M$ candidate subgraph ($M = 72$), achieving a 4.4× decoding speedup over full-graph optimization with zero top-$k$ fallbacks and state-of-the-art accuracy–safety trade-offs across **MIMIC-III and MIMIC-IV (ATC-3 and ATC-4)**.

---

## 📊 Experimental Results

Held-out test results across four MIMIC-III and MIMIC-IV benchmarks (in percent, reported as mean ± standard deviation over 10-round 80% patient-level subsampling, Soft-MoE + CC-SSD):

| Dataset | Jaccard ↑ | PRAUC ↑ | F1 ↑ | DDI ↓ | Avg. #Med (GT) |
|:---|---:|---:|---:|---:|---:|
| MIMIC-III (ATC-3) | 48.89 ± 0.18 | 73.56 ± 0.15 | 64.35 ± 0.17 | 56.34 ± 0.09 | 15.72 (14.52) |
| MIMIC-IV (ATC-3) | 52.91 ± 0.11 | 77.78 ± 0.10 | 68.05 ± 0.10 | 48.17 ± 0.05 | 17.61 (17.02) |
| MIMIC-III (ATC-4) | 40.39 ± 0.19 | 66.49 ± 0.17 | 56.27 ± 0.19 | 19.74 ± 0.11 | 16.95 (16.61) |
| MIMIC-IV (ATC-4) | 47.96 ± 0.12 | 71.51 ± 0.10 | 63.60 ± 0.11 | 30.10 ± 0.04 | 20.70 (19.91) |

By adjusting the CC-SSD soft DDI penalty $\gamma$ at inference time without retraining, SafeCard-MR smoothly traces the Jaccard–DDI Pareto frontier (e.g., achieving DDI `50.65%` / `42.50%` / `21.68%` at Jaccard `48.22%` / `52.27%` / `47.06%` on MIMIC-III ATC-3, MIMIC-IV ATC-3, and MIMIC-IV ATC-4, respectively).

---

## 📖 Usage

### Installation

Clone the repository, install dependencies, and run the core unit tests (verifying orthogonal projection, CC-SSD decoding, strict target isolation, and drug permutation equivariance):

```bash
git clone https://github.com/<your-username>/SafeCard-MR.git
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

Static statistics of the four preprocessed benchmarks used in our experiments:

| Dataset | Patients | Visits | Diagnoses | Procedures | Medications | DDI Pairs | GT DDI (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| MIMIC-III (ATC-3) | 6,359 | 16,974 | 4,672 | 1,420 | 148 | 2,976 | 54.65 |
| MIMIC-III (ATC-4) | 6,359 | 16,974 | 4,672 | 1,420 | 317 | 4,879 | 32.79 |
| MIMIC-IV (ATC-3) | 8,946 | 24,100 | 11,029 | 4,810 | 158 | 3,260 | 48.72 |
| MIMIC-IV (ATC-4) | 8,946 | 24,100 | 11,029 | 4,810 | 348 | 5,895 | 28.36 |

Set the root directory of your prepared datasets (defaults to `data`):

```bash
export DATA_ROOT=/absolute/path/to/data
export PYTHON_BIN=python
```

### Training and Evaluation

1. **Train the full 6-expert pool, fit the 5-fold OOF MoE router, and export CC-SSD Pareto curves:**

   ```bash
   # Usage: bash scripts/run_dataset.sh <dataset> <device> <ddi_cap> <pareto_gammas...>
   bash scripts/run_dataset.sh mimic-iii_atc4_all cuda:0 0.197 0.0 0.10 0.20 0.30 0.40 0.55 0.75
   bash scripts/run_dataset.sh mimic-iv_atc4_all  cuda:0 0.350 0.0 0.10 0.20 0.30 0.40 0.55 0.75
   bash scripts/run_dataset.sh mimic-iii_atc3_all cuda:0 0.600 0.0 0.05 0.15 0.30 0.45 0.60 0.80 1.00
   bash scripts/run_dataset.sh mimic-iv_atc3_all  cuda:0 0.500 0.0 0.05 0.15 0.30 0.45 0.60 0.80 1.00
   ```

   Checkpoints are saved under `checkpoints/<dataset>/` and evaluation artifacts (`val_metrics.json`, `test_metrics.json`, `val_pareto.json`, `test_pareto.json`, `test_predictions.npz`, `router.pt`) under `results/<dataset>/`.

2. **Evaluate Soft-MoE or Sparse Top-4 MoE from trained checkpoints:**

   ```bash
   DATASET=mimic-iii_atc4_all DEVICE=cuda:0 DDI_CAP=0.197 bash scripts/eval_moe.sh
   DATASET=mimic-iii_atc4_all DEVICE=cuda:0 DDI_CAP=0.197 bash scripts/eval_moe_top4.sh
   ```

3. **Train a single expert directly via CLI:**

   ```bash
   python run.py train --arch v6 --data "$DATA_ROOT/mimic-iii_atc4_all" --output runs/v6_single --device cuda:0
   python run.py --help
   python moe_router.py --help
   ```

4. **Reproduce hyperparameter sensitivity and ablation studies (on `mimic-iii_atc4_all`):**

   ```bash
   python scripts/hyperparam_sweep.py        # 7 inference & routing hyperparameters
   bash scripts/run_train_sweep.sh           # 4 training & architecture hyperparameters
   bash scripts/run_all_ablations.sh         # Full MoE, CC-SSD, guidance & architecture ablations
   ```

---

## 🏗️ Project Structure

```text
SafeCard-MR/
├── src/
│   ├── data.py                  # Data loading, 4:1:1 patient splits, strictly prior-visit (j < t) history
│   ├── model.py                 # Flagship v6 denoiser (cross-attention + graph priors + continuation gate)
│   ├── experts/                 # Heterogeneous experts (v3_diag, v4_hist, v5_rank, v6_nbr)
│   ├── inference.py             # Orthogonal DDI-guided reverse diffusion and CC-SSD decoding
│   └── metrics.py               # Patient/visit Jaccard, F1, Precision, Recall, PRAUC, DDI, Count MAE
├── run.py                       # Single-expert training and evaluation CLI
├── moe_router.py                # 5-fold patient-level OOF MoE router and Pareto curve exporter
├── scripts/
│   ├── run_dataset.sh           # End-to-end 6-expert training, MoE routing, and Pareto evaluation
│   ├── eval_moe.sh              # Soft-MoE + CC-SSD evaluation
│   ├── eval_moe_top4.sh         # Sparse Top-4 MoE + CC-SSD evaluation
│   ├── hyperparam_sweep.py      # Inference and routing hyperparameter sensitivity sweep
│   ├── run_train_sweep.sh       # Training and architecture hyperparameter sweep
│   ├── eval_train_sweep.py      # Held-out CC-SSD evaluation for training sweep
│   ├── run_all_ablations.sh     # Complete ablation suite runner
│   ├── ablation_batch1.py       # MoE routing, CC-SSD, remasking, and orthogonal guidance ablations
│   └── eval_ablation_batch2.py  # Architecture, knowledge hierarchy, and loss ablations
├── tests/
│   └── test_core.py             # Unit tests for projection, CC-SSD, target isolation, and equivariance
├── requirements.txt
├── .gitignore
└── README.md
```

Datasets, checkpoints, training logs, and binary prediction dumps are excluded from Git via `.gitignore`.

**Evaluation.** The default ordered patient split uses the first two-thirds of patients for training, half of the remainder for testing, and the rest for validation (`4:1:1`), ensuring zero patient overlap across splits. The MoE router is trained exclusively on the validation split via 5-fold patient-level OOF cross-validation, and decoding hyperparameters ($\gamma, b_k$) are selected on validation OOF predictions before a single held-out test evaluation. Accuracy metrics (`jaccard`, `f1`, `prauc` via `average_precision_score`) are averaged by patient; `ddi` is computed globally over predicted medication pairs.

---

## 📄 Paper

**SafeCard-MR: Cardinality-Preserving Multi-Expert Discrete Set Diffusion for Safe Medication Recommendation**

The method description, dataset statistics, and reported results above correspond to the accompanying manuscript. Formal publication and citation metadata will be added upon acceptance.
