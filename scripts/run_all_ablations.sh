#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON_BIN:-python}"
DATA="${DATA_ROOT:-data}/mimic-iii_atc4_all"
BASE=runs/mimic-iii_atc4_all/ablation_train
OUT=results/mimic-iii_atc4_all/ablation
rm -rf "$BASE"
mkdir -p "$BASE" "$OUT"

export DL_WORKERS=0
export EVAL_EVERY=4
COMMON="--data $DATA --arch v6 --epochs 24 --patience 8 --batch-size 256 --eval-batch-size 256 --dim 256 --code-dim 128 --cross-layers 2 --heads 8 --layers 3 --steps 16 --dropout 0.30 --code-drop 0.15 --hist-drop 0.05 --lr 1.5e-3 --weight-decay 2e-2 --jaccard-weight 0.45 --count-weight 0.03 --zlpr-weight 0.0 --ema-decay 0.97 --eta 0.2 --gamma 0.40 --blend 0.9 --remask --remask-mode conflict --unmask-mode random --amp --fast-val-decode --seed 42"

echo "[$(date +%H:%M:%S)] Launching 3-GPU parallel ablations (Batch 1 on cuda:0, Batch 2 on cuda:1 & cuda:2)..."

(
  $PY -u scripts/ablation_batch1.py > "$OUT/batch1.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE Batch 1 (cuda:0)"
) &
PID0=$!

(
  ABLATE_NO_DRUG_GRAPH=1 $PY -u run.py train --version wo_drug_graph --output "$BASE/wo_drug_graph" --device cuda:1 $COMMON > "$BASE/wo_drug_graph.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE wo_drug_graph (cuda:1)"
  ABLATE_NO_ICD_HIER=1 $PY -u run.py train --version wo_icd_hier --output "$BASE/wo_icd_hier" --device cuda:1 $COMMON > "$BASE/wo_icd_hier.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE wo_icd_hier (cuda:1)"
) &
PID1=$!

(
  ABLATE_NO_ATC_HIER=1 $PY -u run.py train --version wo_atc_hier --output "$BASE/wo_atc_hier" --device cuda:2 $COMMON > "$BASE/wo_atc_hier.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE wo_atc_hier (cuda:2)"
  $PY -u run.py train --version train_ddi_loss --output "$BASE/train_ddi_loss" --device cuda:2 $COMMON --ddi-weight 0.5 --ddi-target 0.16 > "$BASE/train_ddi_loss.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE train_ddi_loss (cuda:2)"
) &
PID2=$!

wait $PID0
wait $PID1
wait $PID2

echo "[$(date +%H:%M:%S)] Evaluating Batch 2 checkpoints with exact CC-SSD..."
$PY -u scripts/eval_ablation_batch2.py > "$OUT/batch2.log" 2>&1
echo "[$(date +%H:%M:%S)] ALL ABLATIONS DONE!"
