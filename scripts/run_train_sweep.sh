#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON_BIN:-python}"
DATA="${DATA_ROOT:-data}/mimic-iii_atc4_all"
BASE=runs/mimic-iii_atc4_all/train_sweep
OUT=results/mimic-iii_atc4_all/hyperparam_sweep
rm -rf "$BASE"
mkdir -p "$BASE" "$OUT"

export DL_WORKERS=0
export EVAL_EVERY=4
COMMON="--data $DATA --arch v6 --epochs 24 --patience 8 --batch-size 256 --eval-batch-size 256 --heads 8 --layers 3 --steps 16 --dropout 0.30 --code-drop 0.15 --hist-drop 0.05 --lr 1.5e-3 --weight-decay 2e-2 --zlpr-weight 0.0 --ema-decay 0.97 --eta 0.2 --gamma 0.40 --blend 0.9 --remask --remask-mode conflict --unmask-mode random --amp --fast-val-decode --seed 42"

run_one() {
  local name="$1"
  shift
  echo "[$(date +%H:%M:%S)] START $name"
  $PY -u run.py train --version "$name" --output "$BASE/$name" --device cuda:0 $COMMON "$@" > "$BASE/${name}.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE  $name"
}

run_one baseline  --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.45 --count-weight 0.03
run_one jac_0.0   --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.00 --count-weight 0.03
run_one jac_0.2   --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.20 --count-weight 0.03
run_one jac_0.8   --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.80 --count-weight 0.03
run_one count_0.0 --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.45 --count-weight 0.00
run_one count_0.2 --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.45 --count-weight 0.20
run_one count_1.0 --dim 256 --code-dim 128 --cross-layers 2 --jaccard-weight 0.45 --count-weight 1.00
run_one cross_0   --dim 256 --code-dim 128 --cross-layers 0 --jaccard-weight 0.45 --count-weight 0.03
run_one cross_1   --dim 256 --code-dim 128 --cross-layers 1 --jaccard-weight 0.45 --count-weight 0.03
run_one cross_3   --dim 256 --code-dim 128 --cross-layers 3 --jaccard-weight 0.45 --count-weight 0.03
run_one dim_128   --dim 128 --code-dim 64  --cross-layers 2 --jaccard-weight 0.45 --count-weight 0.03
run_one dim_192   --dim 192 --code-dim 96  --cross-layers 2 --jaccard-weight 0.45 --count-weight 0.03
run_one dim_320   --dim 320 --code-dim 160 --cross-layers 2 --jaccard-weight 0.45 --count-weight 0.03

echo "[$(date +%H:%M:%S)] All 13 models trained! Running CC-SSD evaluation..."
$PY -u scripts/eval_train_sweep.py > "$OUT/train_sweep_eval.log" 2>&1
echo "[$(date +%H:%M:%S)] ALL DONE!"
