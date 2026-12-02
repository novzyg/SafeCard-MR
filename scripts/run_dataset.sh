#!/usr/bin/env bash
set -euo pipefail
DATASET="$1"
DEVICE="$2"
DDI_CAP="$3"
shift 3
PARETO_GAMMAS=("$@")

cd "$(dirname "$0")/.."
PY="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_ROOT:-data}/${DATASET}"
RUN_BASE="runs/${DATASET}"
CKPT_DIR="checkpoints/${DATASET}"
RES_DIR="results/${DATASET}"
mkdir -p "$RUN_BASE" "$CKPT_DIR" "$RES_DIR"

COMMON="--data $DATA_DIR --device $DEVICE --epochs 45 --patience 10 --batch-size 192 --eval-batch-size 256 --heads 8 --layers 3 --steps 16 --weight-decay 2e-2 --count-weight 0.03 --ema-decay 0.97 --eta 0.3 --gamma 0.20 --blend 0.85 --remask --remask-mode conflict --unmask-mode random --amp --fast-val-decode"

echo "========== [$DATASET] Stage 1/6: v3_diag =========="
$PY -u run.py train --version v3_diag --arch v3 --output "$RUN_BASE/v3_diag" $COMMON --dim 256 --code-dim 128 --dropout 0.35 --code-drop 0.20 --lr 1.2e-3 --jaccard-weight 0.40 --zlpr-weight 0.0 --seed 42
cp "$RUN_BASE/v3_diag/best_prauc.pt" "$CKPT_DIR/v3_diag.pt"

echo "========== [$DATASET] Stage 2/6: v4_hist1 =========="
$PY -u run.py train --version v4_hist1 --arch v4 --output "$RUN_BASE/v4_hist1" $COMMON --dim 256 --code-dim 128 --dropout 0.35 --code-drop 0.20 --hist-drop 0.15 --lr 1.2e-3 --jaccard-weight 0.40 --zlpr-weight 0.0 --seed 42
cp "$RUN_BASE/v4_hist1/best_prauc.pt" "$CKPT_DIR/v4_hist1.pt"

echo "========== [$DATASET] Stage 3/6: v4_hist2 =========="
$PY -u run.py train --version v4_hist2 --arch v4 --output "$RUN_BASE/v4_hist2" $COMMON --dim 256 --code-dim 128 --dropout 0.35 --code-drop 0.20 --hist-drop 0.20 --lr 1.2e-3 --jaccard-weight 0.40 --zlpr-weight 0.0 --seed 2026
cp "$RUN_BASE/v4_hist2/best_prauc.pt" "$CKPT_DIR/v4_hist2.pt"

echo "========== [$DATASET] Stage 4/6: v5_rank1 =========="
$PY -u run.py train --version v5_rank1 --arch v5 --output "$RUN_BASE/v5_rank1" $COMMON --dim 256 --code-dim 128 --dropout 0.35 --code-drop 0.20 --hist-drop 0.08 --lr 1.2e-3 --jaccard-weight 0.45 --zlpr-weight 0.08 --seed 42
cp "$RUN_BASE/v5_rank1/best_prauc.pt" "$CKPT_DIR/v5_rank1.pt"

echo "========== [$DATASET] Stage 5/6: v6_nbr1 =========="
$PY -u run.py train --version v6_nbr1 --arch v6 --output "$RUN_BASE/v6_nbr1" $COMMON --dim 256 --code-dim 128 --dropout 0.30 --code-drop 0.15 --hist-drop 0.05 --lr 1.2e-3 --jaccard-weight 0.45 --zlpr-weight 0.0 --seed 42
cp "$RUN_BASE/v6_nbr1/best_prauc.pt" "$CKPT_DIR/v6_nbr1.pt"

echo "========== [$DATASET] Stage 6/6: v6_nbr2 =========="
$PY -u run.py train --version v6_nbr2 --arch v6 --output "$RUN_BASE/v6_nbr2" $COMMON --dim 320 --code-dim 160 --dropout 0.30 --code-drop 0.15 --hist-drop 0.05 --lr 1.0e-3 --jaccard-weight 0.45 --zlpr-weight 0.0 --seed 2026
cp "$RUN_BASE/v6_nbr2/best_prauc.pt" "$CKPT_DIR/v6_nbr2.pt"

echo "========== [$DATASET] MoE Router (Soft-MoE) + Exact MILP Pareto =========="
$PY -u moe_router.py --data "$DATA_DIR" --ckpt-dir "$CKPT_DIR" --output "$RES_DIR/soft_moe" --device "$DEVICE" --eta 0.2 --blend 0.9 --ddi-cap "$DDI_CAP" --top-m 72 --solver-seconds 1.0 --workers 8 --pareto-gammas "${PARETO_GAMMAS[@]}" --run-test

echo "========== [$DATASET] MoE Router (Top-3 Sparse) + Exact MILP Pareto =========="
$PY -u moe_router.py --data "$DATA_DIR" --ckpt-dir "$CKPT_DIR" --output "$RES_DIR/top3_moe" --device "$DEVICE" --top-k 3 --eta 0.2 --blend 0.9 --ddi-cap "$DDI_CAP" --top-m 72 --solver-seconds 1.0 --workers 8 --pareto-gammas "${PARETO_GAMMAS[@]}" --run-test

echo "========== [$DATASET] ALL DONE! =========="
