#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${DATASET:-mimic-iii_atc4_all}"
exec "${PYTHON_BIN:-python}" -u moe_router.py \
  --data "${DATA_ROOT:-data}/${DATASET}" \
  --ckpt-dir "checkpoints/${DATASET}" \
  --output "${OUTPUT_DIR:-results/${DATASET}/top4_moe}" \
  --device "${DEVICE:-cuda:1}" \
  --top-k 4 --eta 0.2 --blend 0.9 --ddi-cap "${DDI_CAP:-0.197}" --top-m 72 --solver-seconds 1.0 --workers 8 --run-test "$@"
