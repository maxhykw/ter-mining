#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash experiments/run_huim.sh <spmf.jar> <huim_root_dir> <results_root>"
  exit 1
fi

SPMF_JAR="$1"
HUIM_ROOT="$2"
RESULTS_ROOT="$3"

mkdir -p "$RESULTS_ROOT"

find "$HUIM_ROOT" -name "*_groundtruth.json" | sort | while read -r GT; do
  DATASET="${GT%_groundtruth.json}.dat"
  PROFITS="${GT%_groundtruth.json}_profits.txt"
  REL_PATH=$(python3 - "$GT" "$HUIM_ROOT" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).relative_to(Path(sys.argv[2])).parent)
PY
)
  OUT_DIR="$RESULTS_ROOT/$REL_PATH"
  mkdir -p "$OUT_DIR"
  python3 validate.py \
    --dataset "$DATASET" \
    --groundtruth "$GT" \
    --profits "$PROFITS" \
    --output-dir "$OUT_DIR" \
    --spmf-jar "$SPMF_JAR" \
    --huim-algorithms HUI-Miner FHM
  echo "Validated $DATASET"
done

python3 experiments/collect_metrics.py \
  --root "$RESULTS_ROOT" \
  --output-csv "$RESULTS_ROOT/huim_metrics.csv" \
  --figure-dir "$RESULTS_ROOT/figures"
