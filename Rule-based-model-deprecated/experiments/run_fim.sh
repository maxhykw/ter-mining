#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash experiments/run_fim.sh <spmf.jar> <fim_root_dir> <results_root>"
  exit 1
fi

SPMF_JAR="$1"
FIM_ROOT="$2"
RESULTS_ROOT="$3"

mkdir -p "$RESULTS_ROOT"

find "$FIM_ROOT" -name "*_groundtruth.json" | sort | while read -r GT; do
  DATASET="${GT%_groundtruth.json}.dat"
  REL_PATH=$(python3 - "$GT" "$FIM_ROOT" <<'PY'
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
    --output-dir "$OUT_DIR" \
    --spmf-jar "$SPMF_JAR" \
    --fim-algorithms FPGrowth_itemsets Eclat
  echo "Validated $DATASET"
done

python3 experiments/collect_metrics.py \
  --root "$RESULTS_ROOT" \
  --output-csv "$RESULTS_ROOT/fim_metrics.csv" \
  --figure-dir "$RESULTS_ROOT/figures"
