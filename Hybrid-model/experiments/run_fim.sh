#!/bin/bash
# FIM OFAT Experiments Runner
# Runs all FIM dimensions as specified in TER_DS.md

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "=========================================="
echo "FIM OFAT Experiments"
echo "=========================================="

# Optional: Path to SPMF jar
SPMF_JAR="${SPMF_JAR:-}"

if [ -n "$SPMF_JAR" ]; then
    SPMF_ARG="--spmf $SPMF_JAR"
else
    echo "Note: SPMF_JAR not set, using mock results"
    SPMF_ARG=""
fi

# Run all FIM dimensions
echo ""
echo "Running FIM experiments..."
python experiments/run_ofat.py --mode fim --all $SPMF_ARG

# Generate plots
echo ""
echo "Generating plots..."
python experiments/collect_metrics.py --mode fim

echo ""
echo "=========================================="
echo "FIM experiments complete!"
echo "Results: experiments/results/tables/"
echo "Figures: experiments/results/figures/"
echo "=========================================="
