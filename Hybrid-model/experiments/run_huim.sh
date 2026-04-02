#!/bin/bash
# HUIM OFAT Experiments Runner
# Runs all HUIM dimensions as specified in TER_DS.md

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "=========================================="
echo "HUIM OFAT Experiments"
echo "=========================================="

# Optional: Path to SPMF jar
SPMF_JAR="${SPMF_JAR:-}"

if [ -n "$SPMF_JAR" ]; then
    SPMF_ARG="--spmf $SPMF_JAR"
else
    echo "Note: SPMF_JAR not set, using mock results"
    SPMF_ARG=""
fi

# Run all HUIM dimensions
echo ""
echo "Running HUIM experiments..."
python3 experiments/run_ofat.py --mode huim --all $SPMF_ARG

# Generate plots
echo ""
echo "Generating plots..."
python3 experiments/collect_metrics.py --mode huim

echo ""
echo "=========================================="
echo "HUIM experiments complete!"
echo "Results: experiments/results/tables/"
echo "Figures: experiments/results/figures/"
echo "=========================================="
