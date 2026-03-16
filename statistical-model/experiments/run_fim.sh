#!/usr/bin/env bash

# Simple wrapper to generate and validate a FIM dataset
# using the statistical-model/generator FIM tools.

set -e

cd "$(dirname "$0")/../generator"

# 1. Create example FIM config (if not already present)
python3 generate_fim.py --create-configs

# 2. Generate FIM dataset
python3 generate_fim.py --config config_fim_example.json --output ../datasets/fim/mydata.dat

# 3. Validate FIM dataset
python3 validate_fim.py \
  --dataset ../datasets/fim/mydata.dat \
  --ground-truth ../datasets/fim/mydata_groundtruth.json

echo "FIM experiment completed. Dataset and ground truth are in datasets/fim/"