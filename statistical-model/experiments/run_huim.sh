#!/usr/bin/env bash

# Simple wrapper to generate and validate a HUIM dataset
# using the statistical-model/generator HUIM tools.

set -e

cd "$(dirname "$0")/../generator"

# 1. Create example HUIM config (if not already present)
python3 generate_huim.py --create-configs

# 2. Generate HUIM dataset
python3 generate_huim.py --config config_huim_example.json --output ../datasets/huim/mydata_huim.dat

# 3. Validate HUIM dataset
python3 validate_huim.py \
  --dataset ../datasets/huim/mydata_huim.dat \
  --ground-truth ../datasets/huim/mydata_huim_groundtruth.json

echo "HUIM experiment completed. Dataset and ground truth are in datasets/huim/"

