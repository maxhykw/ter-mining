# Rule-Based Synthetic Transactional Data Generator

This package implements the **rule-based branch** of TER project on synthetic transactional data generation.
The model follows the strategy assigned in the project brief:

- define **seed itemsets** as planted patterns,
- build transactions by **expansion** around those seeds,
- inject **controlled noise**,
- keep **strong ground-truth control**,
- accept that semantic realism is lower than in LLM-based or hybrid approaches.

The implementation covers both **FIM** and **HUIM** datasets and is designed to match the PDF requirements as closely as possible:

1. configurable structural parameters,
2. explicit ground-truth planting,
3. SPMF-compatible output,
4. automated structural and statistical validation,
5. optional SPMF-based recoverability checks,
6. OFAT dataset generation.

## Repository layout

```text
project-ter/
  generator/
    __init__.py
    config_loader.py
    config_fim_example.json
    config_huim_example.json
    distributions.py
    huim.py
    io_utils.py
    mining_eval.py
    patterns.py
    stats.py
    transactions.py
  experiments/
    collect_metrics.py
    run_fim.sh
    run_huim.sh
  results/
    figures/
    tables/
  datasets/
    fim/
    huim/
  build_ofat.py
  generate.py
  validate.py
  README.md
```

## Design overview

### 1. Seed itemsets
The generator starts from planted patterns (seed itemsets). You can either:

- provide them explicitly in `ground_truth`, or
- let the generator create them automatically with `pattern_generation.auto_generate = true`.

Each pattern has:

- an itemset,
- a target support,
- an expansion pool,
- an expansion strength.

### 2. Transaction construction by expansion
For each planted pattern, the generator first allocates a target number of transactions.
Those transactions receive the seed itemset as mandatory content.
Then the generator expands the transaction with:

- pattern-specific correlated items from the expansion pool,
- additional background items sampled from a Zipf-like popularity distribution.

This creates non-uniform co-occurrence rather than purely random filling.

### 3. Controlled noise
A configurable `noise_ratio` reserves a fraction of transactions that contain **no planted pattern**.
Noise transactions are built from the background distribution and are repaired if they accidentally complete a planted itemset.

### 4. Support calibration
After generation, the code measures the support of every planted pattern and repairs accidental over-support when needed.
The goal is to keep measured support close to the requested target.

### 5. HUIM extension
For HUIM, the generator adds:

- a global profit table,
- per-transaction quantities,
- utility calibration for planted HUIs,
- optional decoupling between frequency and utility.

The implementation explicitly supports three HUIM roles:

- `rare_high_utility`
- `frequent_high_utility`
- `frequent_low_utility`

This makes it possible to create non-trivial decoupling tables.

## Important modeling note: density vs average length

For binary transactional data,

```text
rho = total_items / (|D| * |I|) = average_length / |I|
```

So `density` and `avg_length` are not fully independent.
This implementation treats them as a **consistency pair**:

- if you change `avg_length`, `density` should match `avg_length / num_items`,
- if you change `density`, `avg_length` should match `density * num_items`.

The config loader validates this relation and raises an error if the inconsistency is too large.

## Input configuration

### FIM example
Use:

```bash
python3 generate.py --config generator/config_fim_example.json
```

### HUIM example
Use:

```bash
python3 generate.py --config generator/config_huim_example.json
```

## Output files

### FIM
For a FIM config, the generator writes:

- `dataset_name.dat`
- `dataset_name_groundtruth.json`
- `dataset_name_resolved_config.json`

### HUIM
For a HUIM config, the generator additionally writes:

- `dataset_name_profits.txt`

## File formats

### FIM / SPMF transaction format
One transaction per line, items sorted increasingly, integers separated by spaces:

```text
1 5 17 42
3 8 57
```

### HUIM / SPMF utility format
One transaction per line in the form:

```text
items:transaction_utility:item_utilities
```

Example:

```text
3 5 42:97:12 35 50
```

The utility values follow the same item order as the item list.

## Validation workflow

### Structural validation
Run:

```bash
python3 validate.py --config generator/config_fim_example.json --output-dir results/fim_validation --repeat 5
```

or for HUIM:

```bash
python3 validate.py --config generator/config_huim_example.json --output-dir results/huim_validation --repeat 5
```

The validator reports:

- actual vs requested `|D|`, `|I|`, average length, density,
- total utility and profit-table integrity for HUIM,
- reproducibility statistics when `--repeat >= 5`.

### Statistical validation
The validator automatically creates:

- log-log support plot,
- transaction length histogram,
- co-occurrence heatmap,
- profit and utility concentration curves for HUIM.

### SPMF-based ground-truth validation
If you have `spmf.jar`, add `--spmf-jar`:

```bash
python3 validate.py \
  --config generator/config_fim_example.json \
  --output-dir results/fim_validation_spmf \
  --spmf-jar /path/to/spmf.jar
```

For FIM this runs FP-Growth and Eclat.
For HUIM this runs HUI-Miner and FHM.

## OFAT generation

Generate one whole OFAT tree:

```bash
python3 build_ofat.py --config generator/config_fim_example.json --output-root datasets/fim/ofat
```

Or generate only one dimension:

```bash
python3 build_ofat.py \
  --config generator/config_huim_example.json \
  --dimension decouple_ratio \
  --output-root datasets/huim/ofat
```

### OFAT convention used here
Because `density = avg_length / |I|`, some dimensions are mathematically coupled.
The OFAT builder therefore uses the following rule:

- varying `density` recomputes `avg_length`,
- varying `avg_length` recomputes `density`,
- varying `vocabulary` keeps `avg_length` fixed and recomputes `density`.

This keeps the generated datasets internally consistent even when the theoretical experimental factors are linked.

## Batch experiment helpers

After building dataset series, you can run validation over all datasets with SPMF.

### FIM batch

```bash
bash experiments/run_fim.sh /path/to/spmf.jar datasets/fim/ofat results/fim_batch
```

### HUIM batch

```bash
bash experiments/run_huim.sh /path/to/spmf.jar datasets/huim/ofat results/huim_batch
```

Then aggregate metrics into CSV and trend figures:

```bash
python3 experiments/collect_metrics.py \
  --root results/fim_batch \
  --output-csv results/tables/fim_metrics.csv \
  --figure-dir results/figures
```

## Limitations

This is intentionally a **rule-based** generator, so its strengths and weaknesses are clear:

### Strengths
- very good control over planted patterns,
- easy support calibration,
- explicit noise management,
- easy reproducibility,
- direct compatibility with FIM and HUIM validation.

### Weaknesses
- no semantic interpretation of items,
- weaker realism than narrative or hybrid generators,
- overlap and co-occurrence are engineered rather than naturally emerging.

That trade-off is acceptable for this TER role because the goal of this component is **ground-truth reliability**, not semantic richness.

## Included demo artifacts

The package already contains:

- demo FIM and HUIM datasets under `datasets/`,
- one example FIM validation report under `results/fim_validation_example/`,
- one example HUIM validation report under `results/huim_validation_example/`.

These files are optional examples; you can regenerate everything from the JSON configs.

## Recommended usage order

1. Start with `config_fim_example.json`.
2. Run `generate.py`.
3. Run `validate.py --repeat 5`.
4. Check the figures and structural metrics.
5. Add `--spmf-jar` once SPMF is available.
6. Scale to OFAT studies with `build_ofat.py`.
