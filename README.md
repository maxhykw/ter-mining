# TER – Data Science 2025/2026  
## Synthetic Data Generation for Pattern Mining

This repository contains the material related to the TER (Travail d’Études et de Recherche) carried out during the academic year 2025–2026.

## Repository Content

- 📄 **TER Topic Sheet**  
  The official TER description (context, objectives, methodology, and expected outcomes) is available in the repository.

- 📊 **Presentation Slides**  
  The slides used to present the TER topic and project overview are also included.

## Project Overview

The TER focuses on the generation of synthetic datasets for pattern mining using generative AI techniques, in particular Large Language Models (LLMs). The goal is to study existing methods, design a simple generation tool based on user-defined parameters, and produce well-organized synthetic datasets for experimental evaluation.



## Academic Context

- Degree: Master 1 – Data Science  
- Year: 2025/2026  
- Supervisor: Nadjib Lazaar  
- Institution: Université Paris-Saclay

## Notes

This repository will be progressively updated during the TER with additional material, results, and documentation.

# Hybrid Synthetic Transactional Data Generator

A configurable synthetic dataset generator for pattern mining research (FIM and HUIM), using a **Hybrid architecture**: LLM for semantic framing + statistical model for distribution control.

---

## Project Status

### Completed
- Hybrid generation pipeline (FIM + HUIM)
- LLM-based item name and co-occurrence generation
- **LLM-based ground-truth pattern generation** (automatic, with manual override priority)
- Statistical model with power-law item frequencies and right-skewed transaction lengths
- Pattern embedding with transaction pool exhaustion check
- Four-step validation pipeline:
  - Step 1: Structural validation (|D|, |I|, l, ρ)
  - Step 2: Statistical validation (power-law α, skewness, 80/20 rule)
  - Step 3: Ground-truth validation — two layers:
    - Support accuracy check (`|actual - target| < 0.05`) — no SPMF needed
    - Recall ≥ 0.80 via FP-Growth — requires SPMF
  - Step 4: OFAT experimental study
- HUIM utility structure (profit table, quantity assignment, decoupling)
- SPMF integration (FP-Growth, HUI-Miner)

### Known Limitations / In Progress
- HUIM validation still has edge cases under investigation
- OFAT curves for HUIM dimensions not yet fully generated

---

## Project Architecture

```
Hybrid-model/
├── generator/
│   ├── generate.py              # Main entry point
│   ├── validate.py              # Validation entry point
│   ├── config.py                # Config loading and dataclasses
│   ├── llm_client.py            # OpenAI / DeepSeek / Gemini API client
│   ├── semantic_engine.py       # LLM: item names, co-occurrence, pattern generation
│   ├── statistical_model.py     # Power-law frequencies + skewed lengths
│   ├── pattern_embedder.py      # Ground-truth pattern embedding
│   ├── transaction_assembler.py # Core assembly engine
│   ├── huim_generator.py        # HUIM utility structure
│   ├── validator.py             # Four-step validation logic
│   └── utils/
│       ├── distributions.py     # Power-law, skewness, 80/20 utilities
│       ├── spmf_formatter.py    # SPMF format read/write
│       ├── spmf_runner.py       # SPMF algorithm runner + recall computation
│       └── plotting.py          # Validation plots
│
├── configs/
│   ├── api_keys.yaml            # API keys (fill in before use)
│   ├── config_fim_example.json  # FIM config (LLM pattern generation enabled)
│   └── config_huim_example.json # HUIM config (manual ground-truth)
│
├── datasets/
│   ├── fim/                     # Generated FIM datasets
│   └── huim/                    # Generated HUIM datasets
│
├── experiments/
│   ├── run_fim.sh               # Automated FIM OFAT experiments
│   ├── run_huim.sh              # Automated HUIM OFAT experiments
│   ├── run_ofat.py              # OFAT experiment script
│   ├── collect_metrics.py       # Metric collection
│   └── results/
│       ├── figures/             # Trend curves (PNG)
│       └── tables/              # CSV results
│
├── lib/
│   └── spmf.jar                 # SPMF library

```

### Generation Pipeline

```
config.json
    ↓
[1] SemanticEngine     →  LLM generates item names + co-occurrence pairs
    ↓
[1.5] generate_patterns()
                       →  If groundtruth=[] and generate_patterns=true:
                          LLM generates patterns from item names
                          (skipped if groundtruth is manually set)
    ↓
[2] StatisticalModel   →  Power-law frequencies (shuffled) + skewed lengths
    ↓
[3] PatternEmbedder    →  Assigns transactions to patterns (pool check)
    ↓
[4] TransactionAssembler → Generates transactions by sampling
    ↓
[5] embed_patterns()   →  Forces pattern items into assigned transactions
    ↓
[6] HUIMGenerator      →  (HUIM only) Adds profits + quantities + decoupling
    ↓
.dat + profits.txt + groundtruth.json + metadata.json
```

---

## Setup

```bash
source .venv/bin/activate
# pip install -r requirements.txt
```

Fill in your API key in `configs/api_keys.yaml`:
```yaml
deepseek:
  api_key: "your-key-here"
  base_url: "https://api.deepseek.com/v1"
  model: "deepseek-chat"
```

---

## Usage

### Generate FIM Dataset

LLM generates ground-truth patterns automatically (groundtruth is empty in config):
```bash
python generator/generate.py --config configs/config_fim_example.json
```

With a custom output name:
```bash
python generator/generate.py --config configs/config_fim_example.json --output datasets/fim/my_dataset
```

Without LLM (mock mode, for testing):
```bash
python generator/generate.py --config configs/config_fim_example.json --mock
```

### Generate HUIM Dataset

```bash
python generator/generate.py --config configs/config_huim_example.json
```

### Validate Dataset

```bash
# With SPMF (full validation including Recall)
python generator/validate.py \
    --dataset datasets/fim/test/my_dataset.dat \
    --config configs/config_fim_example.json \
    --spmf lib/spmf.jar

# Without SPMF (Step 1 + Step 2 + support accuracy only)
python generator/validate.py \
    --dataset datasets/fim/test/my_dataset.dat \
    --config configs/config_fim_example.json
```

### OFAT Experiments

```bash
# FIM
./experiments/run_fim.sh

# HUIM
./experiments/run_huim.sh

# Single dimension
python experiments/run_ofat.py --mode fim --dimension density
```

---

## Configuration

### Ground-truth patterns: two modes

**Mode A — LLM generates patterns automatically:**
```json
{
  "groundtruth": [],
  "llm": {
    "generate_names": true,
    "generate_patterns": true,
    "num_patterns": 5,
    "print_patterns_with_names": true
  }
}
```

**Mode B — Manual patterns (LLM ignored for patterns):**
```json
{
  "groundtruth": [
    {"itemset": [3, 17, 42], "target_support": 0.25},
    {"itemset": [5, 99],     "target_support": 0.10}
  ],
  "llm": {
    "generate_names": true,
    "generate_patterns": false
  }
}
```

Manual groundtruth always takes priority over LLM generation.

### Key parameters

| Parameter | Description | Typical range |
|---|---|---|
| `num_transactions` | Number of transactions | 100 – 100000 |
| `num_items` | Vocabulary size | 20 – 5000 |
| `avg_length` | Average transaction length | 2 – 30 |
| `density` | ρ = total items / (\|D\| × \|I\|) | 0.001 – 0.4 |
| `noise_ratio` | Fraction of transactions with no pattern | 0 – 0.6 |
| `pattern_overlap` | Fraction of shared items across patterns | 0 = disjoint |



## Backend

```bash
pip install -r requirements.txt

# Run from the project root (Hybrid-model/)
uvicorn backend.main:app --reload --port 8000

```
- Swagger UI: <http://localhost:8000/docs>
- ReDoc:       <http://localhost:8000/redoc>



## Frontend

- Node.js ≥ 18  
- The backend must be running on port 8000 (see `backend/README.md`)

### 1. Install dependencies

```bash
cd frontend
npm install
```

### 2. Start the development server

```bash
npm run dev
```

The app is available at <http://localhost:5173>.