### Progress
I have built a hybrid framework and finished the FIM part, including ground-truth and OFAT validation. Everything is working, but I’m still hitting a few snags with HUIM.

### Access the environment

```bash
source .venv/bin/activate
# pip install -r requirements.txt
```

### Generate FIM Dataset

```bash
python generator/generate.py --config configs/config_fim_example.json
```

### Generate HUIM Dataset

```bash
python generator/generate.py --config configs/config_huim_example.json
```

### Validate Dataset

```bash
python generator/validate.py \
    --dataset datasets/fim/dataset.dat \
    --config configs/config_fim_example.json \
    --spmf /path/to/spmf.jar
```

### OFAT
```bash
# FIM
./experiments/run_fim.sh

# HUIM
./experiments/run_huim.sh

# Python
python experiments/run_ofat.py --mode fim --dimension density
```
