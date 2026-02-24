python validate.py --config config_fim_example.json --data dataset_fim.dat --steps 1 2
=== Step 1 — Structural validation ===
| Measure | Requested | Actual | Relative error | Acceptable | Pass |
|---|---:|---:|---:|---:|:---:|
| |D| | 1000 | 1000 | 0.0000 | < 0.01 | ✅ |
| |I| | 200 | 200 | 0.0000 | < 0.05 | ✅ |
| l̄ | 8.00 | 8.49 | 0.0610 | < 0.10 | ✅ |
| ρ | 0.0400 | 0.0424 | 0.0610 | < 0.15 | ✅ |
RESULT: PASS ✅

=== Step 2 — Statistical validation ===
* Estimated tail alpha (heuristic MLE): 2.9373958541860348  (xmin=0.059)  target range (1.5, 3.0)
* Tx length skewness: 5.720135591824559  (must be > 1.0)
Plots: ['results_validation\\step2\\step2_item_support_ccdf.png', 'results_validation\\step2\\step2_tx_length_hist.png']
RESULT: PASS ✅

=== OVERALL RESULT === PASS ✅