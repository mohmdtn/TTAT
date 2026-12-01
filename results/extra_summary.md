# Additional experiments: Tent learning-rate sensitivity and SAR

**Conditions analysed:** 80 (corruptions: 16; severities: [1, 2, 3, 4, 5]); n = 10,000 images each. Main-study Tent variant: `tent_lr0.003_post`.

**Reproduction check.** Re-running the main-study Tent configuration gives accuracies within 0.00 pp (max over conditions; mean 0.000 pp) and 100.00% identical per-image predictions on average, i.e., the pipeline reproduces the main study (small differences come from GPU non-determinism).

## Table X1. All methods on the analysed conditions

| Method | Mean acc. (%) | Mean change vs. Fixed p16 (pp) | Worst case vs. p16 (pp) | # conditions below p16 | Mean loss when below (pp) | Worst case vs. p8 (pp) | TTAT-batch minus method (pp) | TTAT-batch better / tie / worse | Significantly better / worse |
|---|---|---|---|---|---|---|---|---|---|
| Fixed p16 | 52.63 | +0.00 | +0.00 | 0 | – | -6.77 | +2.43 | 80 / 0 / 0 | 79 / 0 |
| Fixed p8 | 53.39 | +0.75 | -11.83 | 19 | -4.93 | +0.00 | +1.68 | 38 / 0 / 42 | 33 / 27 |
| Uniform Ens. | 54.57 | +1.94 | +0.09 | 0 | – | -3.02 | +0.50 | 69 / 0 / 11 | 52 / 4 |
| **TTAT-batch (ours)** | 55.07 | +2.43 | +0.21 | 0 | – | -2.15 | – | – | – |
| Tent, main study (0.003, post) | 54.10 | +1.47 | -21.02 | 6 | -12.56 | -24.09 | +0.97 | 45 / 0 / 35 | 30 / 26 |
| Tent lr=0.0001, post-update prediction | 52.72 | +0.08 | -1.66 | 21 | -0.27 | -6.76 | +2.35 | 80 / 0 / 0 | 78 / 0 |
| Tent lr=0.0001, pre-update prediction | 52.72 | +0.08 | -1.65 | 21 | -0.26 | -6.77 | +2.35 | 80 / 0 / 0 | 78 / 0 |
| Tent lr=0.0003, post-update prediction | 52.83 | +0.19 | -5.26 | 18 | -0.80 | -8.33 | +2.24 | 78 / 0 / 2 | 77 / 0 |
| Tent lr=0.0003, pre-update prediction | 52.82 | +0.19 | -5.21 | 17 | -0.84 | -8.28 | +2.24 | 78 / 0 / 2 | 77 / 0 |
| Tent lr=0.001, post-update prediction | 53.51 | +0.88 | -15.80 | 6 | -5.54 | -18.87 | +1.55 | 64 / 0 / 16 | 59 / 13 |
| Tent lr=0.001, pre-update prediction | 53.50 | +0.87 | -15.77 | 6 | -5.52 | -18.84 | +1.57 | 64 / 0 / 16 | 59 / 13 |
| Tent lr=0.003, post-update prediction | 54.10 | +1.47 | -21.02 | 6 | -12.56 | -24.09 | +0.97 | 45 / 0 / 35 | 30 / 26 |
| Tent lr=0.003, pre-update prediction | 54.09 | +1.46 | -20.93 | 6 | -12.50 | -24.00 | +0.98 | 47 / 0 / 33 | 32 / 26 |
| SAR, post-update prediction | 53.89 | +1.26 | -17.89 | 8 | -5.43 | -20.96 | +1.17 | 60 / 0 / 20 | 49 / 17 |
| SAR, pre-update prediction (original protocol) | 53.88 | +1.25 | -17.82 | 8 | -5.41 | -20.89 | +1.19 | 59 / 1 / 20 | 49 / 16 |

**Does any variant match TTAT-batch on BOTH mean accuracy and worst case vs. Fixed p16?** No.

## Tent learning-rate sensitivity (post-update prediction)

- Highest mean accuracy among the Tent learning rates: **Tent lr=0.003, post-update prediction**: 54.10% (TTAT-batch: 55.07%).
- Smallest worst case against Fixed p16: **Tent lr=0.0001, post-update prediction**: -1.66 pp, with 21 conditions below p16 (TTAT-batch: +0.21 pp, 0).
- Number of conditions below the unadapted Fixed p16 as the learning rate grows: lr 0.0001: 21, lr 0.0003: 18, lr 0.001: 6, lr 0.003: 6.

## Family-level means

| Family | Fixed p8 | Fixed p16 | TTAT-batch (ours) | Tent, main study (0.003, post) | SAR, post-update prediction |
|---|---|---|---|---|---|
| noise (15 cond.) | 45.19 | 48.16 | 52.43 | 48.05 | 49.37 |
| blur (25 cond.) | 54.93 | 53.46 | 55.61 | 57.21 | 56.37 |
| weather (15 cond.) | 54.78 | 52.39 | 54.61 | 51.50 | 51.53 |
| digital (25 cond.) | 55.92 | 54.64 | 56.38 | 56.18 | 55.55 |

## SAR diagnostics

Mean fraction of samples passing the reliability filter: 51.3%; conditions in which the recovery mechanism reset the model at least once: 2 of 80 (total resets 3).
