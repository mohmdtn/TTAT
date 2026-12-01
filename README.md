# TTAT: Test-Time Adaptive Tokenization

Code, results and figures for the paper **"Test-Time Adaptive Tokenization: Reconfiguring Patch Granularity for Gradient-Free Domain Adaptation in Vision Transformers"** (manuscript under review).

![TTAT overview](figures/fig1_architecture.png)

**Idea.** A Vision Transformer fixes its patch size at design time. TTAT trains **one** transformer encoder, once and offline, to work at several patch sizes (8, 16, 32) with shared weights (sandwich rule). At test time a lightweight **Granularity Controller** re-weights the three branches for each test batch from their smoothed predictive entropy. It uses no labels, no backward pass and no parameter update.

## Main results

CIFAR-100-C, 16 corruptions x 5 severities = 80 test conditions, 10,000 images each (backbone: ViT with embedding dimension 384, depth 12, input 96 x 96, 22.9 M parameters, one training run).

| Method | Mean accuracy (%) | Worst case vs. Fixed p16 (pp) |
|---|---|---|
| Fixed p16 (default patch size) | 52.63 | 0.00 |
| Fixed p8 (best single branch) | 53.39 | -11.83 |
| Uniform ensemble of the three branches | 54.57 | +0.09 |
| Tent (learning rate tuned on validation corruptions) | 54.10 | -21.02 |
| SAR (learning rate tuned on validation corruptions) | 53.89 | -17.89 |
| **TTAT-batch (ours)** | **55.07** | **+0.21** |

What the results do and do not show (see the paper for details):

- The best granularity depends on the corruption: patch 8 is not the most accurate branch in 22 of 80 conditions, and a per-sample oracle over the branches exceeds the best single branch by 7.8 points.
- TTAT-batch has the highest mean accuracy, but it is the best of {Fixed p8, Fixed p16, uniform ensemble, Tent, TTAT-batch} in only 11 of 80 conditions. Tent is better on blur corruptions and at moderate severities.
- Its distinguishing property is a bounded downside: it never fell below the default patch-16 model, while tuned Tent and SAR did in 6 and 8 conditions.
- A per-sample variant of the controller does not exploit the oracle headroom, and TTAT costs about 1.8 times the compute of Tent.
- Limitations: one benchmark (CIFAR-100-C, upsampled from 32 x 32), one backbone, one training run, Tent and SAR as the only gradient-based baselines.

## Repository layout

```
ttat/                      package: model, controller, Tent and SAR baselines
  model.py                 slimmable multi-granularity ViT
  controller.py            TTAT controllers (batch-level = proposed; per-sample = ablation) and ensemble baseline
  tent_baseline.py         Tent (LayerNorm adaptation, backbone kept in eval mode)
  sar_baseline.py          SAR (reference-code settings); `python -m ttat.sar_baseline` runs a self-test
train.py                   offline training (sandwich rule, DropPath, RandAugment, Mixup/CutMix, label smoothing, EMA)
eval_cifar100c.py          CIFAR-100-C evaluation of all methods; sanity check, hyper-parameter tuning, cost benchmark
eval_extra_baselines.py    Tent learning-rate sweep and SAR
summarize_c100c.py         tables, paired bootstrap tests, oracle analysis, controller weights
summarize_extra.py         analysis of the Tent/SAR experiments
export_checkpoint.py       makes a lightweight checkpoint (EMA weights only) for sharing
scripts/                   figure scripts (Figs. 1-8)
notebooks/                 Colab notebooks that run the whole pipeline
results/                   summaries (markdown/CSV/JSON) and per-condition per-image results (zip)
figures/                   the figures of the paper (PNG and PDF)
```

## Installation

```bash
pip install -r requirements.txt
```

A GPU is needed for training and evaluation. All experiments in the paper were run on Google Colab (T4).

## Data and checkpoint

- **CIFAR-100** is downloaded automatically by torchvision.
- **CIFAR-100-C** (Hendrycks & Dietterich, ICLR 2019): download `CIFAR-100-C.tar` (about 2.9 GB, md5 `11f0ed0f1191edbf9fa23466ae6021d3`) from https://zenodo.org/record/3555552 and extract it; the folder contains one `.npy` file per corruption plus `labels.npy`.
- **Trained backbone:** [Google Drive folder](https://drive.google.com/drive/folders/1q_0LUU2XDfmMhc3J2PxLG-IdpXwOuAgS?usp=sharing) (checkpoint used for all results in the paper: EMA weights, epoch 134). To create a lightweight file from your own training run: `python export_checkpoint.py --in checkpoints/ttat_backbone_best.pt --out ttat_backbone_ema.pt`.

## Reproducing the results

Approximate times on a T4 GPU; everything after training is resumable (finished conditions are skipped).

```bash
# 1. Train the backbone (defaults = the recipe of the paper; roughly a day on a T4, resumable with --resume)
python train.py --dataset cifar100 --out-dir checkpoints
CKPT=checkpoints/ttat_backbone_best.pt; C100C=/path/to/CIFAR-100-C; OUT=results_run

# 2. Pipeline check: clean CIFAR-100 accuracy per branch should be about 65.2 / 62.4 / 54.3 (patch 8 / 16 / 32)
python eval_cifar100c.py --checkpoint $CKPT --c100c-root $C100C --sanity

# 3. Select hyper-parameters on the held-out validation corruptions (speckle noise, spatter, saturate), about 15 min
python eval_cifar100c.py --checkpoint $CKPT --c100c-root $C100C --tune --out-dir $OUT

# 4. Evaluate all 80 test conditions (about 1.5 h)
python eval_cifar100c.py --checkpoint $CKPT --c100c-root $C100C --hparams $OUT/tuned_hparams.json \
    --corruptions standard15 gaussian_blur --severities 1 2 3 4 5 --out-dir $OUT

# 5. Cost benchmark at batch size 32
python eval_cifar100c.py --checkpoint $CKPT --c100c-root $C100C --hparams $OUT/tuned_hparams.json \
    --corruptions gaussian_noise --severities 5 --bench --out-dir $OUT

# 6. Tables and statistics (writes c100c_summary.md and c100c_all_results.csv)
python summarize_c100c.py --dir $OUT

# 7. Tent learning-rate sweep and SAR (about 3 h)
python eval_extra_baselines.py --checkpoint $CKPT --c100c-root $C100C --tune-sar --out-dir ${OUT}_extra
python eval_extra_baselines.py --checkpoint $CKPT --c100c-root $C100C --sar-hparams ${OUT}_extra/tuned_sar.json \
    --corruptions test16 --severities 1 2 3 4 5 --out-dir ${OUT}_extra
python summarize_extra.py --main-dir $OUT --extra-dir ${OUT}_extra

# 8. Figures 2-8 (Fig. 1 needs no data: python scripts/fig1_architecture.py)
TTAT_FIG_DIR=figures python scripts/figs_c100c.py $OUT
python scripts/fig8_risk_tradeoff.py --main-dir $OUT --extra-dir ${OUT}_extra --out-dir figures
```

The notebooks in `notebooks/` run the same steps on Colab and write all required files themselves.

To check the reported numbers without re-running anything: the mean accuracies over the 80 conditions can be recomputed from `results/c100c_all_results.csv`
(`python -c "import pandas as pd; d = pd.read_csv('results/c100c_all_results.csv'); print(d.groupby('method').accuracy.mean().round(2))"`), and `results/main_per_condition_results.zip` contains the per-image correctness of every method in every condition, so all paired tests can be reproduced (unzip it and run `python summarize_c100c.py --dir <unzipped folder>`). Tables for the Tent/SAR experiments are in `results/extra_summary.md`.

## Notes on the baselines

- **Tent** adapts the LayerNorm affine parameters of the patch-16 branch (SGD with momentum 0.9, one step per batch) with the backbone in evaluation mode, i.e., stochastic depth is off. Predictions are made after the update; the original protocol (predicting from the adaptation forward pass) was also evaluated and differs by at most 0.01 points in mean accuracy.
- **SAR** uses the settings of its reference code (reliable-sample margin 0.4 ln C, SAM with rho = 0.05, model recovery below an EMA loss of 0.2, LayerNorm parameters of blocks 0-8). Only its learning rate was tuned, and the selected value lies on the boundary of the grid, so its numbers are not an upper bound for SAR.
- All methods are evaluated episodically (state reset for every condition), with test batches of 32 images in dataset order.

## Citation

The paper is under review. Until it is published, please cite this repository (see `CITATION.cff`):

```bibtex
@misc{taghinasab_ttat,
  author = {Taghinasab, Mohammad Sadegh},
  title  = {{TTAT}: Test-Time Adaptive Tokenization},
  note   = {Code and results; manuscript under review}
}
```

## License

MIT (see `LICENSE`).
