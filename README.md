# Reproducible Data-Budget Evaluation of Semi-Supervised Learning

Companion repository of the RRPR 2026 paper (ICPR 2026 workshop, Track 2 "RR Results"):

> E. Bertrand-Bonvillain, Y. Nasser, F. Ros.
> *An Open, Hardware-Independent Protocol for Reproducible Data-Budget Evaluation of Semi-Supervised Learning Methods.*
> Reproducible Research in Pattern Recognition (RRPR 2026), Springer LNCS, to appear.

Iteration counts hide how much data an SSL method actually consumes. This repository logs the number of
processed samples $N_{processed} = T \cdot B_l \cdot (1 + \alpha\mu)$ alongside the iteration counter, and compares
methods under a **common data budget** instead of a common number of iterations.

Methods (WideResNet-28-2, same optimiser and schedule for all):

- Supervised on the labeled subset only, and fully supervised reference (CIFAR-10, SVHN)
- MixMatch: https://arxiv.org/abs/1905.02249
- FixMatch: https://arxiv.org/abs/2001.07685 (standard $\mu=7$ and $\mu=1$)
- SequenceMatch: https://arxiv.org/abs/2310.15787 (standard $\mu=7$ and $\mu=1$)

Datasets and label regimes: CIFAR-10 (40 / 250 / 4000), SVHN (40 / 250 / 1000), STL-10 (40 / 1000).
Three runs per configuration (seeds 0, 1, 2).

## Quick start

```bash
conda create -n ssl-eval python=3.11 -y
conda activate ssl-eval
pip install -r requirements.txt   # install the CUDA build of torch matching your GPU first if needed
```

### Regenerate the paper's figures and error table (no GPU, a few seconds)

All raw logs are versioned in `<dataset>/results/`. This rebuilds Figs. 1-4 (vector PDF) and prints the
error rates of the paper's results table:

```bash
python make_figures.py            # writes figures/fig1.pdf ... fig4.pdf
```

### Re-run the experiments

Each method exists both as a notebook (`<dataset>/<method>.ipynb`) and as a script with the same code
(`scripts/<dataset>/<method>.py`). Scripts can be launched from any folder:

```bash
python scripts/CIFAR-10/FixMatch.py --labels 250          # 3 runs, seeds 0, 1, 2
python scripts/SVHN/SequenceMatch_mu_1.py --labels 1000 --runs 1
python scripts/CIFAR-10/Full_Sup.py                       # fully supervised reference (no --labels)
```

- Datasets are downloaded by torchvision into `<dataset>/data/` on first use (git-ignored).
- Each run writes `<dataset>/results/<dataset>_<labels>_labels_run_<r>/<method>.json`.
- **An existing JSON is never overwritten: the run is skipped.** To re-run a configuration, move or delete
  its JSON first (or work on a copy of the repository) and keep the logs shipped with the paper.
- Methods and their per-dataset iteration budgets (Table 2 of the paper) are fixed inside each script.

Available scripts in each `scripts/<dataset>/` folder: `Sup_labeled_only`, `MixMatch`, `FixMatch`, `FixMatch_mu_1`,
`SequenceMatch`, `SequenceMatch_mu_1`, and `Full_Sup` (CIFAR-10 and SVHN only).

### Notebooks

`jupyter lab`, then open any notebook in `CIFAR-10/`, `SVHN/` or `STL-10/`; set `num_labeled` in the
training cell. `Results.ipynb` in each folder plots the logs interactively.
After editing a notebook, run `python notebooks_to_scripts.py` to regenerate the matching `.py` scripts.

## Repository layout

```text
.
|- datasets.py              # dataset wrappers for labeled/unlabeled splits and transforms
|- utils.py                 # evaluation (accuracy, weighted F1), dataset statistics
|- wideresnet2.py           # WideResNet-28-2
|- make_figures.py          # paper figures + error table from the JSON logs
|- notebooks_to_scripts.py  # exports the training notebooks to scripts/<dataset>/<method>.py
|- scripts/                 # one script per method and dataset, generated from the notebooks
`- CIFAR-10/ SVHN/ STL-10/  # one notebook per method, Results.ipynb, results/ (JSON logs)
```

## Log format

Each JSON file holds three aligned lists: `budget` (processed batches of $B_l=64$ samples, i.e.
$N_{processed}/64$), `test_acc` and `test_f1` (weighted F1), evaluated every 1500 / 900 / 700 batches on
CIFAR-10 / SVHN / STL-10. Runs stopped for divergence (accuracy below 11% for five consecutive
evaluations) are padded with their last values up to the full budget.

## Normalisation statistics

Per-channel mean/std are hard-coded at the top of each notebook/script (CIFAR-10:
`mean = [0.4914, 0.4822, 0.4465]`, `std = [0.2023, 0.1994, 0.2010]`). They can be recomputed with
`utils.compute_mean_std`.

## Reproducibility notes

- Splits: `torch.manual_seed(r)` then `torch.randperm`; the first `num_labeled` indices are labeled. The same
  split is used by every method for a given run.
- Results are hardware-independent in budget, not bit-exact: GPU non-determinism can change the last digits.
- Roadmap of planned extensions (more methods, datasets, backbones, audit of the $2^{20}$ protocol): `ROADMAP.md`.

## License

Apache-2.0. See `LICENSE`.
