# Instructions for AI coding agents

Companion code of an RRPR 2026 reproducibility paper on SSL evaluation under a fixed data budget.
Read `README.md` first; this file only lists what an agent needs to reproduce results safely.

## Environment
- Python 3.11, `pip install -r requirements.txt`. A CUDA GPU is needed for training, not for figures.

## Tasks, cheapest first
1. **Check the paper's numbers (no GPU, seconds):** `python make_figures.py`. It prints the minimum
   error-rate table (compare with the results table of the paper) and writes
   `figures/fig*.pdf`.
2. **Re-run one configuration:** `python scripts/<DATASET>/<METHOD>.py --labels N [--runs R]` with
   DATASET in {CIFAR-10, SVHN, STL-10}, METHOD in {Sup_labeled_only, MixMatch, FixMatch, FixMatch_mu_1,
   SequenceMatch, SequenceMatch_mu_1, Full_Sup (no --labels; CIFAR-10/SVHN only)}, N in
   CIFAR-10 {40, 250, 4000}, SVHN {40, 250, 1000}, STL-10 {40, 1000}.

## Rules
- Never delete or overwrite the JSON files under `*/results/`: they are the logs reported in the paper.
  Scripts skip any run whose JSON exists; to re-run, copy the repository elsewhere or move the JSON aside
  and tell the user.
- The `.py` scripts are generated from the notebooks by `notebooks_to_scripts.py`. Change the notebook,
  then regenerate; do not edit the scripts by hand.
- Training runs take minutes to hours per run on a single GPU; ask the user before launching many of them.
- Datasets go to `<dataset>/data/` (git-ignored); do not commit them.
