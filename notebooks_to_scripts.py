"""Export every training notebook (<dataset>/<method>.ipynb) to a plain Python
script (scripts/<dataset>/<method>.py).

The code cells are copied verbatim; the only changes are that the hard-coded
`num_labeled` and `num_runs` become the --labels and --runs command-line
arguments, and that the script runs from the dataset folder (as the notebook
does). Re-run this after editing a notebook so both stay identical.

Usage:  python notebooks_to_scripts.py
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))

HEADER = '''# Auto-generated from {nb} by notebooks_to_scripts.py -- edit the notebook, then re-export.
# Usage (from any folder):  python {py} {usage}
import argparse
import os

parser = argparse.ArgumentParser(description="{desc}")
{labels_arg}parser.add_argument("--runs", type=int, default=3, help="number of runs; run r uses torch.manual_seed(r), r = 0..runs-1")
args = parser.parse_args()
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "{dataset}"))  # data/ and results/ are relative to the dataset folder

'''
LABELS_ARG = 'parser.add_argument("--labels", type=int, required=True, help="number of labeled samples, e.g. {choices}")\n'
CHOICES = {"CIFAR-10": "40, 250 or 4000", "SVHN": "40, 250 or 1000", "STL-10": "40 or 1000"}


def export(nb_path):
    folder, name = os.path.split(nb_path)
    dataset = os.path.basename(folder)
    nb = json.load(open(nb_path, encoding="utf-8"))
    code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert not re.search(r"^\s*[!%]", code, re.M), f"{nb_path}: notebook magics are not exported"

    code, n_runs = re.subn(r"^(\s*)num_runs = \d+\s*$", r"\1num_runs = args.runs", code, flags=re.M)
    code, n_lab = re.subn(r"^(\s*)num_labeled = \d+\s*$", r"\1num_labeled = args.labels", code, flags=re.M)
    assert n_runs == 1, f"{nb_path}: expected one `num_runs = N` line, found {n_runs}"
    full_sup = name.startswith("Full_Sup")
    assert n_lab == (0 if full_sup else 1), f"{nb_path}: unexpected `num_labeled = N` lines ({n_lab})"

    py_name = name.replace(".ipynb", ".py")
    py_rel = f"scripts/{dataset}/{py_name}"
    header = HEADER.format(
        nb=f"{dataset}/{name}", py=py_rel, dataset=dataset,
        usage="[--runs 3]" if full_sup else "--labels N [--runs 3]",
        desc=f"{name[:-6]} on {dataset}" + (" (all labels)" if full_sup else ""),
        labels_arg="" if full_sup else LABELS_ARG.format(choices=CHOICES[dataset]))
    out_dir = os.path.join(ROOT, "scripts", dataset)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, py_name), "w", encoding="utf-8", newline="\n") as f:
        f.write(header + code.rstrip() + "\n")
    print("wrote", py_rel)


if __name__ == "__main__":
    for nb in sorted(glob.glob(os.path.join(ROOT, "*", "*.ipynb"))):
        if not nb.endswith("Results.ipynb"):  # figures/tables: see make_figures.py
            export(nb)
