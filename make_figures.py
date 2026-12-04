"""Regenerate the paper figures (vector PDF) and the error-rate table from the
JSON logs in */results/. Same aggregation as the Results.ipynb notebooks:
runs are truncated to the shortest one, mean +/- std over the three seeds.

Usage:  python make_figures.py [output_dir]   (default: figures/)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures")
B_L = 64  # labeled batch size: a logged "budget" unit is one batch of B_L samples

# (folder, file prefix, display name)
DATASETS = {"cifar10": ("CIFAR-10", "cifar10", "CIFAR-10"),
            "svhn": ("SVHN", "svhn", "SVHN"),
            "stl10": ("STL-10", "stl10", "STL-10")}
# batches of B_L samples consumed per iteration, i.e. 1 + alpha*mu (Eq. 1)
PER_ITER = {"Supervised": 1, "Full_Supervised": 1, "MixMatch": 3, "FixMatch": 15,
            "FixMatch_mu_1": 3, "SequenceMatch": 22, "SequenceMatch_mu_1": 4}
LABELS = {"Supervised": "Supervised (labeled-only)", "MixMatch": "MixMatch",
          "FixMatch": "FixMatch", "FixMatch_mu_1": r"FixMatch ($\mu=1$)",
          "SequenceMatch": "SequenceMatch", "SequenceMatch_mu_1": r"SequenceMatch ($\mu=1$)",
          "Full_Supervised": "Fully-Supervised"}
ORDER = list(LABELS)
COLORS = dict(zip(ORDER, plt.get_cmap("tab10").colors))

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
                     "pdf.fonttype": 42, "lines.linewidth": 1.1})
TEXTWIDTH = 4.8  # LNCS text width in inches (12.2 cm)


def load(ds, n_labels):
    folder, prefix, _ = DATASETS[ds]
    res = os.path.join(ROOT, folder, "results")
    runs = {}
    for r in (1, 2, 3):
        for sub, only in ((f"{prefix}_{n_labels}_labels_run_{r}", None),
                          (f"{prefix}_full_sup_run_{r}", "Full_Supervised")):
            path = os.path.join(res, sub)
            if not os.path.isdir(path):
                continue
            for f in sorted(os.listdir(path)):
                m = f.split(".")[0]
                if only and m != only:
                    continue
                with open(os.path.join(path, f)) as fh:
                    d = json.load(fh)
                runs.setdefault(m, []).append((np.array(d["budget"]), np.array(d["test_acc"])))
    out = {}
    for m, rs in runs.items():
        n = min(len(a) for _, a in rs)  # truncate to the shortest run, as in Results.ipynb
        out[m] = (rs[0][0][:n], np.stack([a[:n] for _, a in rs]))
    return out


def panel(ax, ds, n_labels, axis="samples"):
    for m, (budget, acc) in sorted(load(ds, n_labels).items(), key=lambda kv: ORDER.index(kv[0])):
        x = budget * B_L / 1e6 if axis == "samples" else budget / PER_ITER[m]
        mu, sd = acc.mean(0), acc.std(0)
        ax.plot(x, mu, color=COLORS[m], label=LABELS[m])
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.2, lw=0)
    ax.set_title(f"{DATASETS[ds][2]}, {n_labels} labels")
    ax.set_xlabel(r"$N_{\mathrm{processed}}$ (millions of samples)" if axis == "samples"
                  else "Training iterations")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.4, lw=0.5)


def figure(name, panels, height=2.0):
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXTWIDTH, height), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, panels):
        panel(ax, *p)
    axes[0].set_ylabel("Test accuracy")
    if len({ax.get_xlabel() for ax in axes}) == 1:  # same x-axis everywhere: one shared label
        fig.supxlabel(axes[0].get_xlabel(), fontsize=8, y=0.04)
        for ax in axes:
            ax.set_xlabel("")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    labels = [LABELS[m] for m in ORDER if LABELS[m] in handles]
    fig.tight_layout(w_pad=0.6)
    fig.legend([handles[l] for l in labels], labels, loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=1.5)
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def table():
    """Minimum error rate (%) = 100 * (1 - mean over seeds of the max accuracy)."""
    cols = [("cifar10", 40), ("cifar10", 250), ("cifar10", 4000), ("svhn", 40), ("svhn", 250),
            ("svhn", 1000), ("stl10", 40), ("stl10", 1000)]
    print("\nMinimum error rates (%), mean+/-std over seeds (results table of the paper)")
    print(f"{'':28s}" + "".join(f"{DATASETS[d][2]+'/'+str(n):>16s}" for d, n in cols))
    data = [load(d, n) for d, n in cols]
    for m in ORDER:
        cells = []
        for d in data:
            if m not in d:
                cells.append(f"{'-':>16s}")
                continue
            best = d[m][1].max(1)
            cells.append(f"{100 * (1 - best.mean()):>9.2f}+/-{100 * best.std():<4.2f}")
        print(f"{LABELS[m]:28s}" + "".join(cells))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figure("fig1.pdf", [("svhn", 1000, "samples"), ("svhn", 1000, "iterations")], height=2.1)
    figure("fig2.pdf", [("cifar10", 250), ("svhn", 250), ("stl10", 1000)], height=2.2)
    figure("fig3.pdf", [("cifar10", 40), ("cifar10", 4000)], height=2.1)
    figure("fig4.pdf", [("svhn", 40), ("stl10", 40)], height=2.1)
    table()
