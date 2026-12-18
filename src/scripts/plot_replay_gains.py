"""Rebuild the README figure from the archived paired comparisons, without training."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SERIES = (
    ("adaptive_mix", "Adaptive mix", "#00685D", "o"),
    ("mix_random", "Fixed mix", "#365EAA", "s"),
    ("extreme_only", "Extreme first", "#B94A2F", "D"),
)
PANELS = (
    ("Reduced ResNet-18", "CPU  /  200 images per class  /  2 epochs", "exp06_statistics/paired_tests_vs_random.csv"),
    ("Full ResNet-18", "RTX 5060  /  500 images per class  /  5 epochs", "exp07_cifar100_gpu/paired_gains_vs_random.csv"),
)


def main():
    ink, gray = "#192E42", "#425B70"
    fig = plt.figure(figsize=(13, 6.25), dpi=150, facecolor="white")
    fig.text(.027, .928, "Change in final accuracy vs. random replay", size=21, weight="bold", color=ink)
    fig.text(.028, .871, "Split CIFAR-100    /    Percentage points    /    Paired means and 95% t-intervals across five seeds",
             size=12.5, color=gray)
    for side, (name, setting, path) in enumerate(PANELS):
        with (ROOT / "results" / path).open(encoding="utf-8", newline="") as stream:
            rows = {(int(r["M"]), r["rule"]): r for r in csv.DictReader(stream)}
        left = .21 + side * .398
        ax = fig.add_axes([left, .129, .318, .57])
        fig.text(left, .787, name, color=ink, weight="bold", size=15)
        fig.text(left, .738, setting, color=gray, size=10.8)
        ax.set(xlim=(-14, 4), ylim=(-.65, 10.65), yticks=[], xticks=[-12, -8, -4, 0, 4])
        ax.tick_params(axis="x", labelsize=11, colors=gray, length=0, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", lw=.8, color="#DFE6EA")
        ax.axvline(0, color="#536778", lw=1.35)
        for i, budget in enumerate((200, 500, 1000)):
            middle = 9 - 4 * i
            if not side:
                ax.text(-.47, middle, str(budget // 100), transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color=ink, weight="bold", size=16)
            if i < 2:
                ax.axhline(middle - 2, xmin=-.57 if not side else 0, xmax=1.19,
                           lw=.9, color="#D8E2E9", clip_on=False)
            for j, (rule, label, color, marker) in enumerate(SERIES):
                y = middle + 1 - j
                r = rows[budget, rule]
                v, low, high = (float(r[k]) for k in ("mean_diff", "ci_lo", "ci_hi"))
                if int(r["n"]) != 5 or not -14 < low <= v <= high < 4:
                    raise ValueError(f"Check intervals or axis limits for {path}, {budget}, {rule}")
                ax.errorbar(v, y, xerr=[[v-low], [high-v]], fmt=marker, color=color,
                            markersize=7, capsize=4, elinewidth=2.1, markeredgewidth=1.45)
                tr = ax.get_yaxis_transform()
                if not side:
                    ax.text(-.345, y, label, color=color, size=11.4, va="center", transform=tr)
                ax.text(1.17, y, f"{v:+.2f}".replace("-", "−"), color=color, weight="bold",
                        size=11.5, va="center", ha="right", transform=tr)
    fig.text(.06, .742, "Final slots", ha="center", size=10.5, weight="bold", color=ink)
    fig.text(.06, .71, "per class", ha="center", size=10.5, color=gray)
    fig.text(.028, .022, "Zero marks random replay at the same budget and scale. Positive values favor the selection rule.",
             color=gray, size=11.5)
    fig.savefig(ROOT / "documentation" / "replay_gains.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
