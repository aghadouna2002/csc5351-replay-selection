# exp01 — CPU pilot on Split CIFAR-10 (progress report 2)

Notebook: `notebooks/exp01_pilot_split_cifar10.ipynb` (self-contained; the code later refactored into `src/replaysel`).

Setting: 5 tasks × 2 classes, 1,000 training images per class (JPEG copy), 6-layer CNN (0.29 M parameters), ER with
5 epochs per task, 10 selection rules, M = 100 / 500 (10 / 50 images per class), 5 seeds, 8 augmentations for the entropy.

| File | Content |
|---|---|
| `table1_reported.csv` | Table I of the progress report: final accuracy and forgetting (mean, SD over 5 seeds) |
| `paired_gains_reported.csv` | Paired gains over random replay quoted in the report (one missing value derived from Table I means) |
| `fig1_gains_reported.png` | Fig. 1 of the progress report |

The original seed-level pilot CSV and task-1 diagnostic CSV are unavailable. These summaries come from the progress report. The low-stratum gain at M = 500 is the difference of the rounded means. Other gains were reported directly, so subtracting the rounded accuracies may differ by 0.1 point. Figure 1 shows standard deviations across seeds.

To run a new pilot, fetch the JPEG copy as described in [data](../../data/README.md) and execute the notebook. It writes `pilot_cifar10.csv` and `pilot_task1_diagnostics.csv` here. The files marked `reported` remain separate.
