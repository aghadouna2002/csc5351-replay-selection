# Improving Replay Buffer Selection for Class-Incremental Learning Using Uncertainty Stratification and Feature Diversity

CSC5351 Computational Neural Networks — final project · Ayman Ghadouna, Louay Abrame · Al Akhawayn University in Ifrane

[Paper (PDF)](documentation/paper/CSC5351_Final_Paper.pdf) · [Word source](documentation/paper/CSC5351_Final_Paper.docx) · [Presentation](documentation/presentation/CSC5351_Final_Presentation.pdf) · [Slide clarifications](documentation/presentation/README.md)

When a replay buffer can hold only a few images per class, *which* images to keep matters. We split each class into
four uncertainty strata (augmentation entropy: low ≤ 33rd percentile < mid ≤ 67th < high ≤ 95th < extreme), fill the
buffer with a mix over strata that never stores the most uncertain 5% — fixed, or **budget-adaptive** — and test whether
diverse picks (K-means, k-center) inside strata help. We compare against Rainbow Memory, uncertainty filtering,
speed-based sampling and TEAL on Split CIFAR-10 (pilot) and Split CIFAR-100 (main study), with DER++ and label-noise checks
and seed-paired significance tests.

<!-- RESULTS-SUMMARY -->
## Headline results (Split CIFAR-100, reduced ResNet-18, final accuracy %, mean over seeds)

| Rule | 2 / class (M = 200) | 5 / class (M = 500) | 10 / class (M = 1,000) | seeds |
|---|---|---|---|---|
| Random | 7.76 | 9.23 | 9.04 | 5 |
| Extreme first (top 5%) | 5.56 (-2.20) | 5.95 (-3.29) | 5.75 (-3.29) | 5 |
| Fixed mix 25/50/25/0 | 8.47 (+0.71) | 9.48 (+0.24) | 9.48 (+0.44) | 5 |
| Adaptive mix (ours) | 8.61 (+0.85) | 9.91 (+0.68) | 9.24 (+0.20) | 5 |
| Filter 20% + random | 8.62 (+0.96) | – | 9.71 (+0.26) | 3 |
| Rainbow Memory | 7.22 (-0.45) | – | 9.26 (-0.19) | 3 |
| Speed-based (SBS) | 7.54 (-0.13) | – | 10.45 (+0.99) | 3 |
| TEAL | 9.60 (+1.93) | – | 6.95 (-2.50) | 3 |
| K-means | 8.99 (+1.33) | – | 6.14 (-3.31) | 3 |
| k-center | 5.36 (-2.30) | – | 4.48 (-4.98) | 3 |

Parentheses show gains over random in percentage points on matched seeds. For three-seed rules the random means are 7.66% and 9.45% at 2 and 10 per class. Fine-tune (no buffer): 2.83%; joint training on all classes: 13.34%. 172 runs in total; full tables, confidence intervals and tests in `results/exp06_statistics/`.
<!-- /RESULTS-SUMMARY -->

### Full-scale check on a GPU (exp07: full ResNet-18, all 500 images/class, 5 epochs per task, 5 seeds, RTX 5060)

| Rule | 2 / class (M = 200) | 5 / class (M = 500) | 10 / class (M = 1,000) |
|---|---|---|---|
| Random | 12.11 | 17.98 | 24.71 |
| Low only | 14.33 (+2.23) | – | 25.96 (+1.25) |
| Mid only | 11.55 (-0.55) | – | 25.14 (+0.43) |
| High only | 10.19 (-1.92) | – | 19.37 (-5.34) |
| Extreme first (top 5%) | 9.00 (-3.11) | 10.50 (-7.47) | 13.98 (-10.72) |
| Fixed mix 25/50/25/0 | 12.85 (+0.74) | 18.66 (+0.68) | 25.58 (+0.87) |
| Adaptive mix (ours) | 12.72 (+0.61) | 18.31 (+0.33) | 25.49 (+0.79) |

Fine-tune 7.33%, joint 49.06%. 96 runs, ~17 min each. Replay used five seeds, fine-tuning and joint training used three. Not pooled with the CPU runs above; see `results/exp07_cifar100_gpu/`.

## Experiments

Experiment prefixes follow the order of the paper. Pairing uses shared seeds within each training setting. See [data sources](data/README.md) and [AI use](prompts/genai_use.md).

| Exp | Paper | Question | Data | Prompts | Notebook | Config | Results |
|---|---|---|---|---|---|---|---|
| exp01 | §III, §IV-A | Pilot: which strata, fixed mix, K-means (small CNN) | CIFAR-10, 1,000/class ([data](data/README.md)) | none ([why](prompts/README.md)) | [exp01_pilot_split_cifar10.ipynb](notebooks/exp01_pilot_split_cifar10.ipynb) | in notebook | [results/exp01_pilot_cifar10](results/exp01_pilot_cifar10) |
| exp02 | §IV-B, §IV-C | Strata vs. budget (H1, H2); fixed vs. adaptive mix | CIFAR-100, 200/class | none | [exp02_cifar100_strata.ipynb](notebooks/exp02_cifar100_strata.ipynb) | [exp02](configs/exp02_cifar100_strata.json) | [results/exp02_cifar100_strata](results/exp02_cifar100_strata) |
| exp03 | §IV-D | Published rules: filter 20%, Rainbow Memory, SBS, TEAL | CIFAR-100, 200/class | none | [exp03_cifar100_baselines.ipynb](notebooks/exp03_cifar100_baselines.ipynb) | [exp03](configs/exp03_cifar100_baselines.json) | [results/exp03_cifar100_baselines](results/exp03_cifar100_baselines) |
| exp04 | §IV-E | Feature diversity on ResNet features (H3) | CIFAR-100, 200/class | none | [exp04_cifar100_diversity.ipynb](notebooks/exp04_cifar100_diversity.ipynb) | [exp04](configs/exp04_cifar100_diversity.json) | [results/exp04_cifar100_diversity](results/exp04_cifar100_diversity) |
| exp05 | §IV-F | Robustness: DER++, 20% label noise | CIFAR-100, 200/class | none | [exp05_cifar100_robustness.ipynb](notebooks/exp05_cifar100_robustness.ipynb) | [exp05](configs/exp05_cifar100_robustness.json) | [results/exp05_cifar100_robustness](results/exp05_cifar100_robustness) |
| exp06 | §IV-B–F, H | Paired tests, Holm correction and power for CPU runs | results of exp02–exp05 | none | [exp06_statistics.ipynb](notebooks/exp06_statistics.ipynb) | – | [results/exp06_statistics](results/exp06_statistics) |
| exp07 | §IV-G | Full-scale check: core comparison with the full ResNet-18 on a GPU | CIFAR-100, 500/class | none | [exp07_cifar100_gpu.ipynb](notebooks/exp07_cifar100_gpu.ipynb) | [exp07](configs/exp07_cifar100_gpu.json) | [results/exp07_cifar100_gpu](results/exp07_cifar100_gpu) |


## Reading the results

The `*_only` rules prioritize one stratum and fill any shortfall from adjacent ranks. At the first task, a class may need 100 slots but have only 10 extreme examples in the CPU experiment. The results test this selection policy. They cannot tell us whether removing every extreme example would improve random replay.

The pilot has [reported summaries](results/exp01_pilot_cifar10/README.md). Experiments 02–05 and 07 contain one row per run in `runs_w*.csv`. Each sequential run includes the task accuracy matrix `R`, final accuracy, forgetting, backward transfer, average incremental accuracy, timing and buffer diagnostics. Joint training has a single accuracy. Experiment 06 aggregates the CPU runs. The archive contains aggregate metrics and logs, without image-level predictions or trained weights.

## Check the submitted results

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python src/verify_results.py
python src/run_grid.py configs/exp00_smoke.json --device cpu
```

The verifier uses the archived CSV files and needs no image downloads. The smoke test trains on synthetic images and writes only to `results/exp00_smoke/`. To regenerate analysis tables and plots, run notebooks 02–07 in order. The optional task-1 diagnostic in 04 reads the archived table if the data are absent. Notebook 01 trains the pilot separately.

## Reproduce training

The following Bash commands use a separate directory so the runner does not skip the archived runs. Install a CUDA-enabled PyTorch build for GPU training.

```bash
WITH_CIFAR10=1 bash src/scripts/get_data.sh
export REPLAYSEL_RESULTS=reruns
python src/run_queue.py configs/schedule_cifar100.json --worker 0
python src/run_grid.py configs/exp07_cifar100_gpu.json --device cuda
unset REPLAYSEL_RESULTS
```

Use a CPU-only environment for the first training command to match the reduced-scale runs. The queue chooses CUDA when available. The original CPU grid used two workers with one thread each. The RTX 5060 runs used three workers. For parallel runs use distinct worker IDs for the queue or distinct `--shard k/n` values for the grid. A stopped queue can leave a claim in `reruns/.claims/`. Check that the relevant worker has exited before clearing an abandoned claim.

The published GPU logs refer to `exp02_cifar100_strata`, the core experiment name used by the original GPU queue. The corresponding full-scale configuration and results are grouped under exp07 here. Training uses mixed precision, and results can vary with hardware and library versions. For a fresh notebook analysis, use a separate working copy with the new run files in the corresponding results folders.

## Changes from the progress report

We implemented the training loop in PyTorch and used a reduced ResNet-18 on a two-core CPU to compare all rules. The full ResNet-18 check covers the core comparison. We limited the extra baselines, diversity and robustness checks to three seeds. No validation set was used for tuning.
