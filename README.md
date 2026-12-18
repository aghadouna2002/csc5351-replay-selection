# Replay buffer selection for class-incremental learning

**Ayman Ghadouna and Louay Abrame** · CSC5351 Computational Neural Networks · Al Akhawayn University in Ifrane

[Paper (PDF)](documentation/paper/CSC5351_Final_Paper.pdf) · [Word source](documentation/paper/CSC5351_Final_Paper.docx) · [Presentation](documentation/presentation/CSC5351_Final_Presentation.pdf) · [Methods](documentation/METHODS.md) · [Reproduction guide](documentation/REPRODUCIBILITY.md)

**Which two images should a classifier remember from each class?** On Split CIFAR-100, we ranked examples by uncertainty within each class and tested how the choice of stored images affected accuracy after ten tasks.

At two slots per class, our adaptive mix gained **0.85 percentage points** over random replay on the reduced model, winning on all five seeds. Its lead over the fixed mix was only **0.14 points**. We found no reliable advantage to changing the weights with the budget.

![Paired accuracy gains at two, five and ten slots. The extreme-first rule loses at every budget, reaching a loss of 10.72 points on the full model. Both mixes show smaller positive mean gains.](documentation/replay_gains.png)

The largest loss came at ten slots per class on the full model. Prioritizing the most uncertain 5% lowered accuracy from **24.71% to 13.98%**. The policy fills any shortage from nearby ranks. See [how the quotas work](documentation/METHODS.md#from-scores-to-slots) and [the source data for the figure](documentation/REPRODUCIBILITY.md#trace-the-paper-to-the-data).

## Verify the submission

From the repository root, run the standard-library check with Python 3.12. No dataset or GPU is required.

```bash
python src/verify_results.py
```

The checker verifies 268 archived runs against the experiment configurations, including task-level metrics and paired gains. For independent statistical checks and the figure, use a virtual environment.

```bash
python -m pip install scipy statsmodels matplotlib
python src/verify_statistics.py
python src/scripts/plot_replay_gains.py
```

The [reproduction guide](documentation/REPRODUCIBILITY.md) lists the tested package versions, explains each CSV field and gives separate Bash and PowerShell instructions for training.

## Training environment

| Setting | Reduced model · exp02–05 | Full model · exp07 |
|---|---|---|
| Hardware | Two-core Xeon CPU | NVIDIA RTX 5060 |
| Model | ResNet-18, 20 base filters, 1.11 M parameters | ResNet-18, 64 base filters, 11.22 M parameters |
| Training images per class | 200, fixed subsample | 500, full training set |
| Epochs per task | 2 | 5 |
| Scoring passes | 4 | 8 |
| Mixed precision | bfloat16 | float16 |
| Recorded runs | 172 | 96 |
| Approximate time per run | 4 minutes | 17 minutes |

Both settings use SGD with learning rate 0.03 and momentum 0.9. A full ER batch after task 1 contains 32 new images and 32 replay draws. We kept the pilot’s optimizer settings fixed while changing selection rules. [Selection rules and hyperparameters](documentation/METHODS.md#training-choices) explain the choices.

## Experiments

The notebooks follow the paper. Each training experiment has a results folder. Experiment 06 analyzes the CPU runs. [Data preparation](data/README.md) covers both datasets. No experiment calls a language model. The [prompts folder](prompts/README.md) explains why and records [AI assistance](prompts/genai_use.md).

| Exp | Paper | Question | Data | Prompts | Notebook | Config | Results |
|---|---|---|---|---|---|---|---|
| exp01 | §III, §IV-A | Pilot with a small CNN | CIFAR-10, 1,000/class ([data](data/README.md)) | none ([why](prompts/README.md)) | [Open 01](notebooks/exp01_pilot_split_cifar10.ipynb) | in notebook | [Files 01](results/exp01_pilot_cifar10) |
| exp02 | §IV-B–D | Strata and mixes (H1, H2) | CIFAR-100, 200/class | none | [Open 02](notebooks/exp02_cifar100_strata.ipynb) | [exp02](configs/exp02_cifar100_strata.json) | [Files 02](results/exp02_cifar100_strata) |
| exp03 | §IV-D | Filter, Rainbow, SBS and TEAL | CIFAR-100, 200/class | none | [Open 03](notebooks/exp03_cifar100_baselines.ipynb) | [exp03](configs/exp03_cifar100_baselines.json) | [Files 03](results/exp03_cifar100_baselines) |
| exp04 | §IV-E | Diversity within strata (H3) | CIFAR-100, 200/class | none | [Open 04](notebooks/exp04_cifar100_diversity.ipynb) | [exp04](configs/exp04_cifar100_diversity.json) | [Files 04](results/exp04_cifar100_diversity) |
| exp05 | §IV-F | DER++ and label noise | CIFAR-100, 200/class | none | [Open 05](notebooks/exp05_cifar100_robustness.ipynb) | [exp05](configs/exp05_cifar100_robustness.json) | [Files 05](results/exp05_cifar100_robustness) |
| exp06 | §IV-B–F, H | Paired tests and power | results of exp02–exp05 | none | [Open 06](notebooks/exp06_statistics.ipynb) | – | [Files 06](results/exp06_statistics) |
| exp07 | §IV-G | Full ResNet-18 on GPU | CIFAR-100, 500/class | none | [Open 07](notebooks/exp07_cifar100_gpu.ipynb) | [exp07](configs/exp07_cifar100_gpu.json) | [Files 07](results/exp07_cifar100_gpu) |

## Accuracy and paired gains

Tables show mean final accuracy (%) after task ten. Parentheses give differences from matched random replay in percentage points. A dash means that setting was not run.

<!-- RESULTS-SUMMARY -->
### Reduced ResNet-18 on CPU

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

Parentheses show gains over random in percentage points on matched seeds. For three-seed rules the random means are 7.66% and 9.45% at 2 and 10 per class. Fine-tuning reached 2.83% and joint training reached 13.34%. See the [full table](results/exp06_statistics/table2_cifar100_main.csv) and [paired tests](results/exp06_statistics/paired_tests_vs_random.csv).
<!-- /RESULTS-SUMMARY -->

### Full ResNet-18 on RTX 5060

| Rule | 2 / class (M = 200) | 5 / class (M = 500) | 10 / class (M = 1,000) |
|---|---|---|---|
| Random | 12.11 | 17.98 | 24.71 |
| Low only | 14.33 (+2.23) | – | 25.96 (+1.25) |
| Mid only | 11.55 (-0.55) | – | 25.14 (+0.43) |
| High only | 10.19 (-1.92) | – | 19.37 (-5.34) |
| Extreme first (top 5%) | 9.00 (-3.11) | 10.50 (-7.47) | 13.98 (-10.72) |
| Fixed mix 25/50/25/0 | 12.85 (+0.74) | 18.66 (+0.68) | 25.58 (+0.87) |
| Adaptive mix (ours) | 12.72 (+0.61) | 18.31 (+0.33) | 25.49 (+0.79) |

Fine-tuning reached 7.33% and joint training reached 49.06%. Replay used five seeds and both controls used three. See the [paired tests](results/exp07_cifar100_gpu/paired_gains_vs_random.csv) and [worker logs](results/exp07_cifar100_gpu/logs).

## Limits on interpretation

- **Model scale.** The full run changes network width, training set size, epochs and scoring passes together. We can compare the rankings across settings, but cannot attribute the change to hardware or one hyperparameter.
- **Evidence per rule.** The core comparison uses five seeds. Published-rule variants, diversity and robustness use three. The GPU runs cover the core rules only. The [published baselines](documentation/METHODS.md#published-comparisons) used longer schedules, so the paper compares changes within studies.
- **Data and tuning.** The fixed cutoffs and ratios were chosen without a validation sweep. The [pilot folder](results/exp01_pilot_cifar10/README.md) contains reported summaries. The CIFAR-100 files include aggregate metrics and logs. The archive does not contain trained weights or per-image predictions.

The [presentation notes](documentation/presentation/README.md) explain rounding, seed counts and the interpretation of H2. See [additional limitations](documentation/REPRODUCIBILITY.md#limitations) before interpreting the results.
