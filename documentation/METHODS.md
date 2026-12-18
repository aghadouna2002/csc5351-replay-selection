# How the replay rules were compared

[Paper](paper/CSC5351_Final_Paper.pdf) · [Implementation](../src/replaysel/selection.py) · [Experiment settings](../configs) · [Reproduction guide](REPRODUCIBILITY.md)

## From scores to slots

After a class first appears, we average its predicted class probabilities across random crops and flips. We compute the entropy of that average over the classes seen so far. We then rank images **within each class**. A score that ranks high in one class might rank low in another.

The 33rd and 67th percentiles define approximate thirds. The 95th percentile separates the most uncertain tail to test H2. For 200 candidates the resulting counts are 66 low, 68 mid, 56 high and 10 extreme. The code breaks tied scores with a seeded random draw. Each image keeps its original stratum while it remains in memory.

A budget of 200 gives each of ten classes 20 slots after the first task and each of 100 classes two slots at the end. When the division leaves a remainder, the earliest classes get one extra slot each. Old classes select only from their current buffer entries. An image discarded in an early task cannot return.

### Why two mixes can finish with identical quotas

The pilot’s high stratum performed worse at ten slots than at 50, where the mid stratum led. We held mid at half the target weight and increased high’s share as the quota grew. Two slots permit a particularly simple allocation, one low and one mid. We set the 10- and 50-slot anchors at the pilot budgets. The precise weights were design choices, without a validation sweep.

The [adaptive rule](../src/replaysel/selection.py) interpolates weights linearly in log quota, clamping below two and above 50. Equal proportional changes in quota have equal spacing on this scale. Largest-remainder rounding converts targets to integer counts, subject to availability.

| Slots | Fixed picks | Adaptive picks |
|---:|---:|---:|
| 2 | 1 / 1 / 0 / 0 | 1 / 1 / 0 / 0 |
| 5 | 1 / 3 / 1 / 0 | 2 / 3 / 0 / 0 |
| 10 | 3 / 5 / 2 / 0 | 4 / 5 / 1 / 0 |
| 50 | 13 / 25 / 12 / 0 | 10 / 25 / 15 / 0 |

Counts follow low / mid / high / extreme with enough available candidates. At ten slots the target 35% / 50% / 15% / 0% becomes 4 / 5 / 1 / 0 in the tested environment. At two slots the counts agree, yet the earlier selections and resulting models can differ.

![Target shares before rounding, with the three adaptive anchors and fixed-mix reference lines](paper/figures/fig1_adaptive_mix.png)

## Training choices

| Choice | Reason and consequence |
|---|---|
| SGD at 0.03, momentum 0.9 | Carried over from the pilot to keep optimization fixed when changing selection rules. The optimizer restarts each task. The study does not establish an optimal learning rate. |
| 32 new and 32 replay examples in a full ER batch | Keeps the two sources equally represented as the buffer grows. The first task has no replay. A final partial batch can contain fewer new examples. |
| Two epochs and four scoring passes on CPU | The reduced network and fixed 200-image subsample kept training near four minutes per run. With two epochs a binary learning-speed score has just three levels, which motivated the continuous SBS proxy. |
| Five epochs and eight scoring passes on GPU | Checks the core comparison on the full training set and wider model. This configuration changes several factors at once. |
| DER++ weights 0.1 and 0.5 | One robustness setting for the stored-logit error and replay classification loss, respectively. These runs do not compare tuned optimizers. |
| 20% label noise | Each training example can receive another label from its task. Test labels stay clean. A confident prediction can disagree with its label, limiting entropy as a noise detector. |

## Selection rules

| Rule in the code | How it selects images |
|---|---|
| `random` | Uniform sampling without replacement within each class. |
| `low_only`, `mid_only`, `high_only`, `extreme_only` | Prioritize the named stratum and fill shortages by proximity in the rank order. |
| `mix_random`, `adaptive_mix` | Sample within each group according to fixed or quota-dependent weights. |
| `filter20_random` | Keep the lowest-entropy 80% of the current candidates, rounded up, and sample within that set. |
| `rainbow` | Sample at regular intervals along the augmentation-vote uncertainty ranking. Entropy breaks ties. |
| `speed` | Rank by mean probability assigned to the training label during training. Drop the bottom 20% and top 10%, then sample. |
| `teal` | Cluster normalized features within class. Keep the most typical image in each cluster using distances to up to 20 neighbors. |
| `kmeans`, `kcenter` | Pick representatives nearest the centroids or use greedy farthest-first selection after a random start. |
| `mix_kmeans`, `mix_kcenter` | Apply the corresponding feature rule inside each group of the fixed mix. For H3, the matched control is `mix_random`. |

## Published comparisons

Table I uses final average accuracy after all ten tasks of Split CIFAR-100. Both studies used a ResNet-18 and 500 training images per class. We selected the ER rows at the two shared budgets. The numbers below are percentages, and the final column is the difference from the control **within each study** at 1,000 slots.

| Study | Selection | 500 slots | 1,000 slots | Difference at 1,000 |
|---|---|---:|---:|---:|
| [Shaul-Ariel & Weinshall, Table 1](https://arxiv.org/pdf/2407.00673#page=6) | Native ER | 18.21 | 26.66 | Control |
| Same study | TEAL | 22.39 | 28.58 | +1.92 |
| [Yanowsky & Weinshall, Table 3(c)](https://arxiv.org/pdf/2604.08336#page=19) | Random | 17.69 | 26.04 | Control |
| Same study | Rainbow | 16.98 | 26.72 | +0.68 |
| Same study | TEAL | 22.49 | 31.92 | +5.88 |
| Same study | MERS MaxHerding | 23.78 | 33.26 | +7.22 |

[Appendix A.3 of the TEAL study](https://arxiv.org/pdf/2407.00673#page=10) describes the integrated 100-epoch setting. [Appendix E of the MERS study](https://arxiv.org/pdf/2604.08336#page=17) specifies the 100-epoch schedule, five seeds and fixed class order. Its Table 3 reports final accuracy, whereas its Tables 1 and 2 average performance over time.

We tested the TEAL and Rainbow variants only on the reduced CPU setup, with 200 candidates per class, two epochs and three seeds. The [matched TEAL gain](../results/exp03_cifar100_baselines/paired_gains_vs_random.csv) changed from +1.93 points at 200 slots to −2.50 at 1,000. At the larger budget the first task calls for 100 clusters per class from 200 candidates. Small clusters could constrain which examples can be chosen. Cluster sizes were not recorded, so the cause of the reversal remains open. The GPU runs did not include TEAL, Rainbow or MERS.
