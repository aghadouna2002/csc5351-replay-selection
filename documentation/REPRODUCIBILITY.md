# Reproducing the CIFAR-100 results

[Project overview](../README.md) · [Paper](paper/CSC5351_Final_Paper.pdf) · [Data](../data/README.md) · [Selection rules and published comparisons](METHODS.md)

The archive contains 172 reduced-model runs and 96 full-model runs. Start with the saved results to check the paper. Retraining is a separate, optional step. Run the commands below from the repository root.

## 1. Check the archive without a GPU or dataset

With Python 3.12 and the standard library, run

```bash
python src/verify_results.py
```

The verifier checks the run keys against each JSON configuration and checks the CPU schedule. For sequential training it recomputes final accuracy, forgetting, backward transfer and average incremental accuracy from each task matrix. It checks paired gains, intervals, wins and pooled mean gains. Joint training has one accuracy and no sequence of tasks.

A successful check ends with `All 268 CIFAR-100 runs, paired gains, confidence intervals and pooled CPU gains passed.`

| Experiment | Calculation | Runs |
|---|---|---:|
| 02 | Five seeds × (two controls + four rules at three budgets + three strata at two budgets) | 100 |
| 03 | Three seeds × four published-rule variants × two budgets | 24 |
| 04 | Three seeds × four diversity rules × two budgets | 24 |
| 05 | Three seeds × four rules × two robustness settings | 24 |
| 06 | Analysis of 02–05 | 0 |
| 07 | Five seeds × 18 replay settings + three seeds × two controls | 96 |

## 2. Set up the analysis environment

Use a new virtual environment. These commands use Bash on Linux or macOS.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In PowerShell, use the interpreter directly. Keep using the same interpreter for the later commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/verify_statistics.py
```

The following versions were used to verify the saved numbers and render the README plot on Windows x86-64. The original training machines did not record a complete environment lock.

| Component | Local verification environment |
|---|---|
| Python | 3.12.16 |
| NumPy and pandas | 2.5.5 and 3.1.2 |
| SciPy and statsmodels | 1.18.1 and 0.15.0 |
| Matplotlib | 3.11.2 |
| PyTorch and scikit-learn | 2.16.0 CPU and 1.10.0 |
| IPython and nbformat | 9.19.1 and 5.11.1 |

For a lightweight statistical check in a clean environment, install only SciPy and statsmodels. Matplotlib is needed for the chart. Training and all notebook analyses use the broader [requirements](../requirements.txt). Record a new run’s actual package versions with `python -m pip freeze` and the device with `python -m torch.utils.collect_env`.

## 3. Check the statistics and rebuild the overview figure

```bash
python src/verify_statistics.py
python src/scripts/plot_replay_gains.py
```

The [statistical check](../src/verify_statistics.py) reconstructs the matched pairs from the worker CSVs and recomputes two-sided paired t-tests. It uses statsmodels to adjust the p-values independently of the project’s own Holm implementation. Expect 31 CPU tests by budget, 14 pooled CPU tests and 15 GPU tests. The [chart script](../src/scripts/plot_replay_gains.py) reads the two paired result tables and overwrites only [the overview PNG](replay_gains.png).

### What counts as a pair?

Each row of a worker CSV represents a combination of seed, budget `M`, selection rule, replay method and noise rate. Keep training scale, method, noise and budget fixed. Subtract the random baseline on each shared seed, then average those differences. Three-seed comparisons use seeds 0–2, even when five baseline runs are available.

For example, at 200 slots the three-seed TEAL mean is 9.60%. Random replay averages 7.66% on those three seeds and 7.76% on all five. Using the underlying unrounded values gives a paired gain of 1.93 points. Subtracting rounded table cells can differ by a hundredth of a point.

For each comparison the interval is the mean difference plus or minus the two-sided 95% Student t critical value times the standard error. These are individual intervals. Holm adjustment applies to the t-test p-values within each budget and scale. For the pooled analysis we average each seed’s differences over available budgets first, then correct across 14 rules. Combining the two training scales would change the question.

### What is in a worker CSV?

| Field | Interpretation |
|---|---|
| `R[t][j]` | Percentage correct on task j after learning task t, restricted to seen classes. The last row contains ten accuracies. |
| `acc`, `aia` | Mean of the last row and mean of all row means, respectively. |
| `forgetting`, `bwt` | Mean drop from an earlier maximum and mean change from initial task accuracy, respectively, over the nine old tasks. |
| `buf_miscls_new` | Mean across tasks of the fraction of new buffer entries misclassified on entry. |
| `buf_frac_*`, `buf_noisy_frac` | Fractions of the final buffer in each group and with changed labels. Multiply by 100 for percentages. |
| `t_total` | Recorded seconds per run. Worker overlap and cached task-1 models affect timing. |

### Trace the paper to the data

| Evidence | Source |
|---|---|
| Table I | [Published studies and protocol differences](METHODS.md#published-comparisons) |
| Table II and Fig. 2 | [Reduced-model accuracy and forgetting](../results/exp06_statistics/table2_cifar100_main.csv) and [paired tests](../results/exp06_statistics/paired_tests_vs_random.csv) |
| Pooled gains | [Per-rule pooled comparisons](../results/exp06_statistics/pooled_vs_random.csv) |
| H3 | [Within-stratum comparisons against fixed random picks](../results/exp04_cifar100_diversity/within_strata_vs_mix_random.csv) |
| Table III | [Robustness results](../results/exp05_cifar100_robustness/table_robustness.csv) and [paired gains](../results/exp05_cifar100_robustness/paired_gains_by_setting.csv) |
| Table IV and Fig. 3 | [Full-model accuracy](../results/exp07_cifar100_gpu/table4_accuracy.csv), [paired tests](../results/exp07_cifar100_gpu/paired_gains_vs_random.csv) and [both scales](../results/exp07_cifar100_gpu/fig_strata_by_budget_both_scales.png) |

To regenerate the analysis tables in a separate copy, leave `REPLAYSEL_RESULTS` unset and run notebooks 02 through 07 in order. Their output paths point into `results/`. Notebook 04 displays the saved task-1 diagnostic when the image cache is absent. With the cache present, that optional cell trains the task-1 model again. Notebook 06 aggregates the CPU runs. Notebook 07 reads GPU results separately.

## 4. Optional training from scratch

Install a CUDA-enabled PyTorch build for the GPU grid. The reduced grid can run in a CPU-only environment. The scripts use bfloat16 autocast on CPU and float16 autocast with gradient scaling on CUDA. Training expects a CIFAR-100 image cache under `data/processed/`.

```bash
bash src/scripts/get_data.sh
export REPLAYSEL_RESULTS=reruns
python src/run_grid.py configs/exp02_cifar100_strata.json --device cpu --dry-run
python src/run_grid.py configs/exp07_cifar100_gpu.json --device cuda --dry-run
```

A fresh output directory lists 100 and 96 jobs respectively. A dry run only enumerates jobs. It does not verify CUDA availability or train a model. The CPU schedule below covers all 172 reduced-model runs. Hiding CUDA for that command keeps the automatic queue on CPU.

```bash
CUDA_VISIBLE_DEVICES="" python src/run_queue.py configs/schedule_cifar100.json --worker 0 --threads 1
python src/run_grid.py configs/exp07_cifar100_gpu.json --device cuda
unset REPLAYSEL_RESULTS
```

For PowerShell, prepare the data with Git Bash or use these equivalent commands. Run the training commands only when ready for the full grid. The CPU loop uses the four configurations directly and forces the CPU.

```powershell
git clone --depth 1 https://github.com/cyizhuo/CIFAR-100-dataset data/raw/cifar-100-dataset
$python = ".\.venv\Scripts\python.exe"
& $python src/scripts/prepare_cifar_folder.py data/raw/cifar-100-dataset data/processed/cifar100.npz
$env:REPLAYSEL_RESULTS = "reruns"
Get-ChildItem configs/exp0[2-5]*.json | ForEach-Object {
    & $python src/run_grid.py $_.FullName --device cpu --threads 1
}
& $python src/run_grid.py configs/exp07_cifar100_gpu.json --device cuda
Remove-Item Env:REPLAYSEL_RESULTS
```

Training runs go to `reruns/` and skip completed keys on restart. The original CPU schedule used two worker IDs, 0 and 1, with one thread each. The GPU logs show three workers. To split a fresh grid over three processes, give them distinct `--shard` values of `0/3`, `1/3` and `2/3`. Check memory capacity first. An interrupted queue may leave a marker under `reruns/.claims/`. Check the job and worker status before clearing any stale marker.

Run the analysis of fresh results in a second copy with its archived `runs*.csv` files replaced by the corresponding new ones. Mixing old and new rows can silently change which duplicate a notebook uses. Keep the archive checks on the original checkout because they compare against the submitted numbers.

## Limitations

* **Training scale.** Model width, epochs, data volume and scoring passes changed together. The GPU comparison cannot attribute a gain to one of those changes.
* **Selection.** Quotas shrink after each task. A target group with too few candidates borrows nearby ranks. End-of-training proportions do not describe every example replayed earlier.
* **Uncertainty.** Five seeds limit statistical resolution. With five nonzero differences, even five wins give a minimum two-sided exact signed-rank p-value of 0.0625. Three-seed results are particularly sensitive to individual runs.
* **Tuning.** The pilot informed the ratios. There was no validation split or search for optimal weights. The power calculations use observed effects and serve only as rough planning estimates.
* **Available evidence.** The CIFAR-10 pilot has reported summaries. The CIFAR-100 archive contains task matrices, diagnostics and GPU logs, without checkpoints or per-image predictions. Checking saved metrics does not reproduce training.
* **Run provenance.** The original GPU queue used the label `exp02_cifar100_strata` in its logs. The repository groups these files under exp07. The original GPU data helper tried the official source before a PNG fallback. The logs do not identify which path succeeded. The two sources can differ in example order. Data revisions, library versions and device arithmetic can change results even with the same seed.
