"""Recompute paired significance tests from the archived runs, without training."""
from collections import defaultdict
from statistics import mean

from scipy.stats import ttest_rel, ttest_1samp
from statsmodels.stats.multitest import multipletests

from verify_results import ROOT, audit_runs, check, match, rows


def verify_family(observed, stored, precision):
    """Compare unrounded p-values before and after Holm adjustment."""
    check(observed.keys() == stored.keys(), ("rules", observed.keys() ^ stored.keys()))
    names = sorted(observed)
    adjusted = multipletests([observed[k] for k in names], method="holm")[1]
    for name, p_holm in zip(names, adjusted):
        raw, corrected = stored[name]
        match(observed[name], raw, (name, "paired test"), precision)
        match(p_holm, corrected, (name, "Holm correction"), precision)


def verify_scale(data, path, pooled_path=None):
    scores = defaultdict(lambda: defaultdict(dict))
    for (seed, budget, rule, method, noise), row in data.items():
        if budget > 0 and method == "er" and not noise:
            scores[budget][rule][seed] = float(row["acc"])
    expected = defaultdict(dict)
    for row in rows(path):
        group = expected[int(row["M"])]
        check(row["rule"] not in group, ("duplicate", row["rule"]))
        group[row["rule"]] = (row["p_t"], row["p_t_holm"])
    check(scores.keys() == expected.keys(), "budgets")
    differences = defaultdict(lambda: defaultdict(list))
    count = 0
    for budget, group in sorted(scores.items()):
        observed = {}
        for rule, values in group.items():
            if rule == "random":
                continue
            seeds = sorted(values)
            treatment = [values[s] for s in seeds]
            control = [group["random"][s] for s in seeds]
            observed[rule] = ttest_rel(treatment, control).pvalue
            for s, a, b in zip(seeds, treatment, control):
                differences[rule][s].append(a - b)
        verify_family(observed, expected[budget], 0.000051 if pooled_path else 1e-9)
        count += len(observed)
    print(f"{count} per-budget paired tests and Holm adjustments passed")
    if pooled_path:
        pooled = {}
        for rule, by_seed in differences.items():
            pooled[rule] = ttest_1samp([mean(g) for g in by_seed.values()], 0).pvalue
        saved = {r["rule"]: (r["p"], r["p_holm"]) for r in rows(pooled_path)}
        verify_family(pooled, saved, 0.000051)
        print(f"{len(pooled)} pooled tests and Holm adjustments passed")


if __name__ == "__main__":
    cpu = {}
    for experiment in (2, 3, 4, 5):
        batch = audit_runs(experiment)
        check(cpu.keys().isdisjoint(batch), "duplicate CPU keys")
        cpu.update(batch)
    folder = ROOT / "results" / "exp06_statistics"
    verify_scale(cpu, folder / "paired_tests_vs_random.csv", folder / "pooled_vs_random.csv")
    verify_scale(audit_runs(7), ROOT / "results" / "exp07_cifar100_gpu" / "paired_gains_vs_random.csv")
