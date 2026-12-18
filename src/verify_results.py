"""Audit the archived runs using only the standard library. Run from the repository root."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from run_grid import jobs_of
from run_queue import ordered_jobs

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def check(ok, context):
    if not ok:
        raise ValueError(f"Mismatch: {context}")


def match(actual, expected, context, tolerance=1e-7):
    check(abs(actual - float(expected)) <= tolerance, (context, actual, expected))


def audit_runs(number):
    config = next((ROOT / "configs").glob(f"exp{number:02d}_*.json"))
    cfg = json.loads(config.read_text(encoding="utf-8"))
    folder = ROOT / "results" / cfg["name"]
    runs = {}
    for path in sorted(folder.glob("runs*.csv")):
        for row in rows(path):
            key = (int(row["seed"]), int(row["M"]), row["rule"], row["method"], float(row["noise"]))
            check(key not in runs, ("duplicate", key))
            runs[key] = row
            if row["rule"] == "joint":
                check(0 <= float(row["acc"]) <= 100, key)
                continue
            matrix = json.loads(row["R"])
            n = cfg["hparams"]["N_TASKS"]
            check([len(r) for r in matrix] == list(range(1, n + 1)), key)
            check(all(0 <= x <= 100 for r in matrix for x in r), key)
            final = matrix[-1]
            old = range(n - 1)
            match(mean(final), row["acc"], key)
            match(mean(mean(r) for r in matrix), row["aia"], key)
            match(mean(final[j] - matrix[j][j] for j in old), row["bwt"], key)
            drops = [max(r[j] for r in matrix[j:-1]) - final[j] for j in old]
            match(mean(drops), row["forgetting"], key)
            if key[1]:
                fractions = [float(row["buf_frac_" + s]) for s in ("low", "mid", "high", "extreme")]
                match(sum(fractions), 1, key)
                if key[2] in ("adaptive_mix", "mix_random"):
                    match(fractions[-1], 0, key)
    check(set(runs) == set(jobs_of(cfg)), (cfg["name"], "run coverage"))
    print(cfg["name"], len(runs), "verified")
    return runs


def audit_pairs(runs, path):
    by_rule = defaultdict(dict)
    for (seed, budget, rule, method, noise), row in runs.items():
        if budget and method == "er" and noise == 0:
            by_rule[budget, rule][seed] = float(row["acc"])
    expected = {key for key in by_rule if key[1] != "random"}
    pooled = defaultdict(lambda: defaultdict(list))
    for row in rows(path):
        key = int(row["M"]), row["rule"]
        expected.remove(key)
        diff = []
        for seed, acc in by_rule[key].items():
            delta = acc - by_rule[key[0], "random"][seed]
            diff.append(delta)
            pooled[key[1]][seed].append(delta)
        n = len(diff)
        match(n, row["n"], key)
        match(sum(d > 0 for d in diff), row["wins"], key)
        width = {3: 4.30265273, 5: 2.77644511}[n] * stdev(diff) / math.sqrt(n)
        for col, x in [("mean_diff", mean(diff)), ("sd_diff", stdev(diff)),
                       ("ci_lo", mean(diff) - width), ("ci_hi", mean(diff) + width)]:
            match(x, row[col], (key, col), 0.000051)
    check(not expected, expected)
    return pooled


def main():
    cpu = {}
    for number in (2, 3, 4, 5):
        part = audit_runs(number)
        check(cpu.keys().isdisjoint(part), "duplicate CPU runs")
        cpu.update(part)
    schedule = json.loads((ROOT / "configs/schedule_cifar100.json").read_text(encoding="utf-8"))
    check({j for _, _, j in ordered_jobs(schedule)} == set(cpu), "CPU schedule")
    gpu = audit_runs(7)
    check((len(cpu), len(gpu)) == (172, 96), "run totals")
    stats = ROOT / "results/exp06_statistics"
    pooled = audit_pairs(cpu, stats / "paired_tests_vs_random.csv")
    audit_pairs(gpu, ROOT / "results/exp07_cifar100_gpu/paired_gains_vs_random.csv")
    for row in rows(stats / "pooled_vs_random.csv"):
        seeds = pooled.pop(row["rule"])
        match(mean(mean(v) for v in seeds.values()), row["mean_gain"], row["rule"], 0.000051)
    check(not pooled, "pooled coverage")
    print("All 268 CIFAR-100 runs, paired gains, confidence intervals and pooled CPU gains passed.")


if __name__ == "__main__":
    main()
