"""Paired comparisons against a baseline rule (matched by seed), multiple-testing correction and power."""
import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (family = the comparisons passed in)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for r, i in enumerate(idx):
        running = max(running, min(1.0, (m - r) * p[i]))
        out[i] = running
    return out


def paired_vs(res, base='random', metric='acc', group=('M',), rules=None):
    """For each group (e.g. budget) and rule: mean paired difference vs base, its SD, 95% CI, wins,
    paired t-test and Wilcoxon signed-rank p-values, Holm-adjusted within the group, and Cohen's d_z."""
    rows = []
    for gkey, gdf in res.groupby(list(group)):
        gkey = gkey if isinstance(gkey, tuple) else (gkey,)
        b = gdf[gdf.rule == base].set_index('seed')[metric]
        for rule in (rules or sorted(gdf.rule.unique())):
            if rule == base:
                continue
            a = gdf[gdf.rule == rule].set_index('seed')[metric]
            d = (a - b).dropna()
            n = len(d)
            if n == 0:
                continue
            sd = d.std(ddof=1) if n > 1 else np.nan
            se = sd / np.sqrt(n) if n > 1 else np.nan
            tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
            p_t = stats.ttest_1samp(d, 0).pvalue if n > 1 and sd > 0 else np.nan
            try:
                p_w = stats.wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue if n > 1 else np.nan
            except ValueError:
                p_w = np.nan
            rows.append({**dict(zip(group, gkey)), 'rule': rule, 'n': n, 'mean_diff': d.mean(), 'sd_diff': sd,
                         'ci_lo': d.mean() - tcrit * se, 'ci_hi': d.mean() + tcrit * se,
                         'wins': int((d > 0).sum()), 'p_t': p_t, 'p_wilcoxon': p_w,
                         'd_z': d.mean() / sd if n > 1 and sd > 0 else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out['p_t_holm'] = np.nan
        for _, idx in out.groupby(list(group)).groups.items():
            out.loc[idx, 'p_t_holm'] = holm(out.loc[idx, 'p_t'].values)
    return out


def seeds_needed(sd_diff, effect, alpha=0.05, power=0.8):
    """Seeds needed for a two-sided paired t-test to detect `effect` (points) with given SD of differences."""
    if not np.isfinite(sd_diff) or sd_diff <= 0 or effect == 0:
        return np.nan
    # Integer search also handles effects for which the continuous root is below 2.
    def enough(n):
        cutoff = stats.t.isf(alpha / 2, n - 1)
        shift = abs(effect) * np.sqrt(n) / sd_diff
        # Symmetry avoids cancellation in the negative tail for large effects.
        prob = stats.nct.sf(cutoff, n - 1, shift) + stats.nct.sf(cutoff, n - 1, -shift)
        return prob >= power

    lo, hi = 1, 2
    while not enough(hi):
        if hi >= 2**30:
            return np.nan
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def mde(sd_diff, n, alpha=0.05, power=0.8):
    """Minimum detectable paired effect (points) with n seeds."""
    if not np.isfinite(sd_diff) or n < 2:
        return np.nan
    from statsmodels.stats.power import TTestPower
    return float(TTestPower().solve_power(nobs=n, alpha=alpha, power=power, alternative='two-sided') * sd_diff)


def mixed_rule_effect(res, rule, base='random', metric='acc'):
    """Pooled paired difference across budgets: difference rule - base per (seed, M), then a one-sample t-test
    on the per-seed average over budgets (seeds are the independent units)."""
    piv = res[res.rule.isin([rule, base])].pivot_table(index=['seed', 'M'], columns='rule', values=metric)
    if rule not in piv or base not in piv:
        return np.nan, np.nan, 0
    d = (piv[rule] - piv[base]).dropna().groupby(level='seed').mean()
    if len(d) < 2:
        return d.mean(), np.nan, len(d)
    return d.mean(), stats.ttest_1samp(d, 0).pvalue, len(d)
