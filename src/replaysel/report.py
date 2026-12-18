"""Tables and figures shared by the notebooks, the paper and the slides (style matches the slide deck)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .io import load_results
from .stats import paired_vs

ROOT = Path(__file__).resolve().parents[2]
import os
RES = ROOT / os.environ.get('REPLAYSEL_RESULTS', 'results')  # results_gpu for the GPU runs
EXPS = ['exp02_cifar100_strata', 'exp03_cifar100_baselines', 'exp04_cifar100_diversity', 'exp05_cifar100_robustness']

COL = {'low': '#3B75C5', 'mid': '#5BAEA8', 'high': '#E1B16B', 'extreme': '#C96360', 'navy': '#172941',
       'teal': '#18A9AA', 'gray': '#64778D', 'light': '#DFE7F0'}
BUDGET_COL = {200: '#3B75C5', 500: '#18A9AA', 1000: '#E1B16B', 100: '#3B75C5'}
ORDER = ['finetune', 'random', 'low_only', 'mid_only', 'high_only', 'extreme_only', 'mix_random', 'adaptive_mix',
         'filter20_random', 'rainbow', 'speed', 'teal', 'kmeans', 'kcenter', 'mix_kmeans', 'mix_kcenter', 'joint']
LABELS = {'finetune': 'Fine-tune (no buffer)', 'random': 'Random', 'low_only': 'Low only', 'mid_only': 'Mid only',
          'high_only': 'High only', 'extreme_only': 'Extreme only (top 5%)', 'mix_random': 'Fixed mix 25/50/25/0',
          'adaptive_mix': 'Adaptive mix (ours)', 'filter20_random': 'Filter 20% + random',
          'rainbow': 'Rainbow Memory', 'speed': 'Speed-based (SBS)', 'teal': 'TEAL', 'kmeans': 'K-means',
          'kcenter': 'k-center', 'mix_kmeans': 'Fixed mix + K-means', 'mix_kcenter': 'Fixed mix + k-center',
          'joint': 'Joint (all data)', 'interval': 'Interval (RM-style)', 'drop5_random': 'Drop top 5%, random'}
SHORT = {**LABELS, 'extreme_only': 'Extreme only', 'mix_random': 'Fixed mix', 'adaptive_mix': 'Adaptive mix',
         'filter20_random': 'Filter 20%', 'mix_kmeans': 'Mix + K-means', 'mix_kcenter': 'Mix + k-center',
         'finetune': 'Fine-tune', 'speed': 'Speed (SBS)'}


_STYLE = {'mode': 'paper'}


def set_mode(mode):
    """'paper': Times-compatible serif (Liberation Serif) to match the IEEE text; 'slides': Inter (deck font)."""
    _STYLE['mode'] = mode


def style():
    for f in Path('/usr/share/fonts/truetype/liberation').glob('LiberationSerif*.ttf'):
        font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    if _STYLE['mode'] == 'slides':
        fam = 'Inter' if 'Inter' in names else 'DejaVu Sans'
    else:
        fam = next((n for n in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if n in names), 'serif')
    plt.rcParams.update({'font.family': fam, 'font.size': 8, 'mathtext.fontset': 'stix',
                         'axes.edgecolor': '#9AA8B8', 'axes.labelcolor': '#172941', 'xtick.color': '#3C4E65',
                         'ytick.color': '#3C4E65', 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 300, 'savefig.bbox': 'tight', 'legend.frameon': False})


def load_all():
    """All CIFAR-100 runs (exp02-exp05) in one frame with an 'exp' column; seeds pair across experiments."""
    frames = []
    for e in EXPS:
        d = load_results(RES / e)
        if len(d):
            frames.append(d.assign(exp=e))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_gpu():
    """exp07: the full-scale GPU runs (separate setting; not pooled with the CPU runs)."""
    d = load_results(RES / 'exp07_cifar100_gpu')
    return d.assign(exp='exp07_cifar100_gpu') if len(d) else d


def er_clean(df):
    return df[(df.method.isin(['er', 'joint'])) & (df.noise == 0)]


def pm(s, digits=1):
    s = s.dropna()
    if len(s) == 0:
        return '–'
    sd = s.std(ddof=1) if len(s) > 1 else 0.0
    return f'{s.mean():.{digits}f}±{sd:.{digits}f}'


def main_table(df, budgets=(200, 500, 1000), rules=None, metric_cols=('acc', 'forgetting')):
    """Mean ± SD over seeds of each metric, per rule and budget (fine-tune/joint do not depend on M)."""
    d = er_clean(df)
    rules = rules or [r for r in ORDER if r in set(d.rule)]
    out = {}
    for r in rules:
        rr = d[d.rule == r]
        cells = {}
        for M in budgets:
            sub = rr if r in ('finetune', 'joint') else rr[rr.M == M]
            for m in metric_cols:
                cells[(f'M={M}', m)] = pm(sub[m])
            cells[(f'M={M}', 'n')] = sub.seed.nunique()
        out[LABELS.get(r, r)] = cells
    return pd.DataFrame(out).T


def gains(df, budgets=(200, 500, 1000), base='random', metric='acc'):
    d = er_clean(df)
    d = d[d.M.isin(budgets)]
    return paired_vs(d, base=base, metric=metric)


def plot_gains(G, rules, budgets, path=None, title=None, figsize=(3.45, 3.0)):
    """Horizontal bars: paired gain over random (mean, 95% CI) per rule; one bar per budget."""
    style()
    rules = [r for r in rules if r in set(G.rule)]
    fig, ax = plt.subplots(figsize=figsize)
    h = 0.8 / len(budgets)
    for i, M in enumerate(budgets):
        g = G[G.M == M].set_index('rule').reindex(rules)
        y = np.arange(len(rules)) - 0.4 + h * (i + 0.5)
        err = np.vstack([g.mean_diff - g.ci_lo, g.ci_hi - g.mean_diff])
        ax.barh(y, g.mean_diff, h * 0.9, color=BUDGET_COL.get(M, COL['gray']), label=f'M = {M} ({M // 100}/class)',
                xerr=np.nan_to_num(err), error_kw=dict(lw=0.6, capsize=1.5, ecolor='#3C4E65'))
    ax.axvline(0, color='#172941', lw=0.8)
    ax.set_yticks(np.arange(len(rules)))
    ax.set_yticklabels([SHORT.get(r, r) for r in rules])
    ax.invert_yaxis()
    ax.set_xlabel('Gain in final accuracy over random replay (points)')
    ax.legend(fontsize=7, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=len(budgets), handlelength=1, columnspacing=0.8)
    if title:
        ax.set_title(title, fontsize=8, loc='left')
    ax.grid(axis='x', color='#DFE7F0', lw=0.6)
    ax.set_axisbelow(True)
    if path:
        fig.savefig(path)
    return fig


def strata_by_budget(df, pilot_csv=RES / 'exp01_pilot_cifar10' / 'paired_gains_reported.csv', include_gpu=True):
    """Gain over random of each single stratum vs final images per class, CIFAR-100 (this work) and CIFAR-10
    (pilot, as reported)."""
    rows = []
    G = gains(df, budgets=(200, 500, 1000))
    for _, r in G[G.rule.isin(['low_only', 'mid_only', 'high_only', 'extreme_only'])].iterrows():
        rows.append({'dataset': 'CIFAR-100', 'per_class': r.M // 100, 'stratum': r.rule[:-5], 'gain': r.mean_diff,
                     'ci_lo': r.ci_lo, 'ci_hi': r.ci_hi, 'n': r.n})
    gpu = load_gpu() if include_gpu else []
    if len(gpu):
        for _, r in gains(gpu, budgets=(200, 500, 1000)).query("rule in ['low_only','mid_only','high_only','extreme_only']").iterrows():
            rows.append({'dataset': 'CIFAR-100, full scale (GPU)', 'per_class': r.M // 100, 'stratum': r.rule[:-5],
                         'gain': r.mean_diff, 'ci_lo': r.ci_lo, 'ci_hi': r.ci_hi, 'n': r.n})
    if Path(pilot_csv).exists():
        p = pd.read_csv(pilot_csv)
        for _, r in p[p.rule.isin(['low_only', 'mid_only', 'high_only', 'extreme_only'])].iterrows():
            for M, col in ((100, 'gain_M100'), (500, 'gain_M500')):
                if pd.notna(r[col]):
                    rows.append({'dataset': 'CIFAR-10 (pilot)', 'per_class': M // 10, 'stratum': r.rule[:-5],
                                 'gain': r[col], 'ci_lo': np.nan, 'ci_hi': np.nan, 'n': 5})
    return pd.DataFrame(rows)


def plot_strata_by_budget(S, path=None, figsize=(3.45, 2.3)):
    style()
    panels = [d for d in ['CIFAR-100', 'CIFAR-100, full scale (GPU)', 'CIFAR-10 (pilot)'] if d in set(S.dataset)]
    titles = {'CIFAR-100': 'C-100, CPU scale', 'CIFAR-100, full scale (GPU)': 'C-100, full scale',
              'CIFAR-10 (pilot)': 'C-10, pilot'}
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True, gridspec_kw=dict(wspace=0.08))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, panels):
        sub = S[S.dataset == ds]
        for s in ['low', 'mid', 'high', 'extreme']:
            q = sub[sub.stratum == s].sort_values('per_class')
            if not len(q):
                continue
            ax.plot(q.per_class, q.gain, '-o', color=COL[s], ms=3.5, lw=1.4, label=s)
            if q.ci_lo.notna().any():
                ax.fill_between(q.per_class, q.ci_lo, q.ci_hi, color=COL[s], alpha=0.12, lw=0)
        ax.axhline(0, color='#172941', lw=0.8)
        ax.set_xscale('log')
        ticks = sorted(sub.per_class.unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_title(titles.get(ds, ds), fontsize=7.5, loc='left')
        ax.set_xlabel('Stored images per class' if len(panels) < 3 else '')
        ax.grid(axis='y', color='#DFE7F0', lw=0.6)
    axes[0].set_ylabel('Gain over random (points)')
    if len(panels) >= 3:
        fig.supxlabel('Stored images per class (log scale)', fontsize=8, y=-0.08)
    h, l = axes[0].get_legend_handles_labels()
    if not h:
        h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc='upper center', ncol=4, bbox_to_anchor=(0.5, -0.16), handlelength=1.4, columnspacing=1.2)
    if path:
        fig.savefig(path)
    return fig


def plot_adaptive_weights(anchors, mix=(0.25, 0.5, 0.25, 0.0), path=None, figsize=(3.45, 1.55)):
    """Stacked shares of the budget-adaptive mix vs per-class quota (log axis), fixed mix for reference."""
    from .selection import adaptive_weights
    style()
    q = np.logspace(0, np.log10(200), 200)
    W = np.array([adaptive_weights(x, anchors) for x in q])
    fig, ax = plt.subplots(figsize=figsize)
    ax.stackplot(q, W.T, colors=[COL['low'], COL['mid'], COL['high'], COL['extreme']],
                 labels=['low', 'mid', 'high', 'extreme'], alpha=0.95)
    for a in anchors:
        ax.axvline(a[0], color='white', lw=0.8, ls=':')
    ax.set_xscale('log')
    ax.set_xlim(1, 200)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(['1', '2', '5', '10', '20', '50', '100', '200'])
    ax.minorticks_off()
    ax.set_xlabel('Buffer slots per class at selection time (q)')
    ax.set_ylabel('Share of slots')
    ax.legend(fontsize=6.5, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), handlelength=1, columnspacing=0.8)
    for yv in (mix[0], mix[0] + mix[1]):
        ax.axhline(yv, color='#172941', lw=0.9, ls=(0, (4, 2)))
    ax.text(150, mix[0] + mix[1] + 0.02, 'fixed mix', fontsize=6.5, color='#172941', ha='right', va='bottom')
    if path:
        fig.savefig(path)
    return fig


def robustness_table(df):
    d = df[(df.M == 500) & (df.rule.isin(['random', 'filter20_random', 'mix_random', 'adaptive_mix']))]
    rows = {}
    for label, sub in (('ER (clean)', d[(d.method == 'er') & (d.noise == 0)]),
                       ('DER++ (clean)', d[(d.method == 'derpp') & (d.noise == 0)]),
                       ('ER, 20% label noise', d[(d.method == 'er') & (d.noise > 0)])):
        for r in ['random', 'filter20_random', 'mix_random', 'adaptive_mix']:
            s = sub[sub.rule == r]
            rows.setdefault(SHORT[r], {})[(label, 'acc')] = pm(s.acc)
            rows[SHORT[r]][(label, 'n')] = s.seed.nunique()
            if label.startswith('ER, 20%'):
                rows[SHORT[r]][(label, 'noisy in buffer %')] = pm(100 * s.buf_noisy_frac)
    return pd.DataFrame(rows).T


def setting_gains(df):
    """Paired gains over random at M = 500 for each replay setting (ER, DER++, ER + 20% noise)."""
    d = df[df.M == 500]
    out = []
    for label, sub in (('ER', d[(d.method == 'er') & (d.noise == 0)]), ('DER++', d[(d.method == 'derpp') & (d.noise == 0)]),
                       ('ER + 20% noise', d[(d.method == 'er') & (d.noise > 0)])):
        if len(sub):
            out.append(paired_vs(sub, group=('M',)).assign(setting=label))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def diagnostics_table(df, budgets=(200, 1000)):
    d = er_clean(df)
    d = d[d.M.isin(budgets) & ~d.rule.isin(['finetune', 'joint'])]
    cols = ['buf_miscls_new', 'buf_frac_low', 'buf_frac_mid', 'buf_frac_high', 'buf_frac_extreme']
    T = (d.groupby(['M', 'rule'])[cols].mean() * 100).round(1)
    T.columns = ['% misclassified on entry', '% low', '% mid', '% high', '% extreme']
    return T
