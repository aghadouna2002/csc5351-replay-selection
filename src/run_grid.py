"""Run one experiment grid from a JSON config (resumable, shardable).

    python src/run_grid.py configs/exp02_cifar100_strata.json                 # whole grid, one process
    python src/run_grid.py configs/exp02_cifar100_strata.json --shard 0/2     # half of the jobs (run 1/2 in parallel)

Each finished run is appended to results/<exp>/runs[_shardK].csv; already-finished runs are skipped, so the
grid can be stopped and resumed. Jobs are ordered seed-major so the cached task-1 model is reused.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def build_cfg(c, device):
    import torch
    from replaysel.data import load_data, Prep, STATS
    from replaysel.models import build_model
    xtr, ytr, xte, yte, _ = load_data(c['dataset'], c.get('data_source', 'npz'),
                                      str(ROOT / c.get('data_root', 'data/processed')), c.get('n_per_class'),
                                      synthetic_sizes=tuple(c.get('synthetic_sizes', (60, 20))))
    n_classes = 10 if c['dataset'] == 'cifar10' else 100
    cfg = dict(X=xtr.to(device), Y=ytr.to(device), Xte=xte.to(device), Yte=yte.to(device),
               prep=Prep(*STATS[c['dataset']], device, channels_last=c['hparams'].get('CHANNELS_LAST', False)), model_fn=lambda: build_model(c['model'], n_classes),
               N_CLASSES=n_classes, TAG=c['name'])
    for k, v in c['hparams'].items():
        cfg[k] = tuple(v) if k in ('CUTS', 'MIX') else v
    if 'ADAPTIVE_ANCHORS' in cfg:
        cfg['ADAPTIVE_ANCHORS'] = [(a[0], tuple(a[1])) for a in cfg['ADAPTIVE_ANCHORS']]
    return cfg


def jobs_of(c):
    """Seed-major job list: (seed, M, rule, method, noise)."""
    jobs = []
    for seed in c['seeds']:
        for block in c['blocks']:
            if seed not in block.get('seeds', c['seeds']):
                continue
            for method in block.get('methods', ['er']):
                for noise in block.get('noise', [0.0]):
                    if block.get('baselines'):
                        for b in block['baselines']:
                            jobs.append((seed, 0, b, 'joint' if b == 'joint' else method, noise))
                    for M in block.get('budgets', []):
                        for r in block['rules']:
                            jobs.append((seed, M, r, method, noise))
    seen, out = set(), []
    for j in jobs:
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--shard', default='0/1', help='k/n: run every n-th job starting at k')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('THREADS', '1')))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--max-minutes', type=float, default=None, help='stop after this many minutes')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    c = json.loads(Path(a.config).read_text())
    k, n = map(int, a.shard.split('/'))
    out_dir = ROOT / os.environ.get('REPLAYSEL_RESULTS', 'results') / c['name']
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / (f'runs_shard{k}.csv' if n > 1 else 'runs.csv')

    import torch
    torch.set_num_threads(a.threads)
    from replaysel.io import load_done, append_row, run_key
    from replaysel.cl import run_cl, run_joint
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)

    _, done = load_done(sorted(out_dir.glob('runs*.csv')))
    jobs = [j for i, j in enumerate(jobs_of(c)) if i % n == k]
    todo = [j for j in jobs if run_key(*j) not in done]
    print(f'[{c["name"]} shard {k}/{n}] {len(jobs) - len(todo)} done, {len(todo)} to go | device={device} '
          f'threads={a.threads}', flush=True)
    if a.dry_run or not todo:
        for j in todo[:20]:
            print('  ', j)
        return
    cfg = build_cfg(c, device)
    hp = c['hparams']
    t_start = time.time()
    for i, (seed, M, rule, method, noise) in enumerate(todo, 1):
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print('time budget reached; stopping (resume later)', flush=True)
            break
        t0 = time.time()
        if rule == 'joint':
            row = run_joint(cfg, seed, hp.get('JOINT_EPOCHS', hp['EPOCHS']))
        else:
            row = run_cl(cfg, seed, M, rule, method=method, noise=noise, diag=c.get('diag', True))
        append_row(out_csv, row)
        print(f'[{i}/{len(todo)}] seed={seed} M={M:<5} {rule:<22} {method:<5} noise={noise:.1f} '
              f'acc={row["acc"]:5.2f} F={row.get("forgetting", float("nan")):5.2f} ({time.time() - t0:.0f}s, '
              f'total {(time.time() - t_start) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
