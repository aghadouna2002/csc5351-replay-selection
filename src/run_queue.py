"""Dynamic job queue over several experiment configs (two or more workers share the CPU/GPU).

    python src/run_queue.py configs/schedule_cifar100.json --worker 0 &
    python src/run_queue.py configs/schedule_cifar100.json --worker 1 &

The schedule lists (config, seeds, blocks) entries in priority order. Workers walk the same ordered job list and
claim jobs atomically (O_EXCL marker files), so the most important runs finish first and partial completion stays
balanced across seeds. Finished runs go to results/<exp>/runs_w<worker>.csv; restarting skips them."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def block_jobs(block, seed):
    if seed not in block.get("seeds", [seed]):
        return []
    jobs = []
    for method in block.get('methods', ['er']):
        for noise in block.get('noise', [0.0]):
            for b in block.get('baselines', []):
                jobs.append((seed, 0, b, 'joint' if b == 'joint' else method, noise))
            for M in block.get('budgets', []):
                for r in block['rules']:
                    jobs.append((seed, M, r, method, noise))
    return jobs


def ordered_jobs(schedule):
    out, seen = [], set()
    for e in schedule['order']:
        c = json.loads((ROOT / e['config']).read_text())
        for seed in e['seeds']:
            for bi in e.get('blocks', range(len(c['blocks']))):
                for j in block_jobs(c['blocks'][bi], seed):
                    if (c['name'], j) not in seen:
                        seen.add((c['name'], j))
                        out.append((e['config'], c['name'], j))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('schedule')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--max-minutes', type=float, default=None)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    schedule = json.loads(Path(a.schedule).read_text())
    jobs = ordered_jobs(schedule)
    import torch
    torch.set_num_threads(a.threads)
    from replaysel.io import load_done, append_row, run_key
    from replaysel.cl import run_cl, run_joint
    from run_grid import build_cfg
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    claims = ROOT / os.environ.get('REPLAYSEL_RESULTS', 'results') / '.claims'
    claims.mkdir(parents=True, exist_ok=True)

    def done_set(name):
        return load_done(sorted((ROOT / os.environ.get('REPLAYSEL_RESULTS', 'results') / name).glob('runs*.csv')))[1]

    if a.list:
        for cfgp, name, j in jobs:
            print(name, j, 'DONE' if run_key(*j) in done_set(name) else '')
        return
    cfg_cache, t_start, n_run = {}, time.time(), 0
    print(f'worker {a.worker}: {len(jobs)} jobs in schedule | device={device}', flush=True)
    for cfgp, name, j in jobs:
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print('time budget reached', flush=True)
            break
        if run_key(*j) in done_set(name):
            continue
        claim = claims / f'{name}__{"_".join(map(str, j))}.claim'
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        if run_key(*j) in done_set(name):
            claim.unlink(missing_ok=True)
            continue
        c = json.loads((ROOT / cfgp).read_text())
        key = json.dumps({k: c[k] for k in ('dataset', 'data_source', 'n_per_class', 'model')}, sort_keys=True)
        if key not in cfg_cache:
            cfg_cache.clear()
            cfg_cache[key] = build_cfg(c, device)
        cfg = dict(cfg_cache[key])
        for k, v in c['hparams'].items():  # per-experiment hyper-parameters on top of the shared data
            cfg[k] = tuple(v) if k in ('CUTS', 'MIX') else v
        cfg['ADAPTIVE_ANCHORS'] = [(x[0], tuple(x[1])) for x in c['hparams'].get('ADAPTIVE_ANCHORS', [])]
        cfg['TAG'] = c.get('setting_tag', name)
        seed, M, rule, method, noise = j
        t0 = time.time()
        if rule == 'joint':
            row = run_joint(cfg, seed, c['hparams'].get('JOINT_EPOCHS', c['hparams']['EPOCHS']))
        else:
            row = run_cl(cfg, seed, M, rule, method=method, noise=noise, diag=c.get('diag', True))
        out_dir = ROOT / os.environ.get('REPLAYSEL_RESULTS', 'results') / name
        out_dir.mkdir(parents=True, exist_ok=True)
        append_row(out_dir / f'runs_w{a.worker}.csv', row)
        claim.unlink(missing_ok=True)
        n_run += 1
        print(f'[w{a.worker} #{n_run}] {name:28s} seed={seed} M={M:<5} {rule:<20} {method:<5} noise={noise:.1f} '
              f'acc={row["acc"]:5.2f} F={row.get("forgetting", float("nan")):5.2f} ({time.time() - t0:.0f}s, '
              f'elapsed {(time.time() - t_start) / 60:.1f} min)', flush=True)
    print(f'worker {a.worker} finished ({n_run} runs)', flush=True)


if __name__ == '__main__':
    main()
