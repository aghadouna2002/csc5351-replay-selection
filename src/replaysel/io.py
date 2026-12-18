"""Resumable results files: each finished run is appended (atomically) to a CSV; re-running skips finished runs."""
import time
from pathlib import Path
import pandas as pd

KEY_COLS = ['seed', 'M', 'rule', 'method', 'noise']


def run_key(seed, M, rule, method, noise):
    return (int(seed), int(M), str(rule), str(method), round(float(noise), 4))


def load_done(paths):
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    frames = [pd.read_csv(p) for p in paths if p.exists() and p.stat().st_size > 0]
    if not frames:
        return pd.DataFrame(), set()
    df = pd.concat(frames, ignore_index=True)
    return df, {run_key(*r) for r in df[KEY_COLS].itertuples(index=False, name=None)}


def append_row(path, row):
    path = Path(path)
    df = pd.DataFrame([row])
    if path.exists() and path.stat().st_size > 0:
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    tmp = Path(str(path) + '.tmp')
    df.to_csv(tmp, index=False)
    for attempt in range(120):  # Windows refuses the replace while another worker is reading the file: retry
        try:
            tmp.replace(path)  # atomic: an interrupted run never leaves a half-written file
            return
        except PermissionError:
            time.sleep(0.5)
    tmp.replace(path)


def load_results(exp_dir):
    """All run rows of one experiment (results/<exp>/runs*.csv), duplicates removed."""
    files = sorted(Path(exp_dir).glob('runs*.csv'))
    df, _ = load_done(files)
    return df.drop_duplicates(KEY_COLS, keep='last').reset_index(drop=True) if len(df) else df
