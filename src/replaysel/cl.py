"""Class-incremental learning with a class-balanced replay buffer (ER or DER++), evaluation and metrics.

Pairing: task 1 is identical for every rule and budget (empty buffer), so its model is trained once per seed and
cached; all rules start task 2 from the same weights and draw from the same random streams (seeded per seed and
task), so differences between rules are paired by seed."""
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .common import amp_ctx
from .uncertainty import STRATA, clean_pass, aug_uncertainty, rank_strata
from .selection import NEEDS, FEATURE_RULES, select
from .models import inference_copy


class Buffer:
    def __init__(self):
        self.by_class = {}  # class -> dict(idx, score, rm_u, stratum, speed) as numpy arrays

    def flat(self, device):
        if not self.by_class:
            return None
        idx = np.concatenate([v['idx'] for v in self.by_class.values()])
        return torch.as_tensor(idx, device=device)

    def size(self):
        return sum(len(v['idx']) for v in self.by_class.values())


def quotas(M, classes):
    """Class-balanced quota M // seen classes; the remainder goes to the earliest classes."""
    base, rem = divmod(M, len(classes))
    return {c: base + (i < rem) for i, c in enumerate(classes)}


def train_task(model, X, Y, task_idx, buf_idx, buf_logits, cfg, g, method, epochs, track_speed=False):
    """One task of SGD. ER: each step uses BATCH new + MINIBATCH replayed images in one forward pass.
    DER++: CE on new images + ALPHA * MSE(logits, stored logits) + BETA * CE on two independent buffer draws, all in
    one forward pass (joint batch-norm statistics, as in ER).
    Returns the learning speed of each task image: its true-class probability during training, averaged over
    epochs (a continuous version of the epoch-accuracy speed of Hacohen & Tuytelaars, needed with few epochs)."""
    dev = X.device
    opt = torch.optim.SGD(model.parameters(), lr=cfg['LR'], momentum=cfg['MOMENTUM'],
                          weight_decay=cfg.get('WEIGHT_DECAY', 0.0))
    sched = None
    if cfg.get('MILESTONES'):
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(m * epochs) for m in cfg['MILESTONES']], gamma=0.1)
    amp = cfg.get('AMP', False)
    scaler = torch.amp.GradScaler('cuda', enabled=amp and dev.type == 'cuda')
    prep = cfg['prep']
    t_idx = torch.as_tensor(task_idx, device=dev)
    n, bs, mb = len(t_idx), cfg['BATCH'], cfg['MINIBATCH']
    correct = torch.zeros(n, device=dev) if track_speed else None
    replay = buf_idx is not None and len(buf_idx) > 0 and method != 'finetune'
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        for s in range(0, n, bs):
            p = perm[s:s + bs]
            bi = t_idx[p]
            xb, yb = prep(X[bi], g), Y[bi]
            k = len(bi)
            if replay:
                r1 = buf_idx[torch.randint(0, len(buf_idx), (mb,), generator=g).to(dev)]
                if method == 'derpp':
                    r2 = buf_idx[torch.randint(0, len(buf_idx), (mb,), generator=g).to(dev)]
            with amp_ctx(dev, amp):
                if replay and method == 'er':
                    out = model(torch.cat([xb, prep(X[r1], g)]))
                    loss = F.cross_entropy(out.float(), torch.cat([yb, Y[r1]]))
                elif replay and method == 'derpp':
                    # one forward pass over new + both buffer draws (as in our ER): with a buffer that holds only old
                    # classes, separate passes give batch-norm statistics of old or new classes alone, which collapsed
                    # old-task accuracy in our tests
                    out_all = model(torch.cat([xb, prep(X[r1], g), prep(X[r2], g)]))
                    out, o1, o2 = out_all[:k], out_all[k:k + mb], out_all[k + mb:]
                    loss = (F.cross_entropy(out.float(), yb) + cfg['ALPHA'] * F.mse_loss(o1.float(), buf_logits(r1))
                            + cfg['BETA'] * F.cross_entropy(o2.float(), Y[r2]))
                else:
                    out = model(xb)
                    loss = F.cross_entropy(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if track_speed:  # continuous learning speed: true-class probability, averaged over epochs
                correct[p] += out[:k].detach().float().softmax(1).gather(1, yb[:, None]).squeeze(1)
        if sched:
            sched.step()
    return (correct / epochs).cpu().numpy() if track_speed else None


@torch.no_grad()
def evaluate(model, Xte, Yte, task_classes, seen, prep, bs=1000, amp=False):
    """Class-incremental accuracy (%) on each task's test images: argmax over all classes seen so far."""
    model.eval()
    seen_t = torch.as_tensor(seen, device=Xte.device)
    accs = []
    for cls in task_classes:
        m = torch.isin(Yte, torch.as_tensor(cls, device=Xte.device))
        x, y = Xte[m], Yte[m]
        corr = 0
        for s in range(0, len(x), bs):
            with amp_ctx(Xte.device, amp):
                lo = model(prep(x[s:s + bs]))
            pred = seen_t[lo[:, seen_t].float().argmax(1)]
            corr += (pred == y[s:s + bs]).sum().item()
        accs.append(100.0 * corr / len(x))
    model.train()
    return accs


def cl_metrics(R):
    """R[t][j]: accuracy on task j after training task t (j <= t).
    Returns final average accuracy, average forgetting F (Chaudhry et al.), BWT (Lopez-Paz & Ranzato) and
    average incremental accuracy (mean over t of the average accuracy after task t)."""
    T = len(R)
    final = float(np.mean(R[-1]))
    aia = float(np.mean([np.mean(r) for r in R]))
    if T == 1:
        return final, 0.0, 0.0, aia
    forg = float(np.mean([max(R[l][j] for l in range(j, T - 1)) - R[-1][j] for j in range(T - 1)]))
    bwt = float(np.mean([R[-1][j] - R[j][j] for j in range(T - 1)]))
    return final, forg, bwt, aia


def class_order(seed, n_classes, n_tasks):
    order = np.random.default_rng(seed).permutation(n_classes)
    k = n_classes // n_tasks
    return [sorted(order[t * k:(t + 1) * k].tolist()) for t in range(n_tasks)]


def task_gen(seed, t):
    return torch.Generator().manual_seed(1_000_003 * seed + 7919 * t + 17)


def noisy_labels(Y, tasks, rate, seed):
    """Symmetric label noise inside each task's classes (the noisy label is another class of the same task)."""
    if rate <= 0:
        return Y.clone()
    rng = np.random.default_rng(10_000 + seed)
    y = Y.cpu().numpy().copy()
    for cls in tasks:
        idx = np.where(np.isin(y, cls))[0]
        flip = idx[rng.random(len(idx)) < rate]
        for i in flip:
            y[i] = rng.choice([c for c in cls if c != y[i]])
    return torch.as_tensor(y, device=Y.device)


_TASK1_CACHE = {}   # (seed, noise, tag) -> (state_dict, learning speed)
_SCORE_CACHE = {}   # (seed, noise, tag, class, kind) -> arrays computed on the shared task-1 model


def _new_model(cfg, seed):
    torch.manual_seed(seed)
    m = cfg['model_fn']().to(cfg['X'].device)
    if cfg.get('CHANNELS_LAST'):
        m = m.to(memory_format=torch.channels_last)
    return m


def get_task1_model(cfg, seed, noise=0.0):
    """Model after task 1 (shared by every rule, budget and replay method for this seed and noise level)."""
    key = (seed, noise, cfg['TAG'])
    if key not in _TASK1_CACHE:
        tasks = class_order(seed, cfg['N_CLASSES'], cfg['N_TASKS'])
        Y = noisy_labels(cfg['Y'], tasks, noise, seed)
        task_idx = np.where(np.isin(Y.cpu().numpy(), tasks[0]))[0]
        m0 = _new_model(cfg, seed)
        sp = train_task(m0, cfg['X'], Y, task_idx, None, None, cfg, task_gen(seed, 0), 'er', cfg['EPOCHS'],
                        track_speed=True)
        _TASK1_CACHE[key] = ({k: v.detach().clone() for k, v in m0.state_dict().items()}, sp)
    model = _new_model(cfg, seed)
    model.load_state_dict(_TASK1_CACHE[key][0])
    return model, _TASK1_CACHE[key][1]


def run_cl(cfg, seed, M, rule, method='er', noise=0.0, diag=True):
    """One class-incremental run. Returns a flat dict (one CSV row)."""
    t_run = time.time()
    X, Yclean, Xte, Yte, prep = cfg['X'], cfg['Y'], cfg['Xte'], cfg['Yte'], cfg['prep']
    dev, amp = X.device, cfg.get('AMP', False)
    tasks = class_order(seed, cfg['N_CLASSES'], cfg['N_TASKS'])
    Y = noisy_labels(Yclean, tasks, noise, seed)
    Ynp = Y.cpu().numpy()
    is_noisy = (Y != Yclean).cpu().numpy()
    need = set(NEEDS.get(rule, set()))
    if diag and M > 0:
        need |= {'unc'}
    track_speed = 'speed' in need
    buf = Buffer()
    stored_logits = {}
    buf_logits_fn = lambda r: torch.stack([stored_logits[int(i)] for i in r.tolist()])
    R, seen = [], []
    timing = {'unc': 0.0, 'feat_select': 0.0, 'train': 0.0}
    buf_stats = []

    for t, cls in enumerate(tasks):
        seen = seen + cls
        task_idx = np.where(np.isin(Ynp, cls))[0]
        g = task_gen(seed, t)
        t0 = time.time()
        if t == 0:
            model, speed = get_task1_model(cfg, seed, noise)
        else:
            speed = train_task(model, X, Y, task_idx, buf.flat(dev), buf_logits_fn, cfg, g, method,
                               cfg['EPOCHS'], track_speed=track_speed)
        timing['train'] += time.time() - t0
        inf = inference_copy(model)  # BN folded into convs; used for every inference until the next task
        R.append(evaluate(inf, Xte, Yte, tasks[:t + 1], seen, prep, amp=amp))
        if M <= 0 or (t == len(tasks) - 1 and not diag):
            continue

        # ---- buffer update after task t ----
        rng = np.random.default_rng(31 * seed + t)
        q = quotas(M, seen)
        seen_t = torch.as_tensor(seen, device=dev)
        new_info = {}
        for c in cls:
            ci = task_idx[Ynp[task_idx] == c]
            info = {'idx': ci}
            if 'unc' in need:
                t1 = time.time()
                ck = (seed, noise, cfg['TAG'], c, 'unc')
                if t == 0 and ck in _SCORE_CACHE:
                    ent, rmu = _SCORE_CACHE[ck]
                else:
                    ent, rmu = aug_uncertainty(inf, X[torch.as_tensor(ci, device=dev)], prep, seen_t,
                                               cfg['N_AUG'], torch.Generator().manual_seed(seed * 100 + t), amp=amp)
                    if t == 0:
                        _SCORE_CACHE[ck] = (ent, rmu)
                timing['unc'] += time.time() - t1
                info.update(score=ent, rm_u=rmu, stratum=rank_strata(ent, cfg['CUTS'], rng))
            else:
                info.update(score=np.zeros(len(ci)), rm_u=np.zeros(len(ci)), stratum=np.zeros(len(ci), int))
            if speed is not None:
                info['speed'] = speed[np.searchsorted(task_idx, ci)]
            else:
                info['speed'] = np.zeros(len(ci))
            new_info[c] = info
        for c in seen:
            cand = dict(new_info[c]) if c in new_info else dict(buf.by_class[c])
            if 'feat' in need:
                t1 = time.time()
                ck = (seed, noise, cfg['TAG'], c, 'feat')
                if t == 0 and ck in _SCORE_CACHE:
                    cand['feat'] = _SCORE_CACHE[ck]
                else:
                    cand['feat'] = clean_pass(inf, X[torch.as_tensor(cand['idx'], device=dev)], prep, seen_t,
                                              amp=amp)[1].cpu().numpy()
                    if t == 0:
                        _SCORE_CACHE[ck] = cand['feat']
                timing['feat_select'] += time.time() - t1
            t1 = time.time()
            sel = np.sort(select(rule, cand, q[c], rng, seed, cfg))
            if rule in FEATURE_RULES:
                timing['feat_select'] += time.time() - t1
            buf.by_class[c] = {k: v[sel] for k, v in cand.items() if k != 'feat'}
        bidx = buf.flat(dev)
        lo, _ = clean_pass(inf, X[bidx], prep, seen_t, amp=amp)
        pred = seen_t[lo.argmax(1)]
        new_mask = torch.as_tensor(np.isin(bidx.cpu().numpy(), task_idx), device=dev)
        strat = np.concatenate([v['stratum'] for v in buf.by_class.values()])
        buf_stats.append({'task': t,
                          'miscls_new': (pred != Y[bidx])[new_mask].float().mean().item(),
                          'miscls_all': (pred != Y[bidx]).float().mean().item(),
                          'noisy_frac': float(is_noisy[bidx.cpu().numpy()].mean()),
                          **{f'frac_{s}': float(np.mean(strat == i)) for i, s in enumerate(STRATA)}})
        if method == 'derpp':  # store logits of a clean pass when an image enters the buffer
            with torch.no_grad():
                chunks = []
                for s in range(0, len(bidx), 512):
                    with amp_ctx(dev, amp):
                        chunks.append(inf(prep(X[bidx[s:s + 512]])).float())
                L = torch.cat(chunks)
            for i, l in zip(bidx.tolist(), L):
                if i not in stored_logits:
                    stored_logits[i] = l
            keep = set(bidx.tolist())
            stored_logits = {i: l for i, l in stored_logits.items() if i in keep}

    acc, forg, bwt, aia = cl_metrics(R)
    bs_df = pd.DataFrame(buf_stats)
    return {'seed': seed, 'M': M, 'rule': rule, 'method': method, 'noise': noise,
            'acc': acc, 'forgetting': forg, 'bwt': bwt, 'aia': aia,
            'buf_miscls_new': float(bs_df['miscls_new'].mean()) if len(bs_df) else np.nan,
            'buf_noisy_frac': float(bs_df['noisy_frac'].iloc[-1]) if len(bs_df) else np.nan,
            **({f'buf_frac_{s}': float(bs_df[f'frac_{s}'].iloc[-1]) for s in STRATA} if len(bs_df) else {}),
            't_unc': timing['unc'], 't_feat_select': timing['feat_select'], 't_train': timing['train'],
            't_total': time.time() - t_run,
            'R': json.dumps([[round(a, 2) for a in r] for r in R])}


def run_joint(cfg, seed, epochs):
    """Upper bound: one model trained on all classes at once (no task sequence)."""
    t_run = time.time()
    X, Y, Xte, Yte, prep = cfg['X'], cfg['Y'], cfg['Xte'], cfg['Yte'], cfg['prep']
    model = _new_model(cfg, seed)
    train_task(model, X, Y, np.arange(len(Y)), None, None, cfg, task_gen(seed, 99), 'finetune', epochs)
    all_cls = list(range(cfg['N_CLASSES']))
    acc = evaluate(inference_copy(model), Xte, Yte, [all_cls], all_cls, prep, amp=cfg.get('AMP', False))[0]
    return {'seed': seed, 'M': 0, 'rule': 'joint', 'method': 'joint', 'noise': 0.0, 'acc': acc,
            'forgetting': np.nan, 'bwt': np.nan, 'aia': np.nan, 't_total': time.time() - t_run}
