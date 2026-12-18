"""Buffer-selection rules. Every rule receives the candidates of ONE class (all its training images for a new
class, or its current buffer slots for an old class whose quota shrinks) and returns q positions.

cand: dict with numpy arrays 'idx', 'score' (augmentation entropy), 'rm_u' (vote uncertainty), 'stratum'
(0..3), 'speed' (learning speed) and, for feature rules, 'feat' (penultimate features of the current model)."""
import warnings
import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from .uncertainty import STRATA

warnings.filterwarnings('ignore', category=ConvergenceWarning)


def _l2n(F_):
    return F_ / (np.linalg.norm(F_, axis=1, keepdims=True) + 1e-12)


def kmeans_pick(feat, k, seed=0):
    """K-means (k clusters) on L2-normalised features; keep the image nearest each centroid (no duplicates)."""
    n = len(feat)
    if k >= n:
        return np.arange(n)
    Fn = _l2n(feat)
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Fn)
    d = ((km.cluster_centers_[:, None, :] - Fn[None]) ** 2).sum(-1)  # (k, n)
    chosen, used = [], np.zeros(n, bool)
    for c in np.argsort(d.min(1)):
        cand = np.where(~used)[0]
        j = cand[np.argmin(d[c, cand])]
        used[j] = True
        chosen.append(j)
    return np.array(chosen)


def kcenter_pick(feat, k, rng):
    """Greedy k-center (Sener & Savarese) on L2-normalised features, random first centre."""
    n = len(feat)
    if k >= n:
        return np.arange(n)
    Fn = _l2n(feat)
    first = rng.integers(n)
    chosen = [first]
    mind = ((Fn - Fn[first]) ** 2).sum(1)
    for _ in range(k - 1):
        mind[chosen] = -np.inf  # exclude selected indices even for identical embeddings
        j = int(np.argmax(mind))
        chosen.append(j)
        mind = np.minimum(mind, ((Fn - Fn[j]) ** 2).sum(1))
    return np.array(chosen)


def teal_pick(feat, k, seed=0, knn=20):
    """TEAL-style typicality (our re-implementation): cluster into k groups, keep the most typical image
    (highest inverse mean distance to its kNN within the class) of each cluster."""
    n = len(feat)
    if k >= n:
        return np.arange(n)
    Fn = _l2n(feat)
    d = np.sqrt(np.maximum(((Fn[:, None] - Fn[None]) ** 2).sum(-1), 0))
    kk = max(1, min(knn, n - 1))
    typ = 1.0 / (np.sort(d, 1)[:, 1:kk + 1].mean(1) + 1e-12)
    lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(Fn)
    chosen = []
    for c in range(k):
        m = np.where(lab == c)[0]
        if len(m):
            chosen.append(m[np.argmax(typ[m])])
    chosen = np.array(chosen, int)
    if len(chosen) < k:  # empty clusters: fill with the most typical leftovers
        rest = np.setdiff1d(np.arange(n), chosen)
        chosen = np.concatenate([chosen, rest[np.argsort(-typ[rest])[:k - len(chosen)]]])
    return chosen


def stratum_only(cand, s, q, rng):
    """q images from stratum s; if it holds fewer, top up with the images closest in uncertainty rank."""
    n = len(cand['score'])
    tie = rng.random(n)
    order = np.lexsort((tie, cand['stratum'], cand['score']))
    pos_in = np.where(cand['stratum'][order] == s)[0]
    if len(pos_in) >= q:
        return rng.choice(order[pos_in], q, replace=False)
    if len(pos_in) == 0:
        a = b = int(np.searchsorted(cand['stratum'][order], s))
    else:
        a, b = pos_in.min(), pos_in.max() + 1
    p = np.arange(n)
    dist = np.where(p < a, a - p, np.where(p >= b, p - b + 1, 0))
    return order[np.lexsort((tie, dist))[:q]]


def allocate(q, weights, avail):
    """Split q slots over strata in proportion to weights (largest remainder); spare slots pass to the other
    positive-weight strata; if those are exhausted, the rest is taken lowest uncertainty first."""
    w = np.asarray(weights, float)
    avail = np.asarray(avail, int)
    alloc = np.zeros(len(w), int)
    while alloc.sum() < q:
        remaining = q - alloc.sum()
        cap = avail - alloc
        act = (w > 0) & (cap > 0)
        if not act.any():
            for s in range(len(w)):
                t = min(cap[s], q - alloc.sum())
                alloc[s] += t
            break
        share = remaining * (w * act) / (w * act).sum()
        base = np.floor(share).astype(int)
        frac = share - base
        for s in np.argsort(-frac)[:remaining - base.sum()]:
            base[s] += 1
        alloc += np.minimum(base, cap)
    return alloc


def mix_select(cand, q, weights, within, rng, seed):
    alloc = allocate(q, weights, [np.sum(cand['stratum'] == s) for s in range(4)])
    out = []
    for s in range(4):
        if alloc[s] == 0:
            continue
        pos = np.where(cand['stratum'] == s)[0]
        if within == 'kmeans':
            out.append(pos[kmeans_pick(cand['feat'][pos], alloc[s], seed)])
        elif within == 'kcenter':
            out.append(pos[kcenter_pick(cand['feat'][pos], alloc[s], rng)])
        else:
            out.append(rng.choice(pos, alloc[s], replace=False))
    return np.concatenate(out)


def keep_then_random(keep, q, fill_order, rng):
    pos = np.where(keep)[0]
    if len(pos) >= q:
        return rng.choice(pos, q, replace=False)
    extra = [p for p in fill_order if not keep[p]][:q - len(pos)]
    return np.concatenate([pos, np.array(extra, int)])


def adaptive_weights(q, anchors):
    """Budget-adaptive low/mid/high/extreme mix, linearly interpolated in log(per-class quota) between anchors
    [(quota, (w_low, w_mid, w_high, w_extreme)), ...]; clipped outside the anchor range."""
    qs = np.log([a[0] for a in anchors])
    W = np.array([a[1] for a in anchors], float)
    lq = np.clip(np.log(max(q, 1)), qs[0], qs[-1])
    w = np.array([np.interp(lq, qs, W[:, s]) for s in range(4)])
    return w / w.sum()


NEEDS = {  # which candidate information each rule needs
    'random': set(), 'low_only': {'unc'}, 'mid_only': {'unc'}, 'high_only': {'unc'}, 'extreme_only': {'unc'},
    'interval': {'unc'}, 'rainbow': {'unc'}, 'drop5_random': {'unc'}, 'filter20_random': {'unc'},
    'kmeans': {'feat'}, 'kcenter': {'feat'}, 'teal': {'feat'},
    'mix_random': {'unc'}, 'mix_kmeans': {'unc', 'feat'}, 'mix_kcenter': {'unc', 'feat'},
    'adaptive_mix': {'unc'}, 'adaptive_mix_kmeans': {'unc', 'feat'}, 'adaptive_mix_kcenter': {'unc', 'feat'},
    'speed': {'speed'},
}
FEATURE_RULES = {r for r, s in NEEDS.items() if 'feat' in s}


def select(rule, cand, q, rng, seed, cfg):
    n = len(cand['idx'])
    if q >= n:
        return np.arange(n)
    if rule == 'random':
        return rng.choice(n, q, replace=False)
    if rule.endswith('_only'):
        return stratum_only(cand, STRATA.index(rule[:-5]), q, rng)
    if rule == 'interval':  # RM-style: regular steps along the entropy ranking
        order = np.lexsort((rng.random(n), cand['score']))
        return order[np.round(np.linspace(0, n - 1, q)).astype(int)]
    if rule == 'rainbow':  # Rainbow Memory: regular steps along the augmentation-vote uncertainty
        order = np.lexsort((cand['score'], cand['rm_u']))
        return order[np.round(np.linspace(0, n - 1, q)).astype(int)]
    if rule == 'drop5_random':
        return keep_then_random(cand['stratum'] < 3, q, np.argsort(cand['score']), rng)
    if rule == 'filter20_random':  # Pereira et al.: drop the 20% most uncertain, then random
        order = np.argsort(cand['score'])
        keep = np.zeros(n, bool)
        keep[order[:int(np.ceil(0.8 * n))]] = True
        return keep_then_random(keep, q, order, rng)
    if rule == 'kmeans':
        return kmeans_pick(cand['feat'], q, seed)
    if rule == 'kcenter':
        return kcenter_pick(cand['feat'], q, rng)
    if rule == 'teal':
        return teal_pick(cand['feat'], q, seed)
    if rule in ('mix_random', 'mix_kmeans', 'mix_kcenter'):
        return mix_select(cand, q, cfg['MIX'], rule.split('_')[1], rng, seed)
    if rule.startswith('adaptive_mix'):
        w = adaptive_weights(q, cfg['ADAPTIVE_ANCHORS'])
        within = rule.split('_')[-1] if rule != 'adaptive_mix' else 'random'
        return mix_select(cand, q, w, within, rng, seed)
    if rule == 'speed':  # Hacohen & Tuytelaars-style: drop fastest- and slowest-learned, then random
        sp = cand['speed'] + 1e-6 * rng.random(n)
        lo, hi = np.quantile(sp, [cfg['SPEED_DROP_SLOW'], 1 - cfg['SPEED_DROP_FAST']])
        keep = (sp >= lo) & (sp <= hi)
        return keep_then_random(keep, q, np.argsort(np.abs(sp - np.median(sp))), rng)
    raise ValueError(rule)
