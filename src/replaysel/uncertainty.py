"""Uncertainty scores, penultimate features and rank-based strata (as in the pilot notebook)."""
import numpy as np
import torch
import torch.nn.functional as F
from .common import amp_ctx

STRATA = ['low', 'mid', 'high', 'extreme']


@torch.no_grad()
def clean_pass(model, x_u8, prep, seen, bs=512, amp=False):
    """Logits restricted to the seen classes and penultimate features of an un-augmented pass."""
    was_training = model.training
    model.eval()
    logits, feats = [], []
    for s in range(0, len(x_u8), bs):
        with amp_ctx(x_u8.device, amp):
            lo, fe = model(prep(x_u8[s:s + bs]), return_feat=True)
        logits.append(lo[:, seen].float())
        feats.append(fe.float())
    model.train(was_training)
    return torch.cat(logits), torch.cat(feats)


@torch.no_grad()
def aug_uncertainty(model, x_u8, prep, seen, n_aug, g, bs=512, amp=False):
    """Entropy of the softmax averaged over n_aug random augmentations (seen classes only), and the Rainbow
    Memory vote uncertainty 1 - (votes for the most-voted class) / n_aug."""
    was_training = model.training
    model.eval()
    n, k = len(x_u8), len(seen)
    psum = torch.zeros(n, k, device=x_u8.device)
    votes = torch.zeros(n, k, device=x_u8.device)
    for _ in range(n_aug):
        for s in range(0, n, bs):
            with amp_ctx(x_u8.device, amp):
                lo = model(prep(x_u8[s:s + bs], g))
            p = lo[:, seen].float().softmax(1)
            psum[s:s + bs] += p
            votes[s:s + bs] += F.one_hot(p.argmax(1), k).float()
    model.train(was_training)
    pm = psum / n_aug
    ent = -(pm * pm.clamp_min(1e-12).log()).sum(1)
    rm_u = 1 - votes.max(1).values / n_aug
    return ent.cpu().numpy(), rm_u.cpu().numpy()


def rank_strata(scores, cuts=(0.33, 0.67, 0.95), rng=None):
    """Within-class rank strata: low <= 33rd pct < mid <= 67th < high <= 95th < extreme (random tie-breaks)."""
    n = len(scores)
    tie = rng.random(n) if rng is not None else np.zeros(n)
    order = np.lexsort((tie, scores))
    r = np.empty(n)
    r[order] = (np.arange(n) + 1) / n
    return (r > cuts[0]).astype(int) + (r > cuts[1]) + (r > cuts[2])
