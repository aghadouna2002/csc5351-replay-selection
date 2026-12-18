"""Data loading, augmentation and normalisation (images are kept in memory as uint8 tensors)."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

STATS = {'cifar10': ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
         'cifar100': ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))}


def _to_tensor_pair(x_np_nhwc, y):
    x = torch.from_numpy(np.ascontiguousarray(x_np_nhwc)).permute(0, 3, 1, 2).contiguous()
    return x, torch.as_tensor(np.asarray(y), dtype=torch.long)


def _load_npz(path):
    d = np.load(path)
    return (_to_tensor_pair(d['x_train'], d['y_train']), _to_tensor_pair(d['x_test'], d['y_test']),
            [str(c) for c in d['classes']])


def _load_folder(root):
    from PIL import Image
    root = Path(root)
    classes = sorted(p.name for p in (root / 'train').iterdir() if p.is_dir())
    out = []
    for split in ('train', 'test'):
        xs, ys = [], []
        for ci, c in enumerate(classes):
            for f in sorted((root / split / c).iterdir()):
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    xs.append(np.asarray(Image.open(f).convert('RGB').resize((32, 32))))
                    ys.append(ci)
        out.append(_to_tensor_pair(np.stack(xs), ys))
    return out[0], out[1], classes


def _load_torchvision(name, root):
    import torchvision
    cls = torchvision.datasets.CIFAR10 if name == 'cifar10' else torchvision.datasets.CIFAR100
    tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
    return _to_tensor_pair(tr.data, tr.targets), _to_tensor_pair(te.data, te.targets), list(tr.classes)


def make_synthetic(n_classes, n_train, n_test, seed=0):
    """Tiny fake dataset (class templates + blending + noise) for smoke tests only."""
    g = np.random.default_rng(seed)
    templates = g.uniform(0, 1, (n_classes, 3, 4, 4))

    def gen(n):
        y = np.repeat(np.arange(n_classes), n)
        other = (y + g.integers(1, n_classes, len(y))) % n_classes
        lam = (g.beta(0.6, 2.0, len(y)) * 0.9)[:, None, None, None]
        t = (1 - lam) * templates[y] + lam * templates[other]
        img = np.kron(t, np.ones((1, 1, 8, 8))) + g.normal(0, 0.25, (len(y), 3, 32, 32))
        return torch.from_numpy((np.clip(img, 0, 1) * 255).astype(np.uint8)), torch.from_numpy(y).long()

    return gen(n_train), gen(n_test), [f'class{i}' for i in range(n_classes)]


def load_data(name, source='npz', root='data/processed', n_per_class=None, subsample_seed=0,
              synthetic_sizes=(60, 20)):
    """Returns xtr, ytr, xte, yte (uint8 NCHW / int64 tensors) and the class names.

    source: 'npz' (data/processed/<name>.npz, built by src/scripts/prepare_cifar_folder.py), 'folder'
    (<root>/{train,test}/<class>/*.png|jpg), 'torchvision', or 'synthetic'.
    n_per_class: fixed training subsample, identical for every seed and rule (subsample_seed)."""
    n_classes = 10 if name == 'cifar10' else 100
    if source == 'synthetic':
        (xtr, ytr), (xte, yte), classes = make_synthetic(n_classes, *synthetic_sizes)
    elif source == 'npz':
        p = Path(root)
        (xtr, ytr), (xte, yte), classes = _load_npz(p if p.suffix == '.npz' else p / f'{name}.npz')
    elif source == 'folder':
        (xtr, ytr), (xte, yte), classes = _load_folder(root)
    elif source == 'torchvision':
        (xtr, ytr), (xte, yte), classes = _load_torchvision(name, root)
    else:
        raise ValueError(source)
    if n_per_class is not None:
        rng = np.random.default_rng(subsample_seed)
        keep = np.concatenate([rng.choice(np.where(ytr.numpy() == c)[0], n_per_class, replace=False)
                               for c in range(n_classes)])
        keep.sort()
        xtr, ytr = xtr[keep], ytr[keep]
    return xtr, ytr, xte, yte, classes


def augment(x, g, pad=4):
    """Random crop (zero padding `pad`) and horizontal flip, batched; random draws come from CPU generator g."""
    B, C, H, W = x.shape
    dev = x.device
    i = torch.randint(0, 2 * pad + 1, (B,), generator=g).to(dev)
    j = torch.randint(0, 2 * pad + 1, (B,), generator=g).to(dev)
    flip = (torch.rand(B, generator=g) < 0.5).to(dev)
    xp = F.pad(x, (pad, pad, pad, pad))
    ar = torch.arange(H, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None].expand(B, C, H, W + 2 * pad)
    xp = xp.gather(2, rows)
    cols = torch.where(flip[:, None], j[:, None] + ar.flip(0), j[:, None] + ar)
    cols = cols[:, None, None, :].expand(B, C, H, W)
    return xp.gather(3, cols)


class Prep:
    """uint8 -> float, optional augmentation, per-channel normalisation."""

    def __init__(self, mean, std, device, channels_last=False):
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.channels_last = channels_last

    def __call__(self, x_u8, g=None):
        x = x_u8.float().div_(255)
        if g is not None:
            x = augment(x, g)
        x = (x - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x
