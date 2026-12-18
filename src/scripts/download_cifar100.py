"""Write data/processed/cifar100.npz. Tries the official source (torchvision); if that fails, downloads the PNG copy of
CIFAR-100 from GitHub (cyizhuo/CIFAR-100-dataset) and packs it."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / 'data' / 'raw', ROOT / 'data' / 'processed' / 'cifar100.npz'


def via_torchvision():
    import torchvision
    tr = torchvision.datasets.CIFAR100(str(RAW), train=True, download=True)
    te = torchvision.datasets.CIFAR100(str(RAW), train=False, download=True)
    np.savez_compressed(OUT, x_train=tr.data.astype(np.uint8), y_train=np.array(tr.targets, np.int16),
                        x_test=te.data.astype(np.uint8), y_test=np.array(te.targets, np.int16), classes=np.array(tr.classes))


def via_github():
    import urllib.request
    import zipfile
    zpath = RAW / 'cifar100_png.zip'
    print('downloading the PNG copy from GitHub (~140 MB)...', flush=True)
    urllib.request.urlretrieve('https://github.com/cyizhuo/CIFAR-100-dataset/archive/HEAD.zip', zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW)
    root = next(p for p in RAW.iterdir() if p.is_dir() and p.name.lower().startswith('cifar-100-dataset'))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_cifar_folder import pack
    pack(root, OUT)


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print('already there:', OUT)
        sys.exit(0)
    try:
        via_torchvision()
    except Exception as e:
        print('official download failed (' + type(e).__name__ + '); trying GitHub', flush=True)
        via_github()
    d = np.load(OUT)
    m = (d['x_train'].reshape(-1, 3).mean(0) / 255).round(4)
    print('wrote', OUT, d['x_train'].shape, d['x_test'].shape, 'channel means', m, '(official: 0.5071 0.4865 0.4409)')
