"""Pack a CIFAR copy laid out as <root>/{train,test}/<class>/*.{png,jpg} into one uint8 .npz file.

Usage:  python src/scripts/prepare_cifar_folder.py <root> data/processed/cifar100.npz
Class indices follow the sorted folder names (identical to the official alphabetical fine-label order).
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image


def pack(root, out):
    root = Path(root)
    classes = sorted(p.name for p in (root / 'train').iterdir() if p.is_dir())
    arrays = {}
    for split in ('train', 'test'):
        xs, ys = [], []
        for ci, c in enumerate(classes):
            files = sorted(f for f in (root / split / c).iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg'))
            for f in files:
                with Image.open(f) as im:
                    xs.append(np.asarray(im.convert('RGB').resize((32, 32))))
                ys.append(ci)
        arrays[f'x_{split}'] = np.stack(xs).astype(np.uint8)   # N, 32, 32, 3
        arrays[f'y_{split}'] = np.asarray(ys, dtype=np.int16)
        print(split, arrays[f'x_{split}'].shape, 'classes:', len(classes))
    np.savez_compressed(out, classes=np.array(classes), **arrays)


if __name__ == '__main__':
    pack(sys.argv[1], sys.argv[2])
