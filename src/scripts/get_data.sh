#!/usr/bin/env bash
# Download the image-folder copies of CIFAR used in this project and pack them into data/processed/*.npz.
#   CIFAR-10  (pilot, exp01): JPEG copy laid out as train/<class>/*.jpg  -> github.com/YoongiKim/CIFAR-10-images
#   CIFAR-100 (exp02-exp05):  PNG copy laid out as  train/<class>/*.png  -> github.com/cyizhuo/CIFAR-100-dataset
# Both are re-distributions of Krizhevsky (2009); the official tarballs (cs.toronto.edu) work as well via
# data_source="torchvision" in the configs.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data/raw data/processed
[ -d data/raw/cifar-100-dataset ] || git clone --depth 1 https://github.com/cyizhuo/CIFAR-100-dataset data/raw/cifar-100-dataset
python src/scripts/prepare_cifar_folder.py data/raw/cifar-100-dataset data/processed/cifar100.npz
if [ "${WITH_CIFAR10:-0}" = "1" ]; then
  [ -d data/raw/CIFAR-10-images ] || git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images data/raw/CIFAR-10-images
fi
python - << 'PY'
import numpy as np
d = np.load('data/processed/cifar100.npz')
m = d['x_train'].reshape(-1, 3).mean(0) / 255
print('cifar100.npz', d['x_train'].shape, d['x_test'].shape, 'channel means', m.round(4), '(official: 0.5071 0.4865 0.4409)')
PY
