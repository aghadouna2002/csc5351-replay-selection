# Data

| Dataset | Used in | Source (image folders) | Size used |
|---|---|---|---|
| CIFAR-10 [Krizhevsky 2009] | exp01 (pilot) | JPEG copy, `train/<class>/*.jpg` ([YoongiKim/CIFAR-10-images](https://github.com/YoongiKim/CIFAR-10-images)) | 1,000 train images per class (fixed subsample, seed 0), full 10,000-image test set |
| CIFAR-100 [Krizhevsky 2009] | exp02–exp05, exp07 | PNG source for CPU and reproduction, `train/<class>/*.png` ([cyizhuo/CIFAR-100-dataset](https://github.com/cyizhuo/CIFAR-100-dataset)) | exp02–exp05: 200 train images per class (fixed subsample, seed 0); exp07: all 500 per class; full 10,000-image test set |

The archived GPU setup tried the official CIFAR-100 source first and used the PNG copy as a fallback. Its logs do not identify the source that succeeded. Both use the full training set. File order can change the training sequence. See the [reproduction guide](../documentation/REPRODUCIBILITY.md#limitations).

Rebuild the local image cache from the repository root.

```bash
bash src/scripts/get_data.sh            # clones CIFAR-100 into data/raw/ and writes data/processed/cifar100.npz
WITH_CIFAR10=1 bash src/scripts/get_data.sh   # also clones the CIFAR-10 JPEG copy for the pilot notebook
```

`data/processed/cifar100.npz` holds `x_train (50000,32,32,3) uint8`, `y_train`, `x_test (10000,32,32,3)`, `y_test` and the
100 class names in alphabetical order (the official fine-label order). Its per-channel training means
(0.5071, 0.4865, 0.4409) match the official CIFAR-100 statistics, a basic check on the download. Channel means alone cannot verify pixel identity.

**Preprocessing** (in `src/replaysel/data.py`): fixed per-class training subsample (same for every seed and rule; exp07 uses all images), scaling to
[0, 1], per-channel normalisation with the official means/standard deviations, and on-the-fly random crop (4-pixel zero
padding) plus horizontal flip during training and uncertainty scoring. Class-to-task assignment is a seed-dependent random
permutation of the classes (`class_order` in `src/replaysel/cl.py`). Label noise (exp05) is injected by `noisy_labels`
(symmetric, within each task's classes).
