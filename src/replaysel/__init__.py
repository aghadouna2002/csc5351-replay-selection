"""replaysel: uncertainty-stratified and diversity-based replay-buffer selection for class-incremental learning.

Refactored from notebooks/exp01_pilot_split_cifar10.ipynb (the progress-report pilot). The selection rules,
buffer logic, training loop and metrics are the same code; new here are the reduced ResNet-18, k-center inside
strata, bf16 autocast on CPU, task-1 caching of scores, and a sharded grid runner (src/run_grid.py).
"""
__version__ = '1.0.0'
