import contextlib
import torch


def amp_ctx(device, enabled):
    """Mixed precision: float16 autocast on CUDA, bfloat16 autocast on CPU (uses AMX/AVX512-BF16 if present)."""
    if not enabled:
        return contextlib.nullcontext()
    if device.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.float16)
    return torch.autocast('cpu', dtype=torch.bfloat16)
