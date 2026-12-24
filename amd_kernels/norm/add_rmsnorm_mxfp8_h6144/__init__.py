# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Residual add + RMSNorm of a 6144-column row to MXFP8 codes and scales in one launch, FlyDSL (gfx950)."""


def available() -> bool:
    """gfx950 with FlyDSL importable."""
    import torch

    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    return True


from .host import add_rmsnorm_mxfp8, warmup_add_rmsnorm_mxfp8
from .reference import add_rmsnorm_mxfp8_reference, add_rmsnorm_reference, dequantize_mxfp8, quantize_mxfp8_reference

__all__ = ["add_rmsnorm_mxfp8", "add_rmsnorm_mxfp8_reference", "add_rmsnorm_reference", "available",
           "dequantize_mxfp8", "quantize_mxfp8_reference", "warmup_add_rmsnorm_mxfp8"]
