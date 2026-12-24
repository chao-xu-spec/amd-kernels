# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache and entry of the residual add + RMSNorm + MXFP8 quant of a 6144-column row."""

import functools
import struct

import torch
from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import kernel as _kernel

H = _kernel.H


@functools.cache
def _kernel_exe(has_x2: bool, write_y: bool):
    return _kernel.compile_add_rmsnorm_mxfp8(has_x2, write_y)


def _row_major(t, name):
    assert t.dtype == torch.bfloat16 and t.ndim == 2 and t.shape[1] == H and t.stride(1) == 1, name


def _add_rmsnorm_mxfp8(x, residual, weight, eps, *, x2=None, residual_out=None, codes=None, scale=None,
                       write_y=False, y=None):
    m = x.shape[0]
    _row_major(x, "x")
    _row_major(residual, "residual")
    assert residual.shape[0] == m
    if x2 is not None:
        _row_major(x2, "x2")
        assert x2.shape[0] == m
    assert weight.dtype == torch.bfloat16 and weight.shape == (H,) and weight.is_contiguous()
    assert weight.device == x.device == residual.device
    dev = x.device
    write_y = write_y or y is not None
    residual_out = torch.empty((m, H), dtype=torch.bfloat16, device=dev) if residual_out is None else residual_out
    codes = torch.empty((m, H), dtype=torch.float8_e4m3fn, device=dev) if codes is None else codes
    scale = torch.empty((m, H // 32), dtype=torch.uint8, device=dev) if scale is None else scale
    if write_y and y is None:
        y = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
    assert residual_out.shape == (m, H) and residual_out.dtype == torch.bfloat16 and residual_out.is_contiguous()
    assert codes.shape == (m, H) and codes.dtype == torch.float8_e4m3fn and codes.is_contiguous()
    assert scale.shape == (m, H // 32) and scale.dtype == torch.uint8 and scale.is_contiguous()
    if y is not None:
        assert y.shape == (m, H) and y.dtype == torch.bfloat16 and y.is_contiguous()
    if residual_out.data_ptr() == residual.data_ptr():
        assert residual.is_contiguous(), "in place: residual must be contiguous"
    if m:
        _run_compiled(_kernel_exe(x2 is not None, write_y), x.data_ptr(), 0 if x2 is None else x2.data_ptr(),
                      residual.data_ptr(), residual_out.data_ptr(), weight.data_ptr(), codes.data_ptr(),
                      scale.data_ptr(), 0 if y is None else y.data_ptr(), m, x.stride(0),
                      0 if x2 is None else x2.stride(0), residual.stride(0),
                      struct.unpack("<i", struct.pack("<f", eps))[0], torch.cuda.current_stream())
    return codes, scale, residual_out, y


def _mode(x, residual, weight, eps, *, x2=None, write_y=False, y=None, **kw):
    return (x2 is not None, bool(write_y or y is not None))


def _sizes(mode):
    return (16,)


def _inputs(mode, n, x, residual, weight, eps, **kw):
    has_x2, write_y = mode
    z = lambda: torch.zeros(n, H, dtype=torch.bfloat16, device=x.device)  # noqa: E731
    return (z(), z(), weight, eps), {"x2": z() if has_x2 else None, "write_y": write_y}


add_rmsnorm_mxfp8 = entry("norm/add_rmsnorm_mxfp8_h6144", mode=_mode, sizes=_sizes, inputs=_inputs)(_add_rmsnorm_mxfp8)
add_rmsnorm_mxfp8.__doc__ = """Residual add + RMSNorm of ``x`` [m, 6144] to MXFP8 (``reference.py``): ``s = (x [+ x2]) +
residual``, ``residual_out = bf16(s)``, codes and scales of ``bf16(rmsnorm(s) * weight)``. ``x``, ``x2``, ``residual``
bf16 with unit column stride and any row stride; ``weight`` bf16 contiguous; fp32 ``eps``. ``x2``: a second addend,
rounded with ``x`` to bf16 first (the separate add's value). ``write_y`` (or a ``y`` buffer): also the bf16 normed row.
Returns (codes e4m3 [m, 6144], scales E8M0 u8 [m, 192], both row-major: a pre-quantized activation of the MXFP8 GEMMs,
residual_out bf16 [m, 6144], y or None); every output may be the caller's buffer, ``residual_out`` may be
``residual``. CUDA-graph safe."""


def warmup_add_rmsnorm_mxfp8(device: torch.device | None = None) -> None:
    """Compile the four variants (with or without ``x2`` and ``y``) before graph capture."""
    dev = device or "cuda"
    z = torch.zeros(16, H, dtype=torch.bfloat16, device=dev)
    w = torch.zeros(H, dtype=torch.bfloat16, device=dev)
    for x2 in (None, z):
        for write_y in (False, True):
            add_rmsnorm_mxfp8(z, z.clone(), w, 1e-6, x2=x2, write_y=write_y)
