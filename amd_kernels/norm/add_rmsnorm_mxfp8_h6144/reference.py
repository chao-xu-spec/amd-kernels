# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The torch contract of ``add_rmsnorm_mxfp8``: the residual add of a decoder layer, its RMSNorm and the MXFP8
quantization of the normed row, 6144 columns.

    t = bf16(x + x2)                            with ``x2`` (two addends: the routed and the shared MoE outputs)
    s = t + residual                            fp32, one value per column
    residual_out = bf16(s)
    y = bf16(s * rsqrt(mean(s^2) + eps) * w)    fp32 math on ``s`` (not on its bf16 rounding), one rounding

``y`` is quantized from the bf16 value (never the fp32 one) as the served Triton quantizer (``mxfp8_e4m3_quantize``):
per 32 columns the E8M0 byte ``clamp(ceil(log2(amax / 448)) + 127, 0, 254)`` and e4m3 codes of ``y * 2^(127 - byte)``,
round to nearest even; codes row-major ``[m, 6144]``, scales row-major ``[m, 192]`` (vLLM's ``QuantizedActivation``
data and scale). With ``write_y`` the bf16 ``y`` is an output too.

Tolerance: ``t`` and ``residual_out`` are exact. The kernel's square sum is its own fixed tree and its rsqrt the
hardware's, so a few 1e-5 of the bf16 values of ``y`` differ from torch's by an ulp, and a few codes with them; the
codes and scales are bit for bit the quantizer's on the kernel's own ``y``. The tests bound the rest and check the
dequantized rows' cosine >= 0.99999 and that two runs match bit for bit.
"""

import torch

H = 6144


def add_rmsnorm_reference(x, residual, weight, eps, x2=None):
    """(y bf16, residual_out bf16)."""
    t = x if x2 is None else (x.float() + x2.float()).bfloat16()
    s = t.float() + residual.float()
    y = (s * torch.rsqrt(s.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()
    return y, s.bfloat16()


def quantize_mxfp8_reference(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 ``[m, K]`` -> e4m3 codes ``[m, K]`` and E8M0 bytes ``[m, K / 32]``."""
    m, k = y.shape
    blocks = y.float().reshape(m, k // 32, 32)
    amax = blocks.abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny)
    sb = torch.clamp(torch.ceil(torch.log2(amax / 448.0)) + 127.0, 0.0, 254.0)
    codes = (blocks * torch.exp2(127.0 - sb).unsqueeze(-1)).reshape(m, k)
    return codes.to(torch.float8_e4m3fn), sb.to(torch.uint8)


def add_rmsnorm_mxfp8_reference(x, residual, weight, eps, x2=None):
    """(codes, scales, residual_out, y) of ``x`` [m, 6144]."""
    y, r = add_rmsnorm_reference(x, residual, weight, eps, x2)
    codes, scale = quantize_mxfp8_reference(y)
    return codes, scale, r, y


def dequantize_mxfp8(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, k = codes.shape
    v = codes.float().reshape(m, k // 32, 32)
    return (v * torch.exp2(scale.float() - 127.0).unsqueeze(-1)).reshape(m, k)
