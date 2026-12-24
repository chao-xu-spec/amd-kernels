# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``add_rmsnorm_mxfp8`` against ``reference.py`` at decode row counts (1-64, the CUDA graph buckets), odd and prefill
ones, in its four variants (one or two addends, with or without the bf16 row): ``residual_out`` bit for bit, the codes
and scales bit for bit the quantizer's on the kernel's own ``y``, ``y`` within an ulp of torch's on a few 1e-5 of the
values, dequantized rows' cosine >= 0.99999; extreme rows, in-place residual, row strides, caller buffers, graph
replay with poisoned outputs, two runs bit for bit, and the first call's warm-up compiles each variant."""

import json
import os
import subprocess
import sys

import pytest
import torch
from amd_kernels.norm import add_rmsnorm_mxfp8_h6144 as nm
from amd_kernels.norm.add_rmsnorm_mxfp8_h6144 import (add_rmsnorm_mxfp8, add_rmsnorm_mxfp8_reference, dequantize_mxfp8,
                                                      quantize_mxfp8_reference)

H = 6144
EPS = 1e-5
ROWS = (1, 2, 3, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256, 1024, 4097, 8192)
VARIANTS = [(False, False), (True, False), (False, True), (True, True)]


def require_gfx950():
    if not nm.available():
        pytest.skip("requires gfx950 with FlyDSL")


def make(m, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, H, generator=g, device="cuda") * scale).bfloat16()
    x2 = (torch.randn(m, H, generator=g, device="cuda") * scale).bfloat16()
    r = (torch.randn(m, H, generator=g, device="cuda") * 4 * scale).bfloat16()
    w = (torch.rand(H, generator=g, device="cuda") + 0.5).bfloat16()
    return x, x2, r, w


def check(out, x, r, w, x2=None, y=None):
    codes, scale, r_out = out[:3]
    rc, rs, rr, ry = add_rmsnorm_mxfp8_reference(x, r, w, EPS, x2)
    torch.cuda.synchronize()
    assert torch.equal(r_out, rr), "residual_out"
    if y is not None:
        qc, qs = quantize_mxfp8_reference(y)
        assert torch.equal(codes.view(torch.uint8), qc.view(torch.uint8)) and torch.equal(scale, qs)
        diff = y.view(torch.int16).int() - ry.view(torch.int16).int()
        # fp32 sum order differs from the reference: rare 1-ulp ties (~1e-5 of elements)
        assert int(diff.abs().max()) <= 1 and int((diff != 0).sum()) <= max(2, diff.numel() // 10_000)
    a, b = dequantize_mxfp8(codes, scale).double(), dequantize_mxfp8(rc, rs).double()
    live = b.abs().amax(-1) > 0
    cos = (a[live] * b[live]).sum(-1) / (a[live].norm(dim=-1) * b[live].norm(dim=-1))
    assert float(cos.min()) >= 0.99999, float(cos.min())
    assert bool((a[~live] == 0).all())
    assert (codes.view(torch.uint8) != rc.view(torch.uint8)).float().mean().item() <= 2e-5
    assert (scale != rs).float().mean().item() <= 1e-5


@pytest.mark.parametrize("has_x2,write_y", VARIANTS)
@pytest.mark.parametrize("m", ROWS)
def test_matches_reference(m, has_x2, write_y):
    require_gfx950()
    x, x2, r, w = make(m, m)
    x2 = x2 if has_x2 else None
    out = add_rmsnorm_mxfp8(x, r, w, EPS, x2=x2, write_y=write_y)
    codes, scale, r_out, y = out
    assert codes.shape == (m, H) and codes.dtype == torch.float8_e4m3fn and scale.shape == (m, H // 32)
    assert (y is not None) == write_y
    check(out, x, r, w, x2, y)
    again = add_rmsnorm_mxfp8(x, r, w, EPS, x2=x2, write_y=True)
    assert torch.equal(codes.view(torch.uint8), again[0].view(torch.uint8)) and torch.equal(scale, again[1])
    assert torch.equal(r_out, again[2]) and (y is None or torch.equal(y, again[3]))
    check(again, x, r, w, x2, again[3])


def test_extreme_rows():
    require_gfx950()
    x, x2, r, w = make(8, 5)
    x[0], r[0] = 0.0, 0.0
    x[1], r[1] = 3e38, 0.0  # near the bf16 maximum
    x[2], r[2] = 1e-30, 0.0  # the square underflows: the norm is eps-limited
    x[3], r[3] = 0.0, 0.0
    x[3, 4100] = 5.0
    x[4, ::2] = 1e-3
    x[5] = 60000.0
    r[6] = -x[6]  # the add cancels: a zero row
    out = add_rmsnorm_mxfp8(x, r, w, EPS, write_y=True)
    check(out, x, r, w, None, out[3])
    x2[7] = -x[7]  # the two addends cancel
    out = add_rmsnorm_mxfp8(x, r, w, EPS, x2=x2, write_y=True)
    check(out, x, r, w, x2, out[3])


def test_in_place_row_strides_and_caller_buffers():
    require_gfx950()
    m = 24
    x, x2, r, w = make(m, 8)
    wide = torch.zeros((2, m, H + 64), device="cuda", dtype=torch.bfloat16)
    wide[0, :, :H], wide[1, :, :H] = x, x2
    res = r.clone()
    codes = torch.empty((m, H), dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.empty((m, H // 32), dtype=torch.uint8, device="cuda")
    y = torch.empty((m, H), dtype=torch.bfloat16, device="cuda")
    out = add_rmsnorm_mxfp8(wide[0, :, :H], res, w, EPS, x2=wide[1, :, :H], residual_out=res, codes=codes,
                            scale=scale, y=y)
    assert out[0] is codes and out[1] is scale and out[2] is res and out[3] is y
    check(out, x, r, w, x2, y)


@pytest.mark.parametrize("has_x2,write_y", VARIANTS)
def test_graph_replay_with_poisoned_outputs(has_x2, write_y):
    require_gfx950()
    m = 16
    x, x2, r, w = make(m, 9)
    codes = torch.empty((m, H), dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.empty((m, H // 32), dtype=torch.uint8, device="cuda")
    r_out = torch.empty((m, H), dtype=torch.bfloat16, device="cuda")
    y = torch.empty((m, H), dtype=torch.bfloat16, device="cuda") if write_y else None
    kw = dict(x2=x2 if has_x2 else None, residual_out=r_out, codes=codes, scale=scale, y=y)
    add_rmsnorm_mxfp8(x, r, w, EPS, **kw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        add_rmsnorm_mxfp8(x, r, w, EPS, **kw)
    for seed in (10, 11):
        nx, nx2, nr, _ = make(m, seed, scale=2.0)
        for dst, src in ((x, nx), (x2, nx2), (r, nr)):
            dst.copy_(src)
        outs = (codes.view(torch.uint8), scale, r_out.view(torch.int16))
        for t in outs + (() if y is None else (y.view(torch.int16),)):
            t.fill_(7)
        g.replay()
        torch.cuda.synchronize()
        check((codes, scale, r_out), nx, nr, w, nx2 if has_x2 else None, y)


def scenario():
    from flydsl.compiler.jit_function import MlirCompiler

    from amd_kernels import warm_up

    warm_up.set_auto(True)
    late, original = [], MlirCompiler.compile

    def spy(*a, **k):
        if warm_up._current.get() is not None and not warm_up._in_warm_up.get():
            late.append(1)
        return original(*a, **k)

    MlirCompiler.compile = spy
    bad = []
    for m in (16, 1, 1024, 33):
        for has_x2, write_y in VARIANTS:
            before = len(late)
            x, x2, r, w = make(m, m)
            add_rmsnorm_mxfp8(x, r, w, EPS, x2=x2 if has_x2 else None, write_y=write_y)
            if len(late) > before:
                bad.append((m, has_x2, write_y))
    torch.cuda.synchronize()
    return {"late": bad, "reported": warm_up.late_compiles(), "warmed": len(warm_up.warmed())}


def test_first_call_warm_up_compiles_each_variant(tmp_path):
    require_gfx950()
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=900,
                          env={**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["late"] == [] and result["reported"] == 0 and result["warmed"] == 4, result


if __name__ == "__main__":
    print(json.dumps(scenario()))


@pytest.mark.parametrize("m", (4, 16, 24))
def test_codes_feed_the_mxfp8_gemm(m):
    """The hand-off: the codes and row-major scales go straight into the common MXFP8 GEMM (N 512) and give the GEMM
    of the reference's own codes, with no quantizer between them."""
    require_gfx950()
    from amd_kernels.gemm.mxfp8_common import gemm
    from amd_kernels.gemm.mxfp8_common.reference import compare, mxfp8_gemm_reference, quantize_mxfp8

    x, x2, r, w = make(m, 20 + m)
    g = torch.Generator(device="cuda").manual_seed(3)
    wq, ws = quantize_mxfp8((torch.randn(512, H, generator=g, device="cuda") * 0.05).bfloat16())
    wp, wsp = gemm.preshuffle_mxfp8_weight(wq, ws)
    codes, scale, _, _ = add_rmsnorm_mxfp8(x, r, w, EPS, x2=x2)
    out = gemm.mxfp8_gemm(codes, scale, wp, wsp, torch.bfloat16)
    rc, rs, _, _ = add_rmsnorm_mxfp8_reference(x, r, w, EPS, x2)
    ref = mxfp8_gemm_reference(rc, rs, wq, ws)
    torch.cuda.synchronize()
    c = compare(out, ref)
    assert c["cos"] >= 0.99999 and c["rel_l2"] <= 1e-3, c
