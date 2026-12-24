# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay time of ``add_rmsnorm_mxfp8`` per row count against the launches vLLM serves today, in three uses:
``input`` (a decoder layer's input: the routed + shared MoE add, vLLM's ``fused_add_rms_norm`` op, its Triton
``mxfp8_e4m3_quantize``: three launches) against the two-addend variant; ``input_y`` (the same, the bf16 row also read
by an indexer projection) against the two-addend variant with ``y``; ``post`` (the post-attention norm: the op and the
quantizer, the bf16 row read by the router) against the one-addend variant with ``y``. Up to 100 distinct inputs per
graph (1 GB at most), median of 5 rounds x 5 replays, us per call, rounds A B B A.
Run: python3 benchmarks/norm/add_rmsnorm_mxfp8_h6144/benchmark_add_rmsnorm.py [--rows 1,16,...] [--json out.jsonl]
"""

import argparse
import json
import statistics

import torch
from amd_kernels.norm.add_rmsnorm_mxfp8_h6144 import add_rmsnorm_mxfp8, warmup_add_rmsnorm_mxfp8
from vllm.kernels.aiter_ops import _rocm_aiter_rmsnorm2d_fwd_with_add_impl as fused_add_rms_norm
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

ROWS = (1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 8192)
EPS = 1e-5
H = 6144


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    return g


def timed(g, n):
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(5):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / (5 * n))
    return statistics.median(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default=",".join(map(str, ROWS)))
    p.add_argument("--json", default=None)
    args = p.parse_args()
    warmup_add_rmsnorm_mxfp8()
    w = (torch.rand(H, device="cuda") + 0.5).bfloat16()
    print("use | rows | served us | this entry us | change")
    for m in map(int, args.rows.split(",")):
        n = max(4, min(100, (1 << 30) // (m * H * 2 * 4)))
        bf = lambda: torch.randn(m, H, device="cuda").bfloat16()  # noqa: E731
        sets = [(bf(), bf(), bf()) for _ in range(n)]
        codes = [torch.empty(m, H, dtype=torch.float8_e4m3fn, device="cuda") for _ in range(n)]
        scales = [torch.empty(m, H // 32, dtype=torch.uint8, device="cuda") for _ in range(n)]
        r_outs = [torch.empty(m, H, dtype=torch.bfloat16, device="cuda") for _ in range(n)]
        ys = [torch.empty(m, H, dtype=torch.bfloat16, device="cuda") for _ in range(n)]

        def served(two):
            def run():
                for x, x2, r in sets:
                    h = x2 + x if two else x
                    y, _ = fused_add_rms_norm(h, r, w, EPS)
                    mxfp8_e4m3_quantize(y)
            return run

        def mine(two, write_y):
            def run():
                for i, (x, x2, r) in enumerate(sets):
                    add_rmsnorm_mxfp8(x, r, w, EPS, x2=x2 if two else None, residual_out=r_outs[i], codes=codes[i],
                                      scale=scales[i], y=ys[i] if write_y else None)
            return run

        for use, two, write_y in (("input", True, False), ("input_y", True, True), ("post", False, True)):
            gm, gb = graph(mine(two, write_y)), graph(served(two))
            tm, tb = [], []
            for g in (gm, gb, gb, gm):
                (tm if g is gm else tb).append(timed(g, n))
            a, b = statistics.median(tm), statistics.median(tb)
            print(f"{use} | {m} | {b:.2f} | {a:.2f} | {(a / b - 1) * 100:+.1f}%", flush=True)
            if args.json:
                with open(args.json, "a") as f:
                    f.write(json.dumps({"use": use, "rows": m, "served_us": b, "entry_us": a}) + "\n")
            del gm, gb
        del sets, codes, scales, r_outs, ys
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
