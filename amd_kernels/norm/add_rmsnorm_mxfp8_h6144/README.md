# Residual add + RMSNorm + MXFP8 quant, H 6144 (gfx950)

## What it does

A decoder layer's residual add, its RMSNorm and the MXFP8 quantization of the normed row, in one launch. In: bf16
`x` `[M, 6144]`, an optional second addend `x2` (the routed and the shared MoE outputs, added as a separate bf16 add
would), bf16 `residual`, bf16 weight `[6144]`, fp32 eps. Out: e4m3 codes `[M, 6144]` and E8M0 scale bytes `[M, 192]`,
both row-major (the data and scale of vLLM's pre-quantized `QuantizedActivation` for the MXFP8 linear), bf16
`residual_out` (may be `residual`) and, with `write_y`, the bf16 normed row for a bf16 consumer. M >= 0.

Contract (`reference.py`): `residual_out` is exact; `y = bf16(s * rsqrt(mean(s^2) + eps) * w)` with one rounding,
quantized from that bf16 value as vLLM's `mxfp8_e4m3_quantize`. The square sum is the kernel's own fixed tree and the
rsqrt the hardware's, so the output is not bitwise equal to a separate norm + quantizer: about 1e-5 of the bf16 values
of `y` differ by one ulp, and about 1e-6 of the codes with them; scales matched in every test. The codes are bit for bit
the quantizer's on the kernel's own `y`; two runs match bit for bit.

## Entry points

- `add_rmsnorm_mxfp8`: codes, scales, `residual_out` and optionally `y` of a row block; outputs may be the caller's
  static buffers; graph-capture safe, no atomics, bitwise repeatable.
- `warmup_add_rmsnorm_mxfp8`: compiles the four variants (with or without `x2`, with or without `y`) before capture.

One kernel per variant at every M (`kernel.py`: a workgroup of 384 lanes per row, 16 columns per lane).

## Performance

One MI355X, graph replay of up to 100 distinct inputs, median of 5 x 5 replays, rounds A B B A, us per call. Baseline:
the served launches, the bf16 add (input only), vLLM's `fused_add_rms_norm` op (bf16 out) and its Triton
`mxfp8_e4m3_quantize`. input: two addends; input_y: the same with `y`; post: one addend with `y`.

| rows | 1 | 4 | 8 | 16 | 24 | 32 | 64 | 8192 |
|---|---|---|---|---|---|---|---|---|
| input, served | 5.87 | 6.53 | 6.53 | 7.02 | 7.35 | 7.32 | 7.54 | 134.26 |
| input, this entry | 2.44 | 2.80 | 2.91 | 3.13 | 3.15 | 3.17 | 3.93 | 78.53 |
| input_y, served | 6.18 | 6.53 | 6.59 | 7.01 | 7.35 | 7.15 | 7.55 | 135.87 |
| input_y, this entry | 2.54 | 2.82 | 2.87 | 3.15 | 3.17 | 3.37 | 4.00 | 94.98 |
| post, served | 4.05 | 4.09 | 4.25 | 4.76 | 4.95 | 5.00 | 5.25 | 84.18 |
| post, this entry | 2.30 | 2.39 | 2.46 | 2.93 | 2.99 | 3.04 | 3.82 | 77.23 |

## Tests

```bash
python3 -m pytest tests/norm/add_rmsnorm_mxfp8_h6144 -q
python3 benchmarks/norm/add_rmsnorm_mxfp8_h6144/benchmark_add_rmsnorm.py
```

One GPU: 18 row counts (1-8192) x four variants against the reference, extreme rows, in-place residual, row strides,
caller buffers, graph replay with poisoned outputs, no compile after the warm-up, codes fed to the MXFP8 GEMM.
