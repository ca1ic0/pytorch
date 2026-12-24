Enable the small-k topk decomposition on XPU

Context: intel/torch-xpu-ops#6848 (unassigned, XPU parity).

## Problem

The Inductor small-k topk decomposition (`topk_small_k` in
`torch/_inductor/decomposition.py`) is gated on `self.device.type != "cuda"`,
so on XPU `torch.compile(lambda t: torch.topk(t, k, dim=-1))` (small k, last
dim, n <= 1024, fp16/bf16/fp32) still emits the ATen fallback
(`aten.topk.default`) instead of the fused persistent-reduction Triton kernel.
With the CUDA-only test gate removed, XPU CI fails:

```
AssertionError: <re.Match object; span=(1020, 1038), match='aten.topk.default('> is not None
```

This path matters for MoE routers (top 1-16 experts per token over short rows).

## Change

- `torch/_inductor/decomposition.py`: the opt-out gate becomes
  `self.device.type not in ("cuda", "xpu")`. The decomposition is plain
  argmax/gather/where over int32 order keys and is device-agnostic for Triton
  backends; the existing `torch.version.hip` check keeps ROCm excluded
  ("not measured on ROCm yet"), and CPU/MPS are unaffected.
- `test/inductor/test_torchinductor.py`: `test_topk_small_k` now also runs on
  XPU (`GPU_TYPE not in ("cuda", "xpu")`), matching the widened gate.

## Validation (Intel Arc B580 / BMG, torch 2.17.0a0+git8887a55)

The `topk_small_k` function and the `test_topk_small_k` body at main
(a8e3045) are byte-identical to the validated build tree, so the results below
apply to this patch as-is.

- Before: `TritonCodeGenTests::test_topk_small_k` FAILS with the assertion
  above (fallback still emitted).
- After: the same test PASSES (24.95 s) — last-dim cases emit no
  `aten.topk.default`, non-last-dim cases keep the fallback, values/indices
  bit-exact vs the stable reference (int16/int32 view comparison),
  tie-break/+0/-0/NaN ordering checks included.
- Extended battery (24 cases, all OK): k=1/16, n=1024/1025 boundary,
  k>n error path unchanged, non-last dims, `largest=False` (ATen fallback,
  bit-exact vs eager), tie-heavy inputs, all-specials mixes
  (inf/-inf/NaN/negative-NaN/+0/-0), all-(-inf) and all-NaN rows,
  fp16 tiny values, bf16 wide exponents, 3D last dim, strided views —
  compiled output bit-exact vs the stable reference, and XPU eager
  cross-checked against CPU eager on fallback paths.
- Neighbor test `TritonCodeGenTests::test_topk_decompose_sort_ops`
  (config.patch `triton.decompose_sort_ops=True` path): still passes (11.2 s).

Perf (median of 30, torch.compile end-to-end, B580):

| shape | dtype | k | eager | compile (patched) | compile (fallback, unpatched) |
|---|---|---|---|---|---|
| (4096, 128) | bfloat16 | 8 | 0.110 ms | 0.032 ms (3.42x vs eager) | 0.238 ms |
| (4096, 128) | float32 | 8 | 0.080 ms | 0.085 ms (0.94x) | — |
| (8192, 256) | bfloat16 | 8 | 0.200 ms | 0.197 ms (1.02x) | — |
| (1024, 64) | float32 | 4 | 0.019 ms | 0.059 ms (0.33x) | 0.018 ms |

The MoE-router-like bf16 shape (the motivating case) is ~7x faster than the
ATen fallback path; wide fp32 rows are on par; tiny shapes regress ~3x in
absolute terms (< 40 us) because the k-round persistent reduction is slower
than ATen's radix select there — the same trade-off upstream already accepts
on CUDA by defaulting the decomposition on.
