# Add XPU fp16 tolerance overrides for adaptive_avg_pool1d/2d in inductor opinfo test

Context: intel/torch-xpu-ops#6773 (BMG CI failure, unassigned).

## Problem

`TestInductorOpInfoXPU.test_comprehensive_nn_functional_adaptive_avg_pool{1d,2d}_xpu_float16`
fails on Intel XPU (BMG) CI:

```
Mismatched elements: 1 / 192 (0.5%)
Greatest absolute difference: 1.9073486328125e-05 at index (0, 2, 1) (up to 1e-05 allowed)
Greatest relative difference: 0.0024662017822265625 at index (0, 2, 1) (up to 0.001 allowed)
```

The mismatch is in the **gradient** check (grad_input is input-shaped: 192 elements for the
`(3, 8, 8)` sample); the forward output is bit-identical.

## Root cause

The inductor lowering of `aten._adaptive_avg_pool2d_backward`
(`torch/_inductor/lowering.py`, `@register_lowering(aten._adaptive_avg_pool2d_backward)`)
deliberately replicates CUDA eager numerics: `round_to_input_dtype()` rounds every division
result and every accumulation to fp16, per the in-tree comment
*"Eager rounds each division and accumulation to the input dtype"* (CUDA eager backward is an
fp16 atomicAdd scatter, so each contribution is rounded to fp16).

The XPU eager kernel (torch-xpu-ops `AdaptiveAveragePooling2dKernels.cpp`) instead accumulates
grad_input in **fp32 opmath with a single final rounding** — it is *more* accurate than CUDA
eager, but therefore differs from the compiled fp16-rounded kernel by 1–2 fp16 ulps, which
exceeds the default fp16 tolerances (atol=1e-5, rtol=1e-3).

Example from the generated Triton kernel (each term individually rounded to fp16 before the
fp32 add):

```
tmp10 = (tmp7 / tmp9)          # fp32 division
tmp11 = tmp10.to(tl.float16)   # round to fp16          <-- deliberate CUDA-eager mimicry
...
tmp34 = tmp19 + tmp33          # fp32 add
tmp35 = tmp34.to(tl.float16)   # final round
```

## Why a tolerance override (and not a numerics change)

- Upstream already accepts this exact compiled-vs-eager discrepancy class for the same op on
  CUDA: `inductor_override_kwargs["cuda"]` contains
  `("nn.functional.adaptive_avg_pool2d", f16): {"reference_in_float": True, "atol": 2e-5, "rtol": 0.02}`.
- Changing the lowering to accumulate in fp32 would alter numerics on **all** backends and would
  widen the compiled-vs-eager gap on CUDA (whose eager is fp16-everything), requiring CUDA-side
  revalidation. The XPU-side override is the precedent-consistent, zero-risk fix.
- `reference_in_float` is intentionally **not** included for XPU: the eager-vs-reference check
  already passes there with default settings.

## Verification (Arc B580, wheel 2.17.0.dev20261218+xpu = test file's exact commit)

Running the CI reproducer with the wheel-matched test tree **bit-exactly reproduces** the CI
failure before the change:

| Case | Before | After |
|---|---|---|
| pool1d fp16, CI sample idx 2 | FAIL — bit-exact CI match (1/192, 1.9073e-05 @ (0,2,1), rel 2.466e-03) | **OK** |
| pool1d fp16, all samples | — | **OK** |
| pool2d fp16, all samples | FAIL (1/512, 2.2888e-05 @ (0,0,6,2)) | **OK** |
| pool1d fp32 (untouched path) | PASS | PASS |

A standalone battery over seeds/shapes (fp16, 1d+2d) shows 0.2–3% of grad_input elements off by
1–2 fp16 ulps (max abs 4.9e-4, max rel ~2.5e-3) — well within the mirrored atol=2e-5/rtol=0.02
and consistent with the tolerance values already used for CUDA.
