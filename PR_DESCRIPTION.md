# Inductor: extend CUDA-only scalar-precision gates to XPU

Fixes intel/torch-xpu-ops#6971

## Problem

`test/inductor/test_torchinductor.py::CudaScalarAddSubPrecisionTestXPU`
(40 subtests) fails on XPU: bf16/fp16 `x + 0.01*alpha`, `x - x.shape[0]`
and friends produce results rounded through the low-precision dtype
before the arithmetic (e.g. 2049 rounds to fp16's 2048 before the
subtract), unlike eager which computes arithmetic scalars in the fp32
opmath type. The CUDA behavior was fixed by pytorch#203999 (and
follow-ups), but the new code paths are gated on
`device.type == "cuda"` / `BackendFeature` checks that exclude XPU,
although XPU eager kernels follow the same OPMATH_SCALAR_CASTING
contract (SYCL kernels mirror CUDA's opmath convention) and XPU runs the
same Triton backend.

Concrete failure (fp16, length 2049): `x - x.shape[0]` with
`emulate_precision_casts` returns 0.0 compiled vs -1.0 eager: the scalar
enters the fused kernel through the emulate_precision_casts downcast
sandwich (fp32 -> fp16 -> fp32) because the
`BackendFeature.OPMATH_SCALAR_CASTING` scalar bypass in
`make_pointwise.inner_fn` only fires for CUDA
(`torch/_inductor/codegen/common.py::get_backend_features`).

## Fix

Extend the CUDA-only gates to XPU (same Triton backend, same eager
scalar contract):

1. `torch/_inductor/codegen/common.py`: `get_backend_features` adds
   `BackendFeature.OPMATH_SCALAR_CASTING` for XPU too - this is the core
   fix; it makes the emulate_precision_casts scalar bypass in
   `make_pointwise` and `promote_constants` apply on XPU.
2. `torch/_inductor/lowering.py`: the fp64-promotion in `promote` and the
   add-with-alpha FMA path also accept XPU.
3. `torch/_inductor/codegen/triton.py`: `_strict_cuda_pointwise` and the
   `rounds_float64_once` check in `to_dtype` also accept XPU.

## Verification (Intel Arc B580, torch 2.17.0.dev20261226+xpu wheel)

Before: `pytest inductor/test_torchinductor.py -k
CudaScalarAddSubPrecisionTestXPU` -> 40 failed, 6 passed (exactly the
issue's numbers).

After: 40/40 subtests pass (46 passed total).

The 257-length cases passed before and after (exactly representable);
the 2049 cases are the discriminating ones.
