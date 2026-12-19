# PR: Skip MultiKernelTestOnlyCuda when CUDA is unavailable

Fixes intel/torch-xpu-ops#6768

## Problem

`MultiKernelTestOnlyCuda.test_benchmark_sub_kernels_captures_on_current_stream`
(test/inductor/test_multi_kernel.py) allocates `torch.zeros(1, device="cuda")`
and drives `torch.cuda.CUDAGraph` capture unconditionally. On builds compiled
without CUDA (XPU-only nightly builds used by intel/torch-xpu-ops CI) the test
runs and fails with:

    AssertionError: Torch not compiled with CUDA enabled
      torch/cuda/__init__.py:613 in _lazy_init

The class already declares its hardware scope twice - by name ("...OnlyCuda")
and metadata (`hw_classification = HardwareClassification.CUDA`) - but there is
no runtime skip guard, so unittest still collects and runs it outside CUDA.

## Fix

Add the standard CUDA-availability guard to the class:

- import `TEST_CUDA` from `torch.testing._internal.common_utils` (already the
  home of this file's other gates, e.g. `skipIfXpu`);
- decorate the class with `@unittest.skipIf(not TEST_CUDA, "CUDA-only test")`.

Class-level (not per-method): the whole class is CUDA-only, and future tests
added to it inherit the guard. No CUDA behavior changes; on CUDA builds
`TEST_CUDA` is True and nothing is skipped.

## Verification (Intel Arc B580, torch 2.17.0a0, XPU-only build)

- Before: `python test/inductor/test_multi_kernel.py
  MultiKernelTestOnlyCuda.test_benchmark_sub_kernels_captures_on_current_stream`
  -> AssertionError: Torch not compiled with CUDA enabled (matches #6768).
- After: the same invocation reports `skipped 'CUDA-only test'`; the rest of
  the module (MultiKernelTestGeneric / MultiKernelTest) still collects and
  runs unchanged.

## Scope

Test-only, 2 lines. No product code touched.
