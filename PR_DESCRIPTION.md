# Enable the copy.out view-sized fast path on XPU

Fixes intel/torch-xpu-ops#6707

## Summary

`aten.copy.out(self, src, non_blocking, out=out)` registered by #206312 has a
fast path that avoids `clone_preserve_strides(self)`, but its `dense` gate only
admits `self.device().is_cpu() || self.device().is_cuda()`. On XPU,
`copy.out` from a small view of a large arena still clones the whole backing
storage: `test_copy_out_no_storage_clone_cuda_memory` reports a peak
allocation exceeding the expected value by the full arena size
(e.g. arena_factor=1: +1049088 B = (2^18+2) float32 rounded up to the
allocation granularity; arena_factor=4: +4194816 B). The copied values are
correct; only the memory behavior is wrong.

## Fix

Add `self.device().is_xpu()` to the `dense` condition in `copy_out`
(`aten/src/ATen/native/Copy.cpp`). With the gate open, the existing
preconditions (same device/dtype/sizes, resizable storages, no src/out
overlap) guard the direct `out.copy_(src, non_blocking)` fast path; the
dtype-conversion case keeps the view-sized `at::empty(...)` temporary.
XPU's `copy_` handles the strided-view out and the non_blocking flag the
same way CUDA does, so no backend change is required.

Also make `test_copy_out_no_storage_clone_cuda_memory` device-agnostic
(`@onlyCUDA` -> `@onlyAccelerator`, `torch.cuda.*` memory/sync calls ->
`torch.accelerator.*`, both available on XPU) so the XPU instantiation
actually runs it and covers this path in CI.

## Validation (Intel Arc B580, torch 2.17.0.dev20261214+xpu / source build)

Standalone replica of the test (same `n = 1 << 18`, same parametrization):

| case | before (peak) | after (peak) | expected |
|---|---|---|---|
| arena_factor=1, shared_out=False, f32 | 4195328 (FAIL) | **3146240 (PASS)** | 3146240 |
| arena_factor=4, shared_out=False, f32 | 11535360 (FAIL) | **7340544 (PASS)** | 7340544 |
| arena_factor=4, shared_out=True, f32 | 10486784 (FAIL) | **6291968 (PASS)** | 6291968 |
| arena_factor=4, shared_out=False, f64 | 15730176 (FAIL) | **12583936 (PASS)** | 12583936 |

After the fix every case reports `peak == before + temporary` with `diff=0`
(f64 conversion keeps only the one view-sized temporary), `out` and `inp`
values correct, `result is out`.

Official test, device-agnostic instantiation on XPU:
`pytest test_torch.py::TestTorchDeviceTypeXPU -k
test_copy_out_no_storage_clone_cuda_memory` -> **4 passed**
(before the fix, the 4 XPU instantiations fail with
`Expected 3146240 but got 4195328` / `Expected 22022144 but got 27262976`
and variants).
