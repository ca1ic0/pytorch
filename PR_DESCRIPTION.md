# PR: Make test_dual_index_dtype_* expected dispatch code device-agnostic

Fixes intel/torch-xpu-ops#6770

## Problem

Seven `test_dual_index_dtype_*` cases in
`test/inductor/test_torchinductor_dynamic_shapes.py`
(`same_buffers` int32/int64, `rebuild_fallback`,
`inplace_kept_in_registers` int32/int64, `workspace_in_branch`
int32/int64) compare the generated wrapper's dispatch block against
`assertExpectedInline` strings that hardcode CUDA-specific symbols:

    buf0 = empty_strided_cuda((s77, 512), (512, 1), torch.float32)
    semaphores_cuda_0 = empty_strided_cuda((s77, ), (1, ), torch.uint32)

On XPU the wrapper emits `empty_strided_xpu` / `semaphores_xpu_0`, so the
assertions fail even though the generated code is otherwise identical
(same buffers, same launches, same allocation ordering - confirmed by
diffing the actual vs expected blocks). The `same_buffers` variant also
probes the pre-`if` region with the hardcoded
`"buf0 = empty_strided_cuda((s77, 512)"` substring, failing one assert
earlier for the same reason.

## Fix

Add a small helper next to `_dispatch_block`:

    def _expected_dispatch(expected: str, device: str) -> str:
        dev = torch.device(device).type
        return expected.replace("empty_strided_cuda", f"empty_strided_{dev}").replace(
            "semaphores_cuda", f"semaphores_{dev}")

and wrap the seven expected-code arguments (plus the `y_before_if`
substring check) with it. Behavior on CUDA builds is unchanged - the
replacement is the identity map when the device type is `cuda` - and any
future accelerator backend whose wrapper symbols follow the same
`*_<device>` convention gets the checks for free.

## Verification (Intel Arc B580, torch 2.17.0.dev20261214+xpu wheel)

Pytest selection `dual_index_dtype and (same_buffers or rebuild_fallback
or inplace_kept_in_registers or workspace_in_branch)`:

- Before: 7 failed (e.g. `AssertionError: Booleans mismatch: False is not
  True` with actual code showing `empty_strided_xpu` vs expected
  `empty_strided_cuda`).
- After: **7 passed** (71.7s).

## Scope

Test-only. No product code touched.
