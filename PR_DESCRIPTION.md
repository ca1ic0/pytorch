# mkldnn XPU matmul: never hand a misaligned contiguous operand to oneDNN

**Issue:** https://github.com/intel/torch-xpu-ops/issues/7022 (reproduction + root cause; fix lives in the pytorch repo, not torch-xpu-ops)
**Branch:** `fix/matmul-misaligned-contiguous-xpu` on ca1ic0/pytorch (based on pytorch main @ 82d5e3e8d73-era content; verified on 812f119 tree + torch-xpu-ops main)
**Hardware verified:** Intel Arc B580 Graphics (BMG)

## Summary

`a @ b` on XPU silently returns wrong results when a bf16/fp16 operand is
**contiguous but starts at a non-64-byte-aligned address** (e.g. a view one
element into its storage). The root cause is in
`aten/src/ATen/native/mkldnn/xpu/detail/Utils.cpp::is_onednn_matmul_strides`:

```cpp
if (tensor.is_contiguous())
  return true;                                   // (1) early accept

if (tensor.storage_offset() > 0 && !is_64_bytes_aligned(tensor))
  return false;                                  // (2) alignment check — unreachable for contiguous
```

The contiguity early-return at (1) bypasses the 64-byte alignment check at
(2), so a misaligned contiguous pointer goes straight to oneDNN. oneDNN
[documents](https://uxlfoundation.github.io/oneDNN/dev_guide_c_and_cpp_apis.html)
a 64-byte minimum operand alignment for Intel GPUs and only warns under
verbose logging. Additionally, even with the check reordered, the call sites
use plain `.contiguous()`, which is a **no-op** for an already-contiguous
tensor — the misaligned tensor would still be passed through.

## Fix (same approach as #177956 for conv)

1. `Utils.cpp` — check alignment **before** the contiguity early-return.
2. Call sites — replace `.contiguous()` with `make_contiguous_and_aligned()`
   (already available in `Utils.cpp`, used by `GroupedMatmul.cpp`) so a
   rejected tensor is actually copied to an aligned buffer:
   - `detail/Matmul.cpp` (matmul/mm/bmm path): m1, m2, dst
   - `detail/QMatmul.cpp`: m1, m2, dst
   - `Blas.cpp` (addmm post-binary-add operand): both sites

`make_contiguous_and_aligned` emits the existing
"Tensor is not 64-byte aligned. Cloning…" warning when it has to copy, and
`dst` copy-back (`result.copy_(dst)`) already exists in both matmul kernels,
so misaligned `out=` results keep working.

## Verification (B580, bf16/fp16)

Before: `a @ b` relative error **1.4386** for a 64×64 bf16 `b` at
`data_ptr() % 64 == 2`; `.clone()` control 0.00168 (matches the issue).
After the patch:

| case | result |
|---|---|
| mm, offsets 1/2/3/16/31 (bf16 + fp16) | all ≤ 0.0017 ✓ |
| bmm, offset 1 | ✓ |
| `F.linear`, weight at offset 1 | ✓ |
| fp32 control | 0.0 ✓ |
| "not 64-byte aligned. Cloning" warning fires | ✓ (proves the aligned-copy path is taken) |

## Notes for the PR

- Applies the same misalignment handling to matmul that #177956 applied to
  conv.
- The issue reporter suggested exactly this fix; this branch implements and
  validates it.
- File list: `detail/Utils.cpp`, `detail/Matmul.cpp`, `detail/QMatmul.cpp`,
  `Blas.cpp`.
