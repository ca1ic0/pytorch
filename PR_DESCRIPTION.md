# Update XPU profiler tree snapshot after `multi_tensor_apply` metadata merge

Fixes intel/torch-xpu-ops#6350

## Summary

`TestProfilerTreeDeviceXPU.test_profiler_experimental_tree_xpu` began failing
on the torch-xpu-ops CI because the recorded XPU expectation for an SGD
optimizer step still describes the **old** `aten::_foreach_add_` memory
traffic. torch-xpu-ops commit `2843d535` ("Optimize foreach OP by reducing
data transfer times", intel/torch-xpu-ops#5894, merged 2026-11-24) packs the
per-tensor address table and the per-work-group table into a single device
allocation and submits a single H2D copy, so the actual tree now contains
**one** `urEnqueueUSMMemcpy` and no `aten::empty` dispatches under
`aten::_foreach_add_` (the merged device buffer and the pinned host block
show up as two `[memory]` nodes):

```diff
                   aten::_foreach_add_
                     urEnqueueUSMMemcpy
                       Memcpy H2D (Host (Driver Allocated) -> Device)
-                    urEnqueueUSMMemcpy
-                      Memcpy H2D (Host (Driver Allocated) -> Device)
                     urEnqueueKernelLaunchWithArgsExp
                       at::native::xpu::multi_tensor_apply_kernel<...>
-                    aten::empty
-                      [memory]
-                    aten::empty
-                      [memory]
                     [memory]
                     [memory]
```

This PR refreshes the inline expectation to the new (leaner) behavior.

## Root cause

The expectation was recorded against the pre-#5894 `multi_tensor_apply`,
which allocated the two metadata blocks through `at::empty` (visible as
`aten::empty` + `[memory]`) and submitted two explicit H2D copies from
pinned host memory. #5894 keeps the metadata byte count but merges the
allocations and copies, removing one dispatch-visible copy and both
`aten::empty` calls. No product behavior regressed — the failure is purely a
stale test snapshot (the auto-filed issue's title describes the direction
inverted; the actual tree has *fewer* memory operations than expected).

## Testing

Verified end-to-end on an Intel Arc A770 (the tree is device-independent;
it matches the official CI runner's B60 output verbatim):

1. torch `2.16.0.dev20261120+xpu` (predates #5894) + unchanged expectation:
   `Ran 1 test ... OK` — old wheel matches the old snapshot.
2. torch `2.16.0.dev20261129+xpu` (includes #5894) + unchanged expectation:
   `FAILED (failures=1)` — reproduces the issue; the diff is identical to
   the CI failure log (one fewer `urEnqueueUSMMemcpy`, no `aten::empty`,
   same trailing `[memory]` pair).
3. torch `2.16.0.dev20261129+xpu` + this snapshot update:
   `Ran 1 test ... OK`.
