# Register the quantized tensor lifecycle for the `QuantizedXPU` dispatch key

Fixes intel/torch-xpu-ops#6382

## Summary

Creating (or moving) a quantized tensor on XPU currently raises
`NotImplementedError`, because the quantized factory ops and the core
lifecycle ops are only registered for `QuantizedCPU`/`QuantizedCUDA`:

```
NotImplementedError: Could not run 'aten::_empty_affine_quantized' with arguments
from the 'QuantizedXPU' backend. ... 'aten::_empty_affine_quantized' is only
available for these backends: [CPU, XPU, Meta, QuantizedCPU, BackendSelect, Python, ...]
```

This blocks `test_ravel_xpu` / `test_flatten_xpu` (which build a quantized
tensor with `torch._empty_affine_quantized`), `torch._make_per_tensor_quantized_tensor`
on XPU (its implementation calls `at::_empty_affine_quantized` internally), and
`quantized_cpu_tensor.to('xpu')` (blocked on `aten::empty_quantized`).

This PR adds `QuantizedXPU` to the dispatch lines of the 25 ops that use the
same device-generic kernel as their `QuantizedCPU, QuantizedCUDA` entries:

* factories: `_empty_affine_quantized`, `_empty_per_channel_affine_quantized`,
  `empty_quantized`, `empty.memory_format`, `empty_like`, `empty_strided`
* view/layout: `view`, `_reshape_alias`, `as_strided`, `squeeze` (×3),
  `unsqueeze`, `unfold`, `clone`, `set_.source_Storage_storage_offset`
* quantizer introspection: `qscheme`, `q_scale`, `q_zero_point`,
  `q_per_channel_scales`, `q_per_channel_zero_points`, `q_per_channel_axis`
* `dequantize.self` (needed by `torch.testing`'s tensor comparison, which
  dequantizes quantized inputs), `fill_.Scalar`, `fill_.Tensor`

plus one line in `torchgen/model.py` so `QuantizedXPU` is an accepted dispatch
key for codegen (it already exists in `c10::Backend` and in
`is_xpu_dispatch_key`). Ops whose CUDA entries point at CUDA-specific kernels
(`relu`, `gelu`, `masked_fill_`, `int_repr`, `index_select`,
`_adaptive_avg_pool2d`, `quantized_max_pool2d_cudnn`,
`_index_put_impl_quantized_cuda_`, `min.dim`/`max.dim`) are left for
follow-up, as is `aten::flip` (intel/torch-xpu-ops#6137): torch-xpu-ops' XPU
flip kernel explicitly rejects quantized inputs (`XPU current does not flip
for quantized tensor`), so a mere dispatch entry is not enough there.
The stale `skipXPUIf` gates on `test_ravel`/`test_flatten`
(pointing at the closed intel/torch-xpu-ops#2358) are removed.

## Root cause

The implementations are device-generic: the factories funnel into
`new_qtensor`, which resolves the allocator through
`at::accelerator::isAccelerator(device.type())` → `at::GetAllocator(...)`
(already covers XPU) and wraps the storage in a `QTensorImpl`; the
view-family ops are the same structure-only kernels already registered for
the plain `XPU` key; the introspection ops only read the quantizer;
`dequantize_quantized` serves CUDA through the same entry and launches a
device kernel. `QuantizedCUDA` ships the identical entries, so the risk is
limited to the newly generated `RegisterQuantizedXPU.cpp` unit.

## Testing

Built pytorch main (d0f2af8) + torch-xpu-ops main @ 92b77d10 from source with
these changes on an Intel Arc A770 (DG2):

* `torch._empty_affine_quantized([5,5,5,5], scale=2, zero_point=3,
  dtype=torch.quint8, device='xpu')` → quantized quint8 xpu tensor
  (previously `NotImplementedError`); `ravel`/`flatten(0,2)`/`flatten(0,1)`/
  view work, including zero-numel and non-contiguous ravel (copy path).
* `_empty_per_channel_affine_quantized(..., device='xpu')` works, as do
  `qscheme`/`q_scale`/`q_zero_point` and the per-channel introspection family
  (zero points passed as an int32 XPU tensor; note that
  `torch.tensor(..., dtype=torch.qint32)` fails identically on CPU, so qint32
  zero-point tensors cannot be constructed that way on either device).
* `torch.quantize_per_tensor(cpu_float, ...).to('xpu')` works (the
  `empty_quantized` path), and `.cpu()` round-trips equal.
* `torch._make_per_tensor_quantized_tensor(xpu_tensor, ...)` works.
* `TestOldViewOpsDeviceTypeXPU::test_ravel_xpu` and `test_flatten_xpu` pass
  with the skips removed.

Caveats documented for reproducibility: this A770's bundled driver rejects
any kernel referencing the fp64 aspect (`Required aspect fp64 is not
supported on the device`), which affects `torch.randn(device='xpu')` and the
device-side double tolerance math inside `assertEqual`/`dequantize`. The
test harness therefore neutralized `randn` and compared on CPU; both are
irrelevant to the assertions and to CI hardware (B60), where the fp64 path
works.

Known follow-ups: `aten::equal`/`aten::eq` on quantized XPU tensors still
raise (they have no `QuantizedCUDA` entry either — `torch.testing` compares
via `dequantize`), the CUDA-kernel-specific ops listed above, and the
torch-xpu-ops-side `flip` kernel (#6137).
