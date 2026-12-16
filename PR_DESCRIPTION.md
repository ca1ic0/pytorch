# Fix XPU segfault for conv/conv_transpose with zero-sized output (intel/torch-xpu-ops#6689)

## Summary

`at::native::xpu::_convolution_out` (aten/src/ATen/native/mkldnn/xpu/Conv.cpp) invokes
oneDNN (`onednn::deconvolution` / `onednn::convolution`) even when the computed output is
empty (numel == 0). The oneDNN SYCL interop path then submits a kernel with a zero-sized
descriptor and crashes inside `libsycl` (`DeviceKernelInfo::setCompileTimeInfoIfNeeded`),
segfaulting the process.

## Repro (Intel Arc B580, torch 2.17.0.dev20261213+xpu)

```python
import torch
m = torch.nn.ConvTranspose2d(3, 1, 2, 2, 2, bias=False).xpu()
y = m(torch.randn(1, 3, 2, 2, device="xpu"))   # output (1, 1, 0, 0) -> SIGSEGV before this fix
```

gdb stack (before fix):
```
#0  sycl::_V1::detail::DeviceKernelInfo::setCompileTimeInfoIfNeeded (libsycl)
...
#6  dnnl::impl::xpu::sycl::stream_impl_t::get_output_event()
#7  dnnl_sycl_interop_primitive_execute
#8  at::native::onednn::deconvolution
#9  at::native::xpu::_convolution_out          <- no empty guard
#10 at::native::xpu::_convolution
#11 at::native::xpu::convolution_overrideable
```

## Fix

Mirror the cuDNN guard in `aten/src/ATen/native/cudnn/ConvShared.cpp`
(`if (output_t.numel() == 0) return output_t;`): skip the oneDNN call and return the
empty output as-is, in both the transposed and non-transposed forward branches.
Backward is unaffected: the existing `input.numel() > 0` guard plus oneDNN's tolerance
of empty grad_output already produce correct zero gradients (verified via autograd).

## Verification (Intel Arc B580, source build 2.17.0a0+git8887a55)

- Eager forward with zero-size output returns `(1, 1, 0, 0)` instead of SIGSEGV.
- `torch.compile` body of
  `inductor/test_torchinductor.py::test_conv_transpose_zero_size_output` now fails in
  the *meta/FakeTensor* stage with "Output size is too small" — that is the separate,
  already-tracked upstream issue #195590 (meta rejects a zero-size output that eager
  returns), which affects CUDA equally and is out of scope here.
- Autograd through the empty output: `y.sum().backward()` gives zero grads with the
  correct shape (no crash).
- Happy path unchanged: conv2d/conv_transpose2d fp32 contiguous + channels_last results
  identical before/after (guard only triggers for numel == 0).

Fixes intel/torch-xpu-ops#6689
