import torch
import triton
import triton.language as tl

@triton.jit
def _mul_relu_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid0 = tl.program_id(0)  # блок по столбцам (ось N0, вектор x)
    pid1 = tl.program_id(1)  # блок по строкам (ось N1, вектор y)
    offs0 = pid0 * B0 + tl.arange(0, B0)
    offs1 = pid1 * B1 + tl.arange(0, B1)
    mask0 = offs0 < N0
    mask1 = offs1 < N1
    x = tl.load(x_ptr + offs0, mask=mask0)
    y = tl.load(y_ptr + offs1, mask=mask1)
    prod = y[:, None] * x[None, :]
    prod = tl.maximum(prod, 0)
    offs = offs1[:, None] * N0 + offs0[None, :]
    tl.store(z_ptr + offs, prod, mask=mask1[:, None] & mask0[None, :])


def mul_relu_block_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda, 'Тензоры должны быть на GPU (CUDA).'
    x = x.contiguous()
    y = y.contiguous()
    N0 = x.numel()
    N1 = y.numel()
    B0, B1 = 32, 32
    z = torch.empty((N1, N0), device=x.device, dtype=torch.promote_types(x.dtype, y.dtype))
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    _mul_relu_block_kernel[grid](x, y, z, N0, N1, B0, B1)
    return z
