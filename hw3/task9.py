import torch
import triton
import triton.language as tl


@triton.jit
def _long_softmax_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    # Одна программа обрабатывает одну строку
    row = tl.program_id(0)
    row_ptr = x_ptr + row * T
    out_row_ptr = out_ptr + row * T
    LOG2E: tl.constexpr = 1.4426950408889634  # log2(e): exp(x) = exp2(x * log2(e))

    # Проход 1: максимум по строке (поэлементный аккумулятор, одна редукция после цикла)
    acc_max = tl.full((B1,), float("-inf"), dtype=tl.float32)
    for start in range(0, T, B1):
        offs = start + tl.arange(0, B1)
        mask = offs < T  # хвост строки
        x = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32)
        acc_max = tl.maximum(acc_max, x)
    row_max = tl.max(acc_max, axis=0)

    # Проход 2: сумма экспонент в стабильной форме exp(x - row_max)
    acc_sum = tl.zeros((B1,), dtype=tl.float32)
    for start in range(0, T, B1):
        offs = start + tl.arange(0, B1)
        mask = offs < T
        x = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32)
        acc_sum += tl.exp2((x - row_max) * LOG2E)  # для замаскированных exp2(-inf) = 0
    row_sum = tl.sum(acc_sum, axis=0)

    # Проход 3: нормализация и запись
    inv_sum = 1.0 / row_sum
    for start in range(0, T, B1):
        offs = start + tl.arange(0, B1)
        mask = offs < T
        x = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32)
        y = tl.exp2((x - row_max) * LOG2E) * inv_sum
        tl.store(out_row_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2, "x должен иметь форму (N0, T)"
    assert x.is_cuda, "x должен лежать на GPU"

    x = x.contiguous()  # ядро считает, что шаг между строками равен T
    N0, T = x.shape
    out = torch.empty_like(x)
    if N0 == 0 or T == 0:
        return out

    # Наибольшая степень двойки меньше T, но не больше 1024
    # (при T <= 1 берём 1)
    B1 = max(1, min(1024, triton.next_power_of_2(T) // 2))

    grid = (N0,)
    _long_softmax_kernel[grid](x, out, N0, T, B1=B1)
    return out


if __name__ == "__main__":
    for N0, T in [(1, 1), (4, 7), (8, 1024), (16, 1025), (32, 10000)]:
        x = torch.randn(N0, T, device="cuda") * 10
        out = softmax_triton(x)
        ref = torch.softmax(x, dim=1)
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-6), (N0, T)
        print(f"OK: N0={N0}, T={T}")

    # Стабильность: большие значения не должны давать inf/nan
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device="cuda")
    assert torch.allclose(softmax_triton(x), torch.softmax(x, dim=1), atol=1e-6)
    print("OK: stability")
