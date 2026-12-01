import torch
import triton
import triton.language as tl


@triton.jit
def _long_sum_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    # Одна программа обрабатывает одну строку
    row = tl.program_id(0)

    # Поэлементный аккумулятор: B1 частичных сумм
    acc = tl.zeros((B1,), dtype=tl.float32)

    for start in range(0, T, B1):
        offs = start + tl.arange(0, B1)
        mask = offs < T  # отсекаем выход за конец строки
        x = tl.load(x_ptr + row * T + offs, mask=mask, other=0.0)
        acc += x.to(tl.float32)

    # Одна редукция после цикла
    tl.store(out_ptr + row, tl.sum(acc, axis=0))


def sum_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2, "x должен иметь форму (N0, T)"
    assert x.is_cuda, "x должен лежать на GPU"

    x = x.contiguous()  # ядро считает, что шаг между строками равен T
    N0, T = x.shape
    out = torch.empty(N0, device=x.device, dtype=x.dtype)
    if N0 == 0:
        return out

    # Наибольшая степень двойки меньше T, но не больше 1024
    # (при T <= 1 берём 1)
    B1 = max(1, min(1024, triton.next_power_of_2(T) // 2))

    grid = (N0,)
    _long_sum_kernel[grid](x, out, N0, T, B1=B1)
    return out


if __name__ == "__main__":
    for N0, T in [(1, 1), (4, 7), (8, 1024), (16, 1025), (32, 10000)]:
        x = torch.randn(N0, T, device="cuda")
        out = sum_triton(x)
        ref = x.sum(dim=1)
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-3), (N0, T)
        print(f"OK: N0={N0}, T={T}")
