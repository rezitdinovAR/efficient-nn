import torch
import triton
import triton.language as tl


@triton.jit
def _flashatt_kernel(q_ptr, k_ptr, v_ptr, out_ptr, T, B1: tl.constexpr, LOG2E: tl.constexpr):
    # Одна программа обрабатывает один запрос q[i] и выдаёт out[i]
    i = tl.program_id(0)
    q = tl.load(q_ptr + i).to(tl.float32)

    # Онлайн-softmax: running max m, знаменатель l, числитель acc.
    # Всё считаем в log2-домене: s2 = s * log2(e), тогда exp(s - m) = 2**(s2 - m2)
    m = tl.full((), float("-inf"), dtype=tl.float32)
    l = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((), dtype=tl.float32)

    for start in range(0, T, B1):
        offs = start + tl.arange(0, B1)
        mask = offs < T  # хвост последовательности
        k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        s = tl.where(mask, q * k * LOG2E, float("-inf"))  # замаскированные дают 2**(-inf) = 0
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp2(m - m_new)  # перенормировка старых сумм (на первом тайле 2**(-inf) = 0)
        p = tl.exp2(s - m_new)

        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p * v, axis=0)
        m = m_new

    tl.store(out_ptr + i, (acc / l).to(out_ptr.dtype.element_ty))


def flashatt_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    assert q.is_cuda and k.is_cuda and v.is_cuda, "Тензоры должны быть на GPU (CUDA)."
    assert q.ndim == k.ndim == v.ndim == 1, "q, k, v должны иметь форму (T,)"
    assert q.shape == k.shape == v.shape, "q, k, v должны быть одной длины"

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    T = q.numel()
    out = torch.empty(T, device=q.device, dtype=torch.promote_types(q.dtype, v.dtype))
    if T == 0:
        return out

    # Наибольшая степень двойки меньше T, но не больше 1024
    # (при T <= 1 берём 1)
    B1 = max(1, min(1024, triton.next_power_of_2(T) // 2))
    LOG2E = 1.4426950408889634  # log2(e): exp(x) = exp2(x * log2(e))

    grid = (T,)  # pid0 = индекс запроса
    _flashatt_kernel[grid](q, k, v, out, T, B1=B1, LOG2E=LOG2E)
    return out


def flashatt_torch(q, k, v):
    s = q[:, None] * k[None, :]  # s[i, j] = q[i] * k[j]
    return torch.softmax(s, dim=1) @ v


if __name__ == "__main__":
    for T in [1, 2, 7, 128, 1000, 1025, 10000]:
        q = torch.randn(T, device="cuda")
        k = torch.randn(T, device="cuda")
        v = torch.randn(T, device="cuda")
        out = flashatt_triton(q, k, v)
        ref = flashatt_torch(q, k, v)
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-5), (T, (out - ref).abs().max())
        print(f"OK: T={T}")

    # Стабильность: большие скоры не должны давать inf/nan
    T = 513
    q = torch.randn(T, device="cuda") * 30
    k = torch.randn(T, device="cuda") * 30
    v = torch.randn(T, device="cuda")
    out = flashatt_triton(q, k, v)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, flashatt_torch(q, k, v), rtol=1e-4, atol=1e-5)
    print("OK: stability")
