import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32},  num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 64,  "BLOCK_K": 128}, num_warps=4, num_stages=4),
    ],
    key=["B", "IN", "OUT"],
)
@triton.jit
def _backward_dx_fused_kernel(dy_ptr, wq_ptr, w_scale_ptr, dx_ptr,
                              B, IN, OUT,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr,
                              PER_CHANNEL: tl.constexpr):
    # dX[B, IN] = dY[B, OUT] @ W_deq[IN, OUT]^T  =>  M = B, N = IN, K = OUT
    pid_m = tl.program_id(0)  # блок строк dX (ось B)
    pid_n = tl.program_id(1)  # блок столбцов dX (ось IN)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < B
    mask_n = offs_n < IN

    # dY[b, k] = b*OUT + k; тайл W^T[k, i] = W[i, k] = i*OUT + k (транспонируем индексами)
    dy_ptrs = dy_ptr + offs_m[:, None] * OUT + offs_k[None, :]
    w_ptrs = wq_ptr + offs_n[None, :] * OUT + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, OUT, BLOCK_K):
        k = k0 + offs_k
        mask_k = k < OUT  # хвост по K (= OUT): нули не меняют сумму
        dy = tl.load(dy_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0)
        if PER_CHANNEL:
            # s_w[o] идёт по оси суммирования K, поэтому вынести его за цикл нельзя:
            # масштабируем загруженный тайл весов (каждый элемент — ровно один раз).
            # Считаем в fp32: в fp16 произведение W_q * s_w может уйти в субнормали.
            s_w = tl.load(w_scale_ptr + k, mask=mask_k, other=0.0).to(tl.float32)
            w_deq = w.to(tl.float32) * s_w[:, None]
            # tf32x3: три tf32-умножения дают точность ~fp32 на тензорных ядрах
            acc = tl.dot(dy.to(tl.float32), w_deq, acc, input_precision="tf32x3")
        else:
            # int8 точно представим в fp16 -> произведения точные, аккумулятор fp32
            acc = tl.dot(dy, w.to(tl.float16), acc, out_dtype=tl.float32)
        dy_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if not PER_CHANNEL:
        # per-tensor: скалярный масштаб выносится из суммы и применяется один раз
        acc = acc * tl.load(w_scale_ptr).to(tl.float32)

    dx_ptrs = dx_ptr + offs_m[:, None] * IN + offs_n[None, :]
    tl.store(dx_ptrs, acc.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])


def backward_dx_int8_fused(dy: torch.Tensor,
                           w_q: torch.Tensor,
                           w_scale: torch.Tensor,
                           *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть dX = dY @ (dequant(W_q))^T, dtype fp16, shape (B, IN)."""
    assert dy.is_cuda and w_q.is_cuda, "Тензоры должны быть на GPU (CUDA)."
    assert dy.dtype == torch.float16, "dY должен быть fp16"
    assert w_q.dtype == torch.int8, "W_q должен быть int8"
    assert dy.ndim == 2 and w_q.ndim == 2, "dY: (B, OUT), W_q: (IN, OUT)"
    B, OUT = dy.shape
    IN, OUT_w = w_q.shape
    assert OUT == OUT_w, "Несовпадение размерности OUT"

    device = dy.device
    dy = dy.contiguous()
    w_q = w_q.contiguous()
    w_scale = torch.as_tensor(w_scale, dtype=torch.float32, device=device).reshape(-1).contiguous()
    if per_channel:
        assert w_scale.numel() == OUT, "При per_channel s_w должен иметь форму (OUT,)"
    else:
        assert w_scale.numel() == 1, "При per-tensor s_w должен быть скаляром"

    dx = torch.empty((B, IN), device=device, dtype=torch.float16)
    if B == 0 or IN == 0:
        return dx
    if OUT == 0:
        return dx.zero_()

    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]), triton.cdiv(IN, meta["BLOCK_N"]))
    _backward_dx_fused_kernel[grid](dy, w_q, w_scale, dx, B, IN, OUT, PER_CHANNEL=per_channel)
    return dx


def backward_dx_torch(dy, w_q, w_scale):
    w_deq = w_q.double() * torch.as_tensor(w_scale, device=w_q.device).double().reshape(-1)
    return (dy.double() @ w_deq.t()).half()


if __name__ == "__main__":
    torch.manual_seed(0)
    shapes = [(1, 1, 1), (7, 13, 5), (64, 64, 64), (100, 300, 70), (257, 513, 1000), (512, 1024, 4096)]
    for B, IN, OUT in shapes:
        dy = torch.randn(B, OUT, device="cuda", dtype=torch.float16)
        w_q = torch.randint(-127, 128, (IN, OUT), device="cuda", dtype=torch.int8)
        s_w_ch = torch.rand(OUT, device="cuda") * 1e-2 + 1e-6  # есть и очень мелкие масштабы
        s_w_t = torch.tensor(5e-3, device="cuda")

        for per_channel, s_w in [(True, s_w_ch), (False, s_w_t)]:
            dx = backward_dx_int8_fused(dy, w_q, s_w, per_channel=per_channel)
            ref = backward_dx_torch(dy, w_q, s_w)
            assert dx.dtype == torch.float16 and dx.shape == (B, IN)
            # относительная ошибка по норме (в основном округление выхода до fp16)
            rel = ((dx.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
            assert rel < 2e-3, (B, IN, OUT, per_channel, rel)
            print(f"OK: B={B}, IN={IN}, OUT={OUT}, per_channel={per_channel}, rel_err={rel:.2e}")
