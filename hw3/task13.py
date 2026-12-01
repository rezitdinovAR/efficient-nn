import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},  num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 64,  "BLOCK_K": 128}, num_warps=4, num_stages=4),
    ],
    key=["B", "IN", "OUT"],
)
@triton.jit
def _forward_int8_fused_kernel(x_q_ptr, x_scale_ptr,
                               w_q_ptr, w_scale_ptr,
                               b_ptr, y_ptr,
                               B, IN, OUT,
                               BLOCK_M: tl.constexpr,
                               BLOCK_N: tl.constexpr,
                               BLOCK_K: tl.constexpr,
                               PER_CHANNEL: tl.constexpr):
    # 2D-сетка: pid_m — блок строк Y (ось B), pid_n — блок столбцов Y (ось OUT)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < B
    mask_n = offs_n < OUT

    # Все тензоры row-major contiguous: X[b, k] = b*IN + k, W[k, o] = k*OUT + o
    x_ptrs = x_q_ptr + offs_m[:, None] * IN + offs_k[None, :]
    w_ptrs = w_q_ptr + offs_k[:, None] * OUT + offs_n[None, :]

    # 1) int8 * int8 -> накопление в int32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, IN, BLOCK_K):
        mask_k = (k0 + offs_k) < IN  # хвост по K: нули не меняют сумму
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
        w = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0)
        acc = tl.dot(x, w, acc, out_dtype=tl.int32)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * OUT

    # 2) alpha[o] = s_x * s_w[o] (per-channel) или s_x * s_w (per-tensor)
    s_x = tl.load(x_scale_ptr).to(tl.float32)
    if PER_CHANNEL:
        s_w = tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    else:
        s_w = tl.load(w_scale_ptr).to(tl.float32)
    alpha = s_x * s_w

    # 3) деквантизация один раз после K-цикла (+ bias, если передан)
    y = acc.to(tl.float32) * alpha  # alpha: (BLOCK_N,) или скаляр -> broadcast по строкам
    if b_ptr is not None:  # b_ptr=None специализируется Triton'ом как constexpr
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        y += bias[None, :]

    y_ptrs = y_ptr + offs_m[:, None] * OUT + offs_n[None, :]
    tl.store(y_ptrs, y.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])


def matmul_int8_fused(x_q: torch.Tensor,
                      x_scale: torch.Tensor,
                      w_q: torch.Tensor,
                      w_scale: torch.Tensor,
                      bias: torch.Tensor | None = None,
                      *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть Y = dequant(X_q) @ dequant(W_q) + bias, dtype fp16, shape (B, OUT)."""
    assert x_q.is_cuda and w_q.is_cuda, "Тензоры должны быть на GPU (CUDA)."
    assert x_q.dtype == torch.int8 and w_q.dtype == torch.int8, "X_q и W_q должны быть int8"
    assert x_q.ndim == 2 and w_q.ndim == 2, "X_q: (B, IN), W_q: (IN, OUT)"
    B, IN = x_q.shape
    IN_w, OUT = w_q.shape
    assert IN == IN_w, "Несовпадение размерности IN"

    device = x_q.device
    x_q = x_q.contiguous()
    w_q = w_q.contiguous()
    x_scale = torch.as_tensor(x_scale, dtype=torch.float32, device=device).reshape(-1).contiguous()
    w_scale = torch.as_tensor(w_scale, dtype=torch.float32, device=device).reshape(-1).contiguous()
    assert x_scale.numel() == 1, "s_x должен быть скаляром (per-tensor)"
    if per_channel:
        assert w_scale.numel() == OUT, "При per_channel s_w должен иметь форму (OUT,)"
    else:
        assert w_scale.numel() == 1, "При per-tensor s_w должен быть скаляром"
    if bias is not None:
        assert bias.is_cuda and bias.numel() == OUT, "bias должен иметь форму (OUT,)"
        bias = bias.reshape(-1).contiguous()

    y = torch.empty((B, OUT), device=device, dtype=torch.float16)
    if B == 0 or OUT == 0:
        return y

    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]), triton.cdiv(OUT, meta["BLOCK_N"]))
    _forward_int8_fused_kernel[grid](x_q, x_scale, w_q, w_scale, bias, y,
                                     B, IN, OUT, PER_CHANNEL=per_channel)
    return y


def matmul_int8_torch(x_q, x_scale, w_q, w_scale, bias=None):
    # float64 точно представляет int32-суммы, поэтому ACC совпадает с int-матмулом
    acc = (x_q.double() @ w_q.double()).float()
    alpha = (torch.as_tensor(x_scale, device=x_q.device).float()
             * torch.as_tensor(w_scale, device=x_q.device).float()).reshape(-1)
    y = acc * alpha
    if bias is not None:
        y = y + bias.float()
    return y.half()


if __name__ == "__main__":
    torch.manual_seed(0)
    shapes = [(1, 1, 1), (7, 13, 5), (64, 64, 64), (100, 300, 70), (257, 1000, 513), (512, 4096, 1024)]
    for B, IN, OUT in shapes:
        x_q = torch.randint(-128, 128, (B, IN), device="cuda", dtype=torch.int8)
        w_q = torch.randint(-128, 128, (IN, OUT), device="cuda", dtype=torch.int8)
        s_x = torch.tensor(0.02, device="cuda")
        s_w_ch = torch.rand(OUT, device="cuda") * 1e-3 + 1e-4
        s_w_t = torch.tensor(5e-4, device="cuda")
        bias = torch.randn(OUT, device="cuda", dtype=torch.float16)

        for per_channel, s_w in [(True, s_w_ch), (False, s_w_t)]:
            for b in (bias, None):
                y = matmul_int8_fused(x_q, s_x, w_q, s_w, b, per_channel=per_channel)
                ref = matmul_int8_torch(x_q, s_x, w_q, s_w, b)
                assert y.dtype == torch.float16 and y.shape == (B, OUT)
                assert torch.allclose(y.float(), ref.float(), rtol=1e-3, atol=1e-3), \
                    (B, IN, OUT, per_channel, b is None, (y.float() - ref.float()).abs().max())
        print(f"OK: B={B}, IN={IN}, OUT={OUT}")
