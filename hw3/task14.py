import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "GROUP_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "GROUP_M": 8}, num_warps=2, num_stages=4),
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 128, "GROUP_M": 4}, num_warps=4, num_stages=3),
    ],
    key=["M", "N"],
)
@triton.jit
def _quantize_global_transpose(A, absmax_inv_ptr, B,
                              stride_am, stride_an,
                              stride_bn, stride_bm,
                              M, N,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              GROUP_M: tl.constexpr):
    # Сгруппированный порядок обхода тайлов (как в matmul-туториале Triton):
    # GROUP_M подряд идущих блоков по M обходят один и тот же столбец блоков по N,
    # что улучшает локальность в L2.
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)  # маска по обоим краям

    # Читаем тайл X[rm, rn] с произвольными страйдами
    a_ptrs = A + rm[:, None] * stride_am + rn[None, :] * stride_an
    a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)

    absmax_inv = tl.load(absmax_inv_ptr).to(tl.float32)  # 1 / denom
    q = libdevice.rint(127.0 * (a * absmax_inv))  # к ближайшему, половины к чётному

    # Пишем в B[rn, rm] = Q[rm, rn]^T: меняем местами индексы, а не данные
    b_ptrs = B + rn[None, :] * stride_bn + rm[:, None] * stride_bm
    tl.store(b_ptrs, q.to(tl.int8), mask=mask)


def quantize_global_transpose(x: torch.Tensor):
    """Return (q_T:int8[N,M], absmax:fp32[1])."""
    assert x.is_cuda, "x должен лежать на GPU (CUDA)."
    assert x.ndim == 2, "x должен иметь форму (M, N)"
    assert x.dtype in (torch.float16, torch.float32), "Поддерживаются только float16 и float32."
    assert x.numel() > 0, "Пустой тензор квантизовать нельзя."

    # У входа должно быть хотя бы одно unit-stride измерение, иначе делаем копию
    if x.stride(0) != 1 and x.stride(1) != 1:
        x = x.contiguous()

    M, N = x.shape
    absmax = x.abs().max().float().unsqueeze(0)  # fp32[1], без клэмпа
    denom = torch.clamp(absmax, min=127 * 1e-8)  # только для защиты от деления на 0
    absmax_inv = 1.0 / denom

    out = torch.empty((N, M), device=x.device, dtype=torch.int8)  # row-major: stride (M, 1)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _quantize_global_transpose[grid](x, absmax_inv, out,
                                     x.stride(0), x.stride(1),
                                     out.stride(0), out.stride(1),
                                     M, N)
    return out, absmax


def quantize_global_transpose_torch(x: torch.Tensor):
    absmax = x.abs().max().float().unsqueeze(0)
    denom = torch.clamp(absmax, min=127 * 1e-8)
    q = torch.round(127.0 * x.float() / denom).to(torch.int8)
    return q.t().contiguous(), absmax


if __name__ == "__main__":
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        for M, N in [(1, 1), (3, 7), (64, 64), (100, 300), (257, 1000), (2048, 1536)]:
            inputs = {
                "contig": torch.randn(M, N, device="cuda", dtype=dtype) * 5,
                # тот же (M, N), но column-major: stride (1, M)
                "col-major": (torch.randn(N, M, device="cuda", dtype=dtype) * 5).t(),
            }
            for name, x in inputs.items():
                q, absmax = quantize_global_transpose(x)
                q_ref, absmax_ref = quantize_global_transpose_torch(x)

                assert q.dtype == torch.int8 and q.shape == (N, M)
                assert absmax.dtype == torch.float32 and absmax.shape == (1,)
                assert torch.equal(absmax, absmax_ref)
                # допускаем расхождение на 1 из-за x * (1/denom) vs x / denom
                diff = (q.int() - q_ref.int()).abs().max().item()
                assert diff <= 1, (dtype, M, N, name, diff)
                assert q.abs().max() == 127
            print(f"OK: dtype={dtype}, M={M}, N={N}")

    # нулевой тензор: absmax = 0 (без клэмпа), Q = 0
    q, absmax = quantize_global_transpose(torch.zeros(5, 9, device="cuda"))
    assert q.shape == (9, 5) and (q == 0).all() and absmax.item() == 0
    print("OK: zeros")
