import torch, math
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({}, num_stages=1, num_warps=8),
        triton.Config({}, num_stages=2, num_warps=8),
        triton.Config({}, num_stages=4, num_warps=8),
        triton.Config({}, num_stages=1, num_warps=4),
        triton.Config({}, num_stages=2, num_warps=4),
        triton.Config({}, num_stages=4, num_warps=4),
        triton.Config({}, num_stages=1),
        triton.Config({}, num_stages=2),
        triton.Config({}, num_stages=4),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_rowwise(x_ptr, output_ptr, output_maxs, n_elements,
                      BLOCK_SIZE: tl.constexpr, P2: tl.constexpr):
    # Одна программа = одна строка; BLOCK_SIZE = N_COLS, P2 = next_pow2(N_COLS)
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    arange = tl.arange(0, P2)
    offsets = block_start + arange
    row_mask = arange < BLOCK_SIZE  # маскируем хвост P2 - N_COLS

    x = tl.load(x_ptr + offsets, mask=row_mask, other=0.0).to(tl.float32)

    # a_r = max |x| по строке; хвост загружен нулями и на максимум не влияет
    abs_x = tl.abs(x)
    max_val = tl.max(tl.where(row_mask, abs_x, 0.0), axis=0)

    # Q = round(127 * x / a_r); div_rn — IEEE-деление, как в torch.
    # Нулевая строка (a_r == 0) даёт 0 вместо nan; сам a_r не клампим.
    scaled = tl.div_rn(127.0 * x, tl.where(max_val > 0, max_val, 1.0))
    q = libdevice.rint(scaled)  # округление к ближайшему (половины к чётному)

    tl.store(output_ptr + offsets, q.to(tl.int8), mask=row_mask)
    tl.store(output_maxs + pid, max_val.to(output_maxs.dtype.element_ty))


def quantize_rowwise(x: torch.Tensor):
    assert x.is_cuda, "x должен лежать на GPU (CUDA)."
    assert x.ndim == 2, "x должен иметь форму (N_ROWS, N_COLS)"
    assert x.dtype in (torch.float16, torch.float32), "Поддерживаются только float16 и float32."

    x = x.contiguous()  # ядро считает, что шаг между строками равен N_COLS
    n_rows, n_cols = x.shape
    output = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    output_maxs = torch.empty(n_rows, device=x.device, dtype=torch.float16)
    if n_rows == 0 or n_cols == 0:
        return output, output_maxs.zero_()

    P2 = int(2 ** math.ceil(math.log2(n_cols)))  # ширина строки до степени двойки
    n_elements = x.numel()
    grid = (n_rows,)
    _quantize_rowwise[grid](x, output, output_maxs, n_elements, BLOCK_SIZE=n_cols, P2=P2)
    return output, output_maxs


def quantize_rowwise_torch(x: torch.Tensor):
    a = x.float().abs().amax(dim=1, keepdim=True)
    q = torch.round(127.0 * x.float() / a).to(torch.int8)
    return q, a.squeeze(1).half()


if __name__ == "__main__":
    for dtype in (torch.float32, torch.float16):
        for shape in [(1, 1), (3, 7), (16, 128), (33, 517), (128, 1000), (64, 4096)]:
            x = torch.randn(shape, device="cuda", dtype=dtype) * 5
            q, absmaxs = quantize_rowwise(x)
            q_ref, absmaxs_ref = quantize_rowwise_torch(x)

            assert q.dtype == torch.int8 and q.shape == x.shape
            assert absmaxs.dtype == torch.float16 and absmaxs.shape == (shape[0],)
            assert torch.equal(absmaxs, absmaxs_ref), (dtype, shape)
            assert torch.equal(q, q_ref), (dtype, shape, (q.int() - q_ref.int()).abs().max())
            assert (q.abs().amax(dim=1) == 127).all()  # в каждой строке есть ±127
            print(f"OK: dtype={dtype}, shape={shape}")

    # строка из нулей
    x = torch.randn(4, 100, device="cuda")
    x[2] = 0
    q, absmaxs = quantize_rowwise(x)
    assert (q[2] == 0).all() and absmaxs[2] == 0
    print("OK: zero row")
