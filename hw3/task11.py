import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_stages=1),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_global(x_ptr, absmax_inv_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Линейный проход: каждая программа обрабатывает свой кусок длины BLOCK_SIZE
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements  # хвост массива

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    absmax_inv = tl.load(absmax_inv_ptr).to(tl.float32)  # общий скаляр для всего тензора

    # rint — округление к ближайшему (половины к чётному), как torch.round
    q = libdevice.rint(127.0 * (x * absmax_inv))
    tl.store(output_ptr + offs, q.to(tl.int8), mask=mask)


def quantize_global(x: torch.Tensor):
    assert x.is_cuda, "x должен лежать на GPU (CUDA)."
    assert x.dtype in (torch.float16, torch.float32), "Поддерживаются только float16 и float32."
    assert x.numel() > 0, "Пустой тензор квантизовать нельзя."

    x = x.contiguous()  # ядро идёт по памяти линейно
    absmax = x.abs().max().unsqueeze(0)  # shape (1,), dtype == x.dtype
    # обратное значение считаем в fp32 (в fp16 1/absmax теряет точность);
    # при absmax == 0 весь тензор нулевой -> берём inv = 0, чтобы не получить nan
    absmax_f32 = absmax.float()
    absmax_inv = torch.where(absmax_f32 > 0, 1.0 / absmax_f32, torch.zeros_like(absmax_f32))

    n_elements = x.numel()
    output = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _quantize_global[grid](x, absmax_inv, output, n_elements)
    return output, absmax


def quantize_global_torch(x: torch.Tensor):
    absmax = x.abs().max().unsqueeze(0)
    q = torch.round(127.0 * (x.float() / absmax.float())).to(torch.int8)
    return q, absmax


if __name__ == "__main__":
    for dtype in (torch.float32, torch.float16):
        for shape in [(1,), (7,), (1024,), (2049,), (33, 517), (4, 128, 1000)]:
            x = torch.randn(shape, device="cuda", dtype=dtype) * 5
            q, absmax = quantize_global(x)
            q_ref, absmax_ref = quantize_global_torch(x)

            assert q.dtype == torch.int8 and q.shape == x.shape
            assert absmax.shape == (1,) and absmax.dtype == x.dtype
            assert torch.equal(absmax, absmax_ref)
            # допускаем расхождение на 1 из-за порядка операций x * inv vs x / absmax
            assert (q.int() - q_ref.int()).abs().max() <= 1, (dtype, shape)
            assert q.abs().max() == 127  # элемент с |x| == absmax уходит в ±127
            print(f"OK: dtype={dtype}, shape={shape}")

    # нулевой тензор
    q, absmax = quantize_global(torch.zeros(100, device="cuda"))
    assert (q == 0).all() and absmax.item() == 0
    print("OK: zeros")
