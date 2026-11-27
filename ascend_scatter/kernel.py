import torch
import triton as tr
import triton.language as tl
from .sorting import sort


@tr.jit
def _scatter_atomic(
    I,
    U,
    Y,
    SIZE: tl.constexpr,
    UC: tl.constexpr,
    DC: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    for step in range(tr.cdiv(SIZE, BLOCK * GRID)):
        i = (tl.program_id(0) + step * GRID) * BLOCK + tl.arange(0, BLOCK)
        index = tl.load(I + i, i < SIZE, 0).to(tl.int64)
        value = tl.load(U + i, i < SIZE, 0).to(Y.dtype.element_ty)
        target = (i // UC).to(tl.int64) * DC + index
        mask = (i < SIZE) & (index >= 0) & (index < DC)
        if MODE == 1:
            tl.atomic_add(Y + target, value, mask, sem="relaxed")
        elif MODE == 2:
            tl.atomic_min(Y + target, value, mask, sem="relaxed")
        elif MODE == 3:
            tl.atomic_max(Y + target, value, mask, sem="relaxed")
        else:
            tl.store(Y + target, value, mask)


@tr.jit
def _scatter_ordered(
    X,
    I,
    P,
    U,
    Y,
    DC: tl.constexpr,
    UC: tl.constexpr,
    MODE: tl.constexpr,
    LOG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), UC, tl.int32)
    for iteration in range(LOG + 1):
        mid = (lo + hi) // 2
        active = (lo < hi) & (col < DC)
        value = tl.load(I + row.to(tl.int64) * UC + mid, active, 0)
        before = value < col
        lo = tl.where(active & before, mid + 1, lo)
        hi = tl.where(active & ~before, mid, hi)
    pos = lo
    result = tl.load(X + row.to(tl.int64) * DC + col, col < DC, 0)
    if result.dtype.is_floating():
        result = result.to(tl.float32)
    # Compute the complete equal-index range before reducing. This avoids
    # a reduction in the loop condition, which crashes this compiler.
    hi = tl.full((BLOCK,), UC, tl.int32)
    upper = pos
    for iteration in range(LOG + 1):
        mid = (upper + hi) // 2
        active = (upper < hi) & (col < DC)
        value = tl.load(I + row.to(tl.int64) * UC + mid, active, 0)
        before = value <= col
        upper = tl.where(active & before, mid + 1, upper)
        hi = tl.where(active & ~before, mid, hi)
    span = tl.max(tl.where(col < DC, upper - pos, 0), 0)
    for step in range(span):
        index_pos = pos + step
        active = (index_pos < upper) & (col < DC)
        index = tl.load(P + row.to(tl.int64) * UC + index_pos, active, 0)
        value = tl.load(U + row.to(tl.int64) * UC + index, active, 1).to(result.dtype)
        if MODE == 4:
            combined = result * value
        elif MODE == 2:
            combined = tl.minimum(result, value)
        elif MODE == 3:
            combined = tl.maximum(result, value)
        else:
            combined = result + value
        result = tl.where(active, combined, result)
    tl.store(Y + row.to(tl.int64) * DC + col, result, col < DC)


def scatter(data, dim, indices, updates, reduce=None):
    axis = dim % data.ndim
    if data.device.type != "npu":
        raise ValueError("Scatter requires NPU inputs")
    if indices.shape != updates.shape:
        raise ValueError("Index and update shapes differ")
    if data.ndim != indices.ndim:
        raise ValueError("Scatter ranks differ")
    for i, size in enumerate(indices.shape):
        if i != axis and size > data.shape[i]:
            raise ValueError("Index extent exceeds data")
    mode = {None: 0, "update": 0, "add": 1, "amin": 2, "amax": 3, "multiply": 4}.get(
        reduce
    )
    if mode is None:
        raise ValueError("Unsupported scatter reduction")
    if indices.numel() == 0:
        return data.clone()
    if mode == 0:
        return torch.scatter(data, axis, indices.long(), updates)
    region = tuple(
        slice(None) if i == axis else slice(0, n) for i, n in enumerate(indices.shape)
    )
    x = data[region].movedim(axis, -1).contiguous()
    ind = indices.movedim(axis, -1).contiguous()
    upd = updates.movedim(axis, -1).contiguous()
    dc = x.shape[-1]
    uc = ind.shape[-1]
    if mode == 4 or data.dtype == torch.int64:
        ordered, permutation = sort(ind)
        result = torch.empty_like(x)
        if result.numel():
            # Bound launch size with row views. A surrounding device loop
            # triggers a compiler crash around the ordered reduction's while.
            rows = x.numel() // dc
            parts = tr.cdiv(dc, 128)
            chunk = max(1, 65535 // parts)
            xx = x.reshape(rows, dc)
            ii = ordered.reshape(rows, uc)
            pp = permutation.reshape(rows, uc)
            uu = upd.reshape(rows, uc)
            yy = result.reshape(rows, dc)
            for start in range(0, rows, chunk):
                stop = min(rows, start + chunk)
                _scatter_ordered[(stop - start, parts)](
                    xx[start:stop],
                    ii[start:stop],
                    pp[start:stop],
                    uu[start:stop],
                    yy[start:stop],
                    dc,
                    uc,
                    mode,
                    uc.bit_length(),
                    128,
                    enable_fp_fusion=False,
                    multibuffer=False,
                )
    else:
        result = x.float().clone() if x.is_floating_point() else x.clone()
        if ind.numel():
            grid = min(4096, tr.cdiv(ind.numel(), 256))
            _scatter_atomic[(grid,)](
                ind, upd, result, ind.numel(), uc, dc, mode, 256, grid
            )
        result = result.to(data.dtype)
    out = data.clone()
    out[region].copy_(result.movedim(-1, axis))
    return out
