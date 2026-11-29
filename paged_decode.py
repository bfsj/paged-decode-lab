"""Single-token grouped-query attention over a paged CUDA KV cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attention(Q, K, V, TABLE, LENS, OUT, PART, MAXIMA, SUMS,
               HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
               PAGE: tl.constexpr, TABLE_WIDTH: tl.constexpr, SCALE: tl.constexpr,
               SPLITS: tl.constexpr, SPAN: tl.constexpr, TILE: tl.constexpr,
               DIRECT: tl.constexpr):
    row, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    dims = tl.arange(0, D)
    q_offset = (row * HEADS + head) * D
    query = tl.load(Q + q_offset + dims).to(tl.float32)
    length = tl.load(LENS + row)
    first = split * SPAN
    stop = tl.minimum(length, first + SPAN)
    maximum = -float("inf")
    total = 0.
    acc = tl.full((D,), 0., tl.float32)
    for start in range(first, stop, TILE):
        token = start + tl.arange(0, TILE)
        # TILE divides PAGE and each split starts on a tile boundary.
        physical = tl.load(TABLE + row * TABLE_WIDTH + start // PAGE).to(tl.int64)
        slot = physical * PAGE + token % PAGE
        kv_head = head // (HEADS // KV_HEADS)
        offset = (slot[:, None] * KV_HEADS + kv_head) * D + dims[None, :]
        valid = token < stop
        keys = tl.load(K + offset, mask=valid[:, None], other=0.).to(tl.float32)
        scores = tl.where(valid, tl.sum(keys * query[None, :], axis=1) * SCALE, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=0))
        weights = tl.exp(scores - next_max)
        old_weight = tl.exp(maximum - next_max)
        vals = tl.load(V + offset, mask=valid[:, None], other=0.).to(tl.float32)
        acc = acc * old_weight + tl.sum(weights[:, None] * vals, axis=0)
        total = total * old_weight + tl.sum(weights, axis=0)
        maximum = next_max
    if DIRECT:
        tl.store(OUT + q_offset + dims, acc / total)
    else:
        loc = (row * HEADS + head) * SPLITS + split
        tl.store(PART + loc * D + dims, acc)
        tl.store(MAXIMA + loc, maximum)
        tl.store(SUMS + loc, total)


@triton.jit
def _merge(PART, MAXIMA, SUMS, OUT, SPLITS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr):
    head = tl.program_id(0)
    split = tl.arange(0, NS)
    dim = tl.arange(0, D)
    ptr = head * SPLITS + split
    m = tl.load(MAXIMA + ptr, mask=split < SPLITS, other=-float("inf"))
    l = tl.load(SUMS + ptr, mask=split < SPLITS, other=0.)
    weights = tl.exp(m - tl.max(m, axis=0))
    acc = tl.load(PART + ptr[:, None] * D + dim[None, :], mask=split[:, None] < SPLITS, other=0.)
    out = tl.sum(acc * weights[:, None], axis=0) / tl.sum(l * weights, axis=0)
    tl.store(OUT + head * D + dim, out)


def paged_decode(q, k, v, table, lengths, *, split=True, scale=None):
    """q [B,H,D], contiguous K/V [pages,P,KVH,D], int32 table and positive lengths.

    Callers own the page table. Only pages up to each valid length are read.
    The caller must validate lengths and page ownership before dispatch; reading
    a GPU tensor back in this hot path would synchronize every layer.
    """
    if q.ndim != 3 or k.ndim != 4 or k.shape != v.shape or table.ndim != 2:
        raise ValueError("expected Q[B,H,D], K/V[N,P,G,D] and table[B,T]")
    batch, heads, dim = q.shape
    _, page, kv_heads, kv_dim = k.shape
    width = table.shape[1]
    if (not batch or not width or dim != kv_dim or dim not in (32, 64, 128, 256)
            or not kv_heads or heads % kv_heads or page % 32 or not page
            or table.shape[0] != batch or lengths.shape != (batch,)):
        raise ValueError("unsupported attention dimensions")
    if (q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype
            or table.dtype != torch.int32 or lengths.dtype != torch.int32):
        raise ValueError("use FP16/BF16 Q/K/V and int32 indices")
    if not q.is_cuda or any(t.device != q.device or not t.is_contiguous() for t in (q,k,v,table,lengths)):
        raise ValueError("all inputs must be contiguous on the same CUDA device")
    max_context = width * page
    span = 128 if split else max_context
    splits = triton.cdiv(max_context, span)
    out = torch.empty_like(q)
    if splits == 1:
        part = maxima = sums = out
    else:
        maxima = torch.empty((batch, heads, splits), device=q.device, dtype=torch.float32)
        sums = torch.empty_like(maxima)
        part = torch.empty((*maxima.shape, dim), device=q.device, dtype=torch.float32)
    _attention[(batch, heads, splits)](
        q, k, v, table, lengths, out, part, maxima, sums,
        heads, kv_heads, dim, page, width, dim**-0.5 if scale is None else scale,
        splits, span, 32, splits == 1, num_warps=4)
    if splits > 1:
        _merge[(batch * heads,)](part, maxima, sums, out, splits, triton.next_power_of_2(splits), dim)
    return out
