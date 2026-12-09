"""Single-step beam attention with an immutable prefix and beam-private suffix."""

import torch
import triton
import triton.language as tl

from paged_decode import _merge


@triton.jit
def _beam_attention(Q, PK, PV, SK, SV, OUT, PART, MAXIMA, SUMS,
                    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
                    LP: tl.constexpr, LS: tl.constexpr, PREFIX_SPLITS: tl.constexpr,
                    SPLITS: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr,
                    Q_ROW: tl.constexpr, PREFIX_ROW: tl.constexpr, SUFFIX_ROW: tl.constexpr,
                    SPAN: tl.constexpr, TILE: tl.constexpr):
    beam, head_group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    dims = tl.arange(0, D)
    heads = head_group * GROUP + tl.arange(0, GROUP)
    queries = tl.load(Q + beam * Q_ROW + heads[:, None] * D + dims[None, :]).to(tl.float32)
    kv_head = head_group // ((HEADS // KV_HEADS) // GROUP)
    # Each split lies wholly in one segment. A zero row stride addresses the
    # one shared prompt; the same kernel handles physically distinct copies.
    if split < PREFIX_SPLITS:
        k_base = PK + beam.to(tl.int64) * PREFIX_ROW
        v_base = PV + beam.to(tl.int64) * PREFIX_ROW
        begin = split * SPAN
        end = tl.minimum(begin + SPAN, LP)
    else:
        k_base = SK + beam.to(tl.int64) * SUFFIX_ROW
        v_base = SV + beam.to(tl.int64) * SUFFIX_ROW
        begin = (split - PREFIX_SPLITS) * SPAN
        end = tl.minimum(begin + SPAN, LS)

    maxima = tl.full((GROUP,), -float("inf"), tl.float32)
    sums = tl.full((GROUP,), 0., tl.float32)
    acc = tl.full((GROUP, D), 0., tl.float32)
    for start in range(begin, end, TILE):
        token = start + tl.arange(0, TILE)
        offset = ((token[:, None] * KV_HEADS + kv_head) * D + dims[None, :])
        valid = token < end
        keys = tl.load(k_base + offset, mask=valid[:, None], other=0.).to(tl.float32)
        scores = tl.sum(queries[:, None, :] * keys[None, :, :], axis=2) * SCALE
        scores = tl.where(valid[None, :], scores, -float("inf"))
        new_max = tl.maximum(maxima, tl.max(scores, axis=1))
        weights = tl.exp(scores - new_max[:, None])
        rescale = tl.exp(maxima - new_max)
        values = tl.load(v_base + offset, mask=valid[:, None], other=0.).to(tl.float32)
        acc = acc * rescale[:, None] + tl.sum(weights[:, :, None] * values[None, :, :], axis=1)
        sums = sums * rescale + tl.sum(weights, axis=1)
        maxima = new_max
    if SPLITS == 1:
        out = (beam * HEADS + heads)[:, None] * D + dims[None, :]
        tl.store(OUT + out, acc / sums[:, None])
    else:
        loc = (beam * HEADS + heads) * SPLITS + split
        tl.store(PART + loc[:, None] * D + dims[None, :], acc)
        tl.store(MAXIMA + loc, maxima)
        tl.store(SUMS + loc, sums)


def beam_decode(q, pk, pv, sk, sv, suffix_len, heads_per_program=1, *, scale=None):
    """Attend to prefix [1 or W,Lp,G,D] and suffix [W,capacity,G,D] for q [W,H,D].

    Each beam uses suffix positions [0:suffix_len]. Unused positions may contain
    arbitrary data. For the private arm the caller owns independent copies of
    the prefix at distinct addresses. K and V share strides within each segment.
    Returns a contiguous [W,H,D] tensor. No prefix gather or concat is performed.
    """
    if q.ndim != 3 or pk.ndim != 4 or sk.ndim != 4 or pk.shape != pv.shape or sk.shape != sv.shape:
        raise ValueError("expected q[W,H,D] and matched K/V tensors in each segment")
    width, heads, dim = q.shape
    prefix_rows, prefix_len, kv_heads, kv_dim = pk.shape
    if (min(width, heads, kv_heads) == 0 or dim != kv_dim or dim not in (32, 64, 128, 256)
            or prefix_rows not in (1, width) or sk.shape[0] != width or sk.shape[2:] != pk.shape[2:]):
        raise ValueError("incompatible beam or head dimensions")
    group = heads_per_program
    if group not in (1, 4) or heads % kv_heads or (heads // kv_heads) % group:
        raise ValueError("heads_per_program must be 1 or 4 and divide query heads per KV head")
    if type(suffix_len) is not int or not 0 <= suffix_len <= sk.size(1) or prefix_len + suffix_len == 0:
        raise ValueError("invalid live suffix length or empty attention context")
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16) or any(
            t.dtype != q.dtype or t.device != q.device for t in (pk, pv, sk, sv)):
        raise ValueError("all inputs must share a CUDA device and FP16/BF16 dtype")
    # Permit padded row strides (e.g. slices of the static beam cache), but do
    # not silently treat a broadcasted tensor as the private-prefix arm.
    if (q.stride()[1:] != (dim, 1) or any(t.stride()[1:] != (kv_heads * dim, dim, 1)
            for t in (pk, pv, sk, sv)) or pk.stride() != pv.stride() or sk.stride() != sv.stride()
            or (prefix_rows > 1 and pk.stride(0) < prefix_len * kv_heads * dim)):
        raise ValueError("expected token/head/dim-contiguous KV and physically distinct private prefixes")
    span = 128
    prefix_splits = triton.cdiv(prefix_len, span)
    splits = prefix_splits + triton.cdiv(suffix_len, span)
    out = torch.empty((width, heads, dim), dtype=q.dtype, device=q.device)
    if splits == 1:
        part = maxima = sums = out
    else:
        shape = (width, heads, splits)
        maxima = torch.empty(shape, device=q.device, dtype=torch.float32)
        sums = torch.empty_like(maxima)
        part = torch.empty((*shape, dim), device=q.device, dtype=torch.float32)
    _beam_attention[(width, heads // group, splits)](
        q, pk, pv, sk, sv, out, part, maxima, sums, heads, kv_heads, dim,
        prefix_len, suffix_len, prefix_splits, splits, group,
        dim**-0.5 if scale is None else scale, q.stride(0),
        0 if prefix_rows == 1 else pk.stride(0), sk.stride(0), span, 32, num_warps=4)
    if splits > 1:
        _merge[(width * heads,)](part, maxima, sums, out, splits, triton.next_power_of_2(splits), dim)
    return out
