"""Read one immutable prefix for one or four beams, with an identical suffix path."""
import torch
import triton
import triton.language as tl
from paged_decode import _merge


@triton.jit
def _segments(Q, PK, PV, SK, SV, PART, MAXIMA, SUMS, SCALE: tl.constexpr,
              WIDTH: tl.constexpr, HEADS: tl.constexpr, KV: tl.constexpr,
              D: tl.constexpr, LP: tl.constexpr, LS: tl.constexpr,
              Q_STRIDE: tl.constexpr, S_STRIDE: tl.constexpr,
              PACK: tl.constexpr, PREFIX_SPLITS: tl.constexpr, SPLITS: tl.constexpr,
              SPAN: tl.constexpr, TILE: tl.constexpr):
    job, kv = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, 16)
    d = tl.arange(0, D)
    prefix_jobs = (WIDTH // PACK) * PREFIX_SPLITS
    if job < prefix_jobs:
        beam = job // PREFIX_SPLITS * PACK + rows // 4
        active = rows < PACK * 4
        split = job % PREFIX_SPLITS
        start = split * SPAN
        end = tl.minimum(start + SPAN, LP)
        key, value = PK, PV
    else:
        suffix_job = job - prefix_jobs
        suffix_beam = suffix_job // (SPLITS - PREFIX_SPLITS)
        beam = suffix_beam + tl.zeros((16,), tl.int32)
        active = rows < 4
        suffix_split = suffix_job % (SPLITS - PREFIX_SPLITS)
        split = PREFIX_SPLITS + suffix_split
        start = suffix_split * SPAN
        end = tl.minimum(start + SPAN, LS)
        key, value = SK + suffix_beam * S_STRIDE, SV + suffix_beam * S_STRIDE
    head = kv * 4 + rows % 4
    q = tl.load(Q + (beam * Q_STRIDE + head * D)[:, None] + d[None, :],
                mask=active[:, None], other=0.)
    m = tl.full((16,), -float("inf"), tl.float32)
    norm = tl.full((16,), 0., tl.float32)
    acc = tl.full((16, D), 0., tl.float32)
    for block in range(start, end, TILE):
        t = block + tl.arange(0, TILE)
        loc = ((t * KV + kv) * D)[:, None] + d[None, :]
        k = tl.load(key + loc, mask=t[:, None] < end, other=0.)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        scores = tl.where(t[None, :] < end, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        p = tl.exp(scores - new_m[:, None])
        alpha = tl.exp(m - new_m)
        v = tl.load(value + loc, mask=t[:, None] < end, other=0.)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        norm = norm * alpha + tl.sum(p, 1)
        m = new_m
    target = (beam * HEADS + head) * SPLITS + split
    tl.store(PART + target[:, None] * D + d[None, :], acc, mask=active[:, None])
    tl.store(MAXIMA + target, m, mask=active)
    tl.store(SUMS + target, norm, mask=active)


def beam_dot(q, pk, pv, sk, sv, used, pack, scale):
    width, heads, dim = q.shape
    rows, prefix, kv, _ = pk.shape
    assert rows == 1 and dim == 128 and heads == 4 * kv and width % pack == 0
    assert 0 < used <= sk.size(1) and q.stride()[1:] == (dim, 1)
    assert all(t.stride()[1:] == (kv*dim, dim, 1) for t in (pk, pv, sk, sv))
    ps = triton.cdiv(prefix, 128)
    ss = triton.cdiv(used, 128)
    splits = ps + ss
    shape = (width, heads, splits)
    m = torch.empty(shape, device=q.device, dtype=torch.float32)
    norm = torch.empty_like(m)
    part = torch.empty((*shape, dim), device=q.device, dtype=torch.float32)
    out = torch.empty((width, heads, dim), device=q.device, dtype=q.dtype)
    _segments[(width // pack * ps + width * ss, kv)](
        q, pk, pv, sk, sv, part, m, norm, scale, width, heads, kv, dim, prefix,
        used, q.stride(0), sk.stride(0), pack, ps, splits, 128, 32, num_warps=4)
    _merge[(width * heads,)](part, m, norm, out, splits, triton.next_power_of_2(splits), dim)
    return out
