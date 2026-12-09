"""GPU correctness checks for beam prefix storage and query-head grouping."""

import argparse
import json
from pathlib import Path


def reference(q, pk, pv, sk, sv, live, scale):
    import torch

    beams, heads, dim = q.shape
    kv_heads = pk.size(2)
    # Independent dense calculation: concatenate only valid tokens, repeat K/V
    # heads explicitly, materialize scores and softmax once over the full context.
    key = torch.cat((pk.expand(beams, -1, -1, -1), sk[:, :live]), dim=1)
    val = torch.cat((pv.expand(beams, -1, -1, -1), sv[:, :live]), dim=1)
    key = key.double().repeat_interleave(heads // kv_heads, dim=2)
    val = val.double().repeat_interleave(heads // kv_heads, dim=2)
    logits = torch.einsum("bhd,bthd->bht", q.double(), key)
    weights = (logits * (dim ** -.5 if scale is None else scale)).softmax(dim=-1)
    return torch.einsum("bht,bthd->bhd", weights, val)


def check_case(dtype, width, prefix, cap, live, scale, seed, private_distinct=False):
    import torch
    from beam_attention import beam_decode

    generator = torch.Generator(device="cuda").manual_seed(seed)
    def noise(shape):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    h, g, d = 32, 8, 128
    # The extra query head tests a legitimate noncontiguous outer row stride.
    q = noise((width, h+1, d))[:, :h, :]
    pr = width if private_distinct else 1
    pk, pv = noise((pr, prefix, g, d)), noise((pr, prefix, g, d))
    sk, sv = noise((width, cap, g, d)), noise((width, cap, g, d))
    ref = reference(q, pk, pv, sk, sv, live, scale)
    atol, rtol = (.002, .003) if dtype == torch.float16 else (.012, .015)
    records, shared = [], {}
    for layout in (("private_distinct",) if private_distinct else ("shared", "private_copy")):
        k, v = ((x.repeat(width, 1, 1, 1) for x in (pk, pv)) if layout == "private_copy" else (pk, pv))
        for group in (1, 4):
            normal = beam_decode(q, k, v, sk, sv, live, group, scale=scale)
            poisoned_k, poisoned_v = sk.clone(), sv.clone()
            poisoned_k[:, live:].fill_(float("nan"))
            poisoned_v[:, live:].fill_(float("nan"))
            rerun = beam_decode(q, k, v, poisoned_k, poisoned_v, live, group, scale=scale)
            if layout == "shared":
                shared[group] = normal
            layout_equal = torch.equal(shared[group], normal) if layout == "private_copy" else None
            poison_equal = torch.equal(normal, rerun)
            passed = torch.allclose(normal.double(), ref, atol=atol, rtol=rtol)
            error = (normal.double() - ref).abs()
            record = dict(dtype=str(dtype), width=width, prefix=prefix, capacity=cap,
                          suffix_len=live, heads_per_program=group, layout=layout, scale=scale,
                          atol=atol, rtol=rtol, fp64_max_abs=error.max().item(),
                          fp64_rms=error.square().mean().sqrt().item(), fp64_passed=passed,
                          unused_suffix_equal=poison_equal, exact_vs_shared=layout_equal)
            records.append(record)
            if not (passed and poison_equal) or layout_equal is False:
                raise AssertionError(record)
    return records


def check_invalid():
    import torch
    from beam_attention import beam_decode

    q = torch.zeros((4, 32, 128), device="cuda", dtype=torch.bfloat16)
    prefix = torch.zeros((1, 32, 8, 128), device="cuda", dtype=q.dtype)
    suffix = torch.zeros((4, 1, 8, 128), device="cuda", dtype=q.dtype)
    fake_private = prefix.expand(4, -1, -1, -1)
    cases = dict(oversized=(q, prefix, prefix, suffix, suffix, 2),
                 negative=(q, prefix, prefix, suffix, suffix, -1),
                 broadcast_private=(q, fake_private, fake_private, suffix, suffix, 1),
                 invalid_group=(q, prefix, prefix, suffix, suffix, 1, 2),
                 crossed_kv_heads=(q[:, :16], prefix, prefix, suffix, suffix, 1, 4),
                 empty=(q, prefix[:, :0], prefix[:, :0], suffix, suffix, 0))
    rejected = []
    for name, args in cases.items():
        try:
            beam_decode(*args)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError(f"invalid case accepted: {name}")
    return rejected


def main():
    import torch
    import triton

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("correctness.json"))
    args = parser.parse_args()
    records = []
    # At/around 32-token tiles and 128-token splits, plus real long prefixes;
    # with duplicate beam parents the suffix rows may still contain distinct KV.
    cases = [(4, 1, 8, 0, None), (4, 31, 7, 1, None), (3, 32, 9, 4, .035),
             (4, 127, 8, 2, None), (4, 128, 8, 4, None), (4, 129, 0, 0, None),
             (3, 255, 135, 129, None), (4, 0, 132, 131, 0.),
             (8, 1024, 8, 4, None), (4, 2049, 8, 3, None)]
    with torch.inference_mode():
        for dtype in (torch.bfloat16, torch.float16):
            for i, case in enumerate(cases):
                records.extend(check_case(dtype, *case, seed=71+i))
            records.extend(check_case(dtype, 4, 257, 8, 3, None, seed=172, private_distinct=True))
        rejected = check_invalid()
    data = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                cases=records, invalid_rejected=rejected)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"{len(records)} FP64 checks and poisoned-suffix comparisons; "
          f"{sum(r['exact_vs_shared'] is True for r in records)} bit-exact layout comparisons; "
          f"{len(rejected)} invalid inputs rejected")


if __name__ == "__main__":
    main()
