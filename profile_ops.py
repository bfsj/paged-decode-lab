"""Capture eager kernel execution for each attention path in a separate CUPTI trace."""

from pathlib import Path

import torch

from benchmark import make_case, paths


@torch.inference_mode()
def main():
    ops = paths(make_case([1024, 987, 950, 913], torch.bfloat16, 1045))
    for name, run in ops.items():
        for _ in range(8):
            run()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as capture:
            with torch.profiler.record_function(name):
                for _ in range(24):
                    run()
                torch.cuda.synchronize()
        capture.export_chrome_trace(str(Path(f"trace-{name}.json.gz")))


if __name__ == "__main__":
    main()
