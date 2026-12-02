"""Use the lab GPU monitor and verify profiler children in their own process groups."""

from pathlib import Path
import gpu_watch


sample_group = gpu_watch.sample


def process_ancestry(pid):
    ancestors = []
    while pid > 1 and pid not in ancestors:
        ancestors.append(pid)
        try:
            # comm can contain spaces/parentheses, parent PID follows the state.
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return ancestors


def sample_tree(device, child):
    row = sample_group(device,child)
    for process in row["processes"]:
        if child is not None and not process["ours"]:
            parents = process_ancestry(int(process["pid"]))
            process["ancestry"] = parents
            process["ours"] = child.pid in parents
    row["external"] = any(not p["ours"] for p in row["processes"])
    return row


if __name__ == "__main__":
    gpu_watch.sample = sample_tree
    gpu_watch.main()
