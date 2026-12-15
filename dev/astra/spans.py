#!/usr/bin/env python3
"""Measure elapsed time between AF3 trunk milestones in a CUPTI trace."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean


def spans(trace):
    # A graph replay shares one launch correlation ID. Callbacks can drain
    # buffers out of order, so use GPU time for both graph and kernel order.
    launches = defaultdict(list)
    markers = ("goutTrans90K", "tin90K", "toutgTin90K", "toutGin90K", "flash90K", "goutgGin90K")
    for line in trace:
        start, end, _, launch, _, _, kernel = line.split()
        if launch == "0":
            continue
        for marker in markers:
            if marker in kernel:
                launches[launch].append((int(start), int(end), marker))
                break
    graphs = sorted(sorted(group) for group in launches.values()
                    if sum(k == "goutTrans90K" for _, _, k in group) > 1)
    # Two calls (one warmup), 11 passes each. Only the final nine passes
    # per call are replayed. Each contains 4 MSA and 48 pairformer blocks.
    if len(graphs) < 18 or len(graphs) % 9:
        raise ValueError(f"expected warmup and timed call with 9 replays each, got {len(graphs)} replays")
    rows = []
    for group in graphs[-9:]:
        ends = [i for i, (_, _, k) in enumerate(group) if k == "goutTrans90K"]
        if len(ends) != 52:
            raise ValueError(f"expected 52 transitions per replay, got {len(ends)}")
        for lo, hi in zip(ends[4:-1], ends[5:]):
            block = group[lo+1:hi]
            names = [k for _, _, k in block]
            if (names[:2] not in (["tin90K", "tin90K"], ["tin90K", "toutgTin90K"]) or
                    names[2:] != ["toutGin90K", "flash90K", "goutgGin90K", "flash90K"]):
                raise ValueError(f"unexpected AF3 block markers {names}")
            times = [group[lo][1], block[0][0], *(end for _, end, _ in block[2:]), group[hi][1]]
            rows.append([times[-1] - times[0]] + [b - a for a, b in zip(times, times[1:])])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print("trace intervals total_us gap triangle row bridge col transition")
    for path in args.traces:
        try:
            with path.open() as trace:
                rows = spans(trace)
        except (OSError, ValueError) as err:
            parser.error(f"{path}: {err}")
        print(path, len(rows), *(f"{mean(col)/1000:.1f}" for col in zip(*rows)))


if __name__ == "__main__":
    main()
