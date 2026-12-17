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
    markers = ("goutTrans90K", "tin90K", "toutgTin90K", "toutGin90K", "flash90K",
               "goutgGin90K", "gin90K", "goutg90K")
    # Peer branches use separate symbols for the streamed grids and
    # three-warpgroup transitions. They delimit the same intervals.
    aliases = {"streamRows8_4x2K": "flash90K", "streamRows16_4x2K": "flash90K",
               "goutTrans3K": "goutTrans90K", "goutTrans3F16K": "goutTrans90K"}
    markers += tuple(aliases)
    for line in trace:
        start, end, _, launch, _, _, kernel = line.split()
        if launch == "0":
            continue
        for marker in markers:
            if marker in kernel:
                launches[launch].append((int(start), int(end), aliases.get(marker, marker)))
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
        slices, remainder = divmod(len(ends), 52)
        if remainder:
            raise ValueError(f"expected a multiple of 52 transitions per replay, got {len(ends)}")
        ends = ends[slices-1::slices]
        # Charge each input projection to the same stage as its fused version.
        # Each flash interval starts at the end of its own projection.
        fused = [("toutGin90K", 2), ("flash90K", 3), ("goutgGin90K", 4),
                 ("flash90K", 5), ("goutTrans90K", 6)]
        separate_input = [("gin90K", 2), *fused[1:]]
        sliced = ([("gin90K", 2), ("flash90K", 3), ("goutg90K", 4)] * slices +
                  [("gin90K", 4), ("flash90K", 5), ("goutTrans90K", 6)] * slices)
        for lo, hi in zip(ends[4:-1], ends[5:]):
            block = group[lo+1:hi+1]
            names = [k for _, _, k in block]
            layout = sliced
            if slices == 1 and "goutgGin90K" in names:
                layout = fused if "toutGin90K" in names else separate_input
            if (names[:2] not in (["tin90K", "tin90K"], ["tin90K", "toutgTin90K"]) or
                    names[2:] != [name for name, _ in layout]):
                raise ValueError(f"unexpected AF3 block markers {names}")
            previous = group[lo][1]
            cursor = block[0][0]
            row = [group[hi][1] - previous, cursor - previous, 0, 0, 0, 0, 0]
            for (_, end, _), (_, stage) in zip(block[2:], layout):
                row[stage] += end - cursor
                cursor = end
            rows.append(row)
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
