#!/usr/bin/env python3
"""Measure elapsed time between AF3 kernel completions in a CUPTI trace."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def spans(trace, *, replays_per_call=9):
    # A graph replay shares one launch correlation ID. Callbacks can drain
    # buffers out of order, so use GPU time for both graph and kernel order.
    launches = defaultdict(list)
    markers = ("goutTrans90K", "tin90K", "toutgTin90K", "toutGin90K", "flash90K",
               "goutgGin90K", "gin90K", "goutg90K")
    # Peer branches use separate symbols for the streamed grids and
    # three-warpgroup transitions. They delimit the same intervals.
    aliases = {"queryQuadK": "flash90K", "streamRows8_4x2K": "flash90K", "streamRows16_4x2K": "flash90K",
               "streamRows8_4x4K": "flash90K", "streamRows16_4x4K": "flash90K",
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
    # Capture on pass one or two of eleven. Compare the same final nine
    # passes in either case, after validating all call boundaries.
    if replays_per_call not in (9, 10):
        raise ValueError("expected 9 or 10 replays per call")
    if len(graphs) < 2 * replays_per_call or len(graphs) % replays_per_call:
        raise ValueError(f"expected warmup and timed call with {replays_per_call} replays each, "
                         f"got {len(graphs)} replays")
    rows = []
    for group in graphs[-9:]:
        ends = [i for i, (_, _, k) in enumerate(group) if k == "goutTrans90K"]
        slices, remainder = divmod(len(ends), 52)
        if remainder:
            raise ValueError(f"expected a multiple of 52 transitions per replay, got {len(ends)}")
        ends = ends[slices-1::slices]
        # Charge each input projection to the same stage as its fused version.
        # Each flash interval starts at the end of its own projection.
        sliced = ([("gin90K", 2), ("flash90K", 3), ("goutg90K", 4)] * slices +
                  [("gin90K", 4), ("flash90K", 5), ("goutTrans90K", 6)] * slices)
        for lo, hi in zip(ends[4:-1], ends[5:]):
            block = group[lo+1:hi+1]
            names = [k for _, _, k in block]
            layout = sliced
            if slices == 1 and "goutgGin90K" in names:
                # A fused projection can feed several consecutive attention
                # launches. Require equal row and column chunk counts. Use
                # completion intervals so overlapping launches telescope.
                chunks = names.count("flash90K") // 2
                projection = "toutGin90K" if "toutGin90K" in names else "gin90K"
                layout = ([(projection, 2)] + [("flash90K", 3)] * chunks +
                          [("goutgGin90K", 4)] + [("flash90K", 5)] * chunks +
                          [("goutTrans90K", 6)])
                if not chunks:
                    raise ValueError(f"missing attention block markers {names}")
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


def diffusion_spans(trace, *, steps=200):
    """Measure consecutive token attention completions within each warm step."""
    streams = defaultdict(list)
    for line in trace:
        start, end, stream, _, _, _, kernel = line.split()
        streams[stream].append((int(start), int(end), kernel))
    # Programmatic dependent launches may have no graph ID. A new
    # stream can appear between calls, so split the trace by GPU time.
    for launches in streams.values():
        launches.sort()
    markers = sorted((start, stream, i) for stream, launches in streams.items()
                     for i, (start, _, kernel) in enumerate(launches) if "tok90" in kernel)
    count = steps * 24
    if len(markers) < 2 * count or len(markers) % count:
        raise ValueError(f"expected warmup and timed calls of {count} token attentions, got {len(markers)}")
    rows = []
    warm = markers[-count:]
    for i, ((_, stream, lo), (_, other, hi)) in enumerate(zip(warm, warm[1:])):
        if i % 24 == 23:
            continue
        if stream != other:
            raise ValueError("token attention switched streams within a step")
        launches = streams[stream]
        block = launches[lo+1:hi+1]
        names = [name for _, _, name in block]
        if (len(block) != 7 or any("gatedAddAdaLn" not in names[j] for j in (1, 4))
                or not any(k in names[2] for k in ("upSwiglu", "tokenProduct", "streamUpK"))):
            raise ValueError(f"unexpected diffusion block at interval {i} {names}")
        previous = launches[lo][1]
        elapsed, raw = [], []
        for start, end, _ in block:
            elapsed.append(end - previous)
            raw.append(end - start)
            previous = end
        rows.append([sum(elapsed), *elapsed, *raw])
    return rows


def diffusion_gaps(trace, *, steps=200):
    """Split the warm token window at completion times, counting all streams once."""
    kernels, ends = [], []
    for line in trace:
        start, end, _, _, _, _, kernel = line.split()
        start, end = int(start), int(end)
        if end < start:
            raise ValueError("negative kernel duration")
        kernels.append((start, end))
        if "tok90" in kernel:
            ends.append(end)
    count = steps * 24
    if len(ends) < 2 * count or len(ends) % count:
        raise ValueError(f"expected warmup and timed calls of {count} token attentions, got {len(ends)}")
    ends = sorted(ends)[-count:]
    kernels.sort()
    cursor = ends[0]
    pos = 0
    rows = {"within": [], "between": []}
    for i, (lo, hi) in enumerate(zip(ends, ends[1:])):
        gaps = []
        # A concurrent kernel can extend past several attention completions.
        # Keep its true end for subsequent intervals.
        while pos < len(kernels) and kernels[pos][0] < hi:
            start, end = kernels[pos]
            if start > cursor:
                gaps.append(start - cursor)
            cursor = max(cursor, end)
            pos += 1
        if cursor < hi:
            gaps.append(hi - cursor)
            cursor = hi
        rows["between" if i % 24 == 23 else "within"].append((hi - lo, gaps))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gaps", action="store_true", help="split diffusion kernel gaps by step boundary")
    mode.add_argument("--diffusion", action="store_true", help="measure 24-block token transformer steps")
    mode.add_argument("--replays-per-call", type=int, choices=(9, 10), default=9,
                      help="trunk replays per fold (10 for first-pass capture), always measure the last nine")
    args = parser.parse_args()
    if args.gaps:
        print("trace window intervals elapsed_ms covered_ms gap_ms gaps median_gap_ns")
    elif args.diffusion:
        stages = "out norm1 up down norm2 qkvg tok".split()
        print("trace intervals total_us", *stages, *("raw_" + name for name in stages))
    else:
        print("trace intervals total_us gap triangle row bridge col transition")
    for path in args.traces:
        try:
            with path.open() as trace:
                if args.gaps:
                    for window, intervals in diffusion_gaps(trace).items():
                        elapsed = sum(t for t, _ in intervals)
                        gaps = [g for _, group in intervals for g in group]
                        gap = sum(gaps)
                        print(path, window, len(intervals), f"{elapsed/1e6:.3f}",
                              f"{(elapsed-gap)/1e6:.3f}", f"{gap/1e6:.3f}",
                              len(gaps), median(gaps) if gaps else 0)
                    continue
                rows = diffusion_spans(trace) if args.diffusion else spans(trace, replays_per_call=args.replays_per_call)
        except (OSError, ValueError) as err:
            parser.error(f"{path}: {err}")
        print(path, len(rows), *(f"{mean(col)/1000:.1f}" for col in zip(*rows)))


if __name__ == "__main__":
    main()
