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


def diffusion_spans(trace, *, steps=200, chain=False, windows=False, full_windows=False):
    """Measure warm token intervals, individual chains or whole step windows."""
    def is_norm(kernel):
        return "gatedAddAdaLn" in kernel or "compactNorm8K" in kernel

    windows = windows or full_windows
    chain = chain or windows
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
    if chain and (steps < 2 or not markers or len(markers) % count):
        raise ValueError(f"expected complete calls with {count} token attentions")
    if not chain and (len(markers) < 2 * count or len(markers) % count):
        raise ValueError(f"expected warmup and timed calls of {count} token attentions, got {len(markers)}")
    rows = []
    warm = markers[-count:]
    for i, (_, stream, lo) in enumerate(warm):
        final = i % 24 == 23
        if (final and not full_windows) or (chain and i < 24):
            continue
        launches = streams[stream]
        if final:
            # Final residual and layer norm can be fused or separate.
            tail = [name for _, _, name in launches[lo+5:lo+7]]
            if tail and "addLnHalf768K" in tail[0]:
                hi = lo + 5
            elif len(tail) == 2 and "addGatedStridedK" in tail[0] and "layerNormSlowK" in tail[1]:
                hi = lo + 6
            else:
                raise ValueError(f"unexpected final normalization at attention {i} {tail}")
        else:
            _, other, hi = warm[i+1]
            if stream != other:
                raise ValueError("token attention switched streams within a step")
        block = launches[lo+1:hi+1]
        names = [name for _, _, name in block]
        if ((not final and (len(block) != 7 or not is_norm(names[4])))
                or not is_norm(names[1])
                or not any(k in names[2] for k in ("upSwiglu", "tokenProduct", "streamUpK"))):
            raise ValueError(f"unexpected diffusion block at interval {i} {names}")
        if chain:
            # The first QKVG may use a different kernel from the rest.
            # Later blocks start immediately after the preceding residual.
            qkv = launches[lo-1][2] if lo else ""
            if not any(k in qkv for k in ("dgemm90", "nvjet_", "qkv", "Qkv", "gemm")):
                raise ValueError(f"missing QKVG before attention {i}")
            if i % 24 and (lo < 2 or not is_norm(launches[lo-2][2])):
                raise ValueError(f"unexpected launch before QKVG at attention {i}")
            block = launches[lo-1:hi+1 if final else lo+6]
            previous = block[0][0]
            if any(end < start or end > block[-1][1] for start, end, _ in block):
                raise ValueError(f"invalid chain boundary at attention {i}")
        else:
            previous = launches[lo][1]
        elapsed, raw = [], []
        for start, end, _ in block:
            elapsed.append(end - previous)
            raw.append(end - start)
            previous = end
        if windows:
            start = block[0][0]
            if i % 24 == 0:
                first, spans_ns, boundaries_ns = start, 0, 0
            else:
                # The next QKVG can start before the preceding residual
                # finishes. A positive gap contributes idle time instead.
                boundaries_ns += start - last
            last = block[-1][1]
            spans_ns += sum(elapsed)
            if i % 24 == (23 if full_windows else 22):
                if last - first != spans_ns + boundaries_ns:
                    raise ValueError(f"inconsistent step window at attention {i}")
                rows.append([last - first, spans_ns, boundaries_ns])
        else:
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


def opm_spans(trace):
    """Check dual-normalized 16-bit AF3 blocks and report the last full fold."""
    markers = ("layerNormDualK", "inK16TiledTrans", "opm16FusedK", "opmOut90K")
    launches = []
    for line in trace:
        start, end, stream, _, _, _, name = line.split()
        for key in markers:
            if key in name:
                launches.append((int(start), int(end), stream, key))
                break
    launches.sort()
    starts = [i for i, event in enumerate(launches) if event[3] == markers[0]]
    if len(starts) < 88 or len(starts) % 44 or starts[0] != 0:
        raise ValueError(f"expected warmup and timed calls of 44 dual norms, got {len(starts)}")
    rows = []
    for i, (lo, hi) in enumerate(zip(starts, starts[1:] + [len(launches)])):
        block = launches[lo:hi]
        if any(end < start or stream != block[0][2] for start, end, stream, _ in block):
            raise ValueError(f"inconsistent OPM stream or duration in block {i}")
        names = [name for _, _, _, name in block[1:]]
        if names == list(markers[1:3]):
            kind = "fused"
        elif names and all(name == markers[3] for name in names):
            kind = "chunked"
        else:
            raise ValueError(f"unexpected OPM markers in block {i} {names}")
        outputs = 1 if kind == "fused" else len(names)
        if rows and (kind, outputs) != rows[0][:2]:
            raise ValueError(f"OPM schedule changed in block {i}")
        rows.append((kind, outputs, block[-1][1] - block[0][0]))
    return rows[-44:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--opm", action="store_true", help="measure 44 dual-normalized 16-bit OPM blocks")
    mode.add_argument("--gaps", action="store_true", help="split diffusion kernel gaps by step boundary")
    mode.add_argument("--full-windows", action="store_true", help="include all 24 blocks through the final layer norm")
    mode.add_argument("--windows", action="store_true", help="include signed scheduling gaps between chains")
    mode.add_argument("--chain", action="store_true", help="measure QKVG start to second residual completion")
    mode.add_argument("--diffusion", action="store_true", help="measure 24-block token transformer steps")
    mode.add_argument("--replays-per-call", type=int, choices=(9, 10), default=9,
                      help="trunk replays per fold (10 for first-pass capture), always measure the last nine")
    args = parser.parse_args()
    if args.opm:
        print("trace path blocks outputs elapsed_ms mean_us")
    elif args.gaps:
        print("trace window intervals elapsed_ms covered_ms gap_ms gaps median_gap_ns")
    elif args.windows or args.full_windows:
        print("trace windows boundaries elapsed_ms spans_ms signed_boundaries_ms")
    elif args.diffusion or args.chain:
        stages = "out norm1 up down norm2 qkvg tok".split()
        if args.chain:
            stages = stages[-2:] + stages[:-2]
        print("trace intervals total_us", *stages, *("raw_" + name for name in stages))
    else:
        print("trace intervals total_us gap triangle row bridge col transition")
    for path in args.traces:
        try:
            with path.open() as trace:
                if args.opm:
                    rows = opm_spans(trace)
                    elapsed = sum(t for _, _, t in rows)
                    print(path, rows[0][0], len(rows), sum(n for _, n, _ in rows),
                          f"{elapsed/1e6:.3f}", f"{elapsed/len(rows)/1000:.1f}")
                    continue
                if args.gaps:
                    for window, intervals in diffusion_gaps(trace).items():
                        elapsed = sum(t for t, _ in intervals)
                        gaps = [g for _, group in intervals for g in group]
                        gap = sum(gaps)
                        print(path, window, len(intervals), f"{elapsed/1e6:.3f}",
                              f"{(elapsed-gap)/1e6:.3f}", f"{gap/1e6:.3f}",
                              len(gaps), median(gaps) if gaps else 0)
                    continue
                if args.windows or args.full_windows:
                    rows = diffusion_spans(trace, windows=True, full_windows=args.full_windows)
                    print(path, len(rows), (23 if args.full_windows else 22) * len(rows), *(f"{sum(col)/1e6:.4f}" for col in zip(*rows)))
                    continue
                if args.diffusion or args.chain:
                    rows = diffusion_spans(trace, chain=args.chain)
                else:
                    rows = spans(trace, replays_per_call=args.replays_per_call)
        except (OSError, ValueError) as err:
            parser.error(f"{path}: {err}")
        print(path, len(rows), *(f"{mean(col)/1000:.1f}" for col in zip(*rows)))


if __name__ == "__main__":
    main()
