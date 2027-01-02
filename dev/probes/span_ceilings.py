#!/usr/bin/env python3
"""Per-side ceilings for two kernels that run concurrently.

Given paired traces of a producer and a reader -- each row a start offset and
the two durations -- answer the question that decides where optimisation
effort goes: if one side took zero time, how much would the span shrink?

Span is first launch to both finished:

    span = max(reader, offset + producer) - min(0, offset)

Each counterfactual keeps both launch times fixed. The bound can be reached
as soon as the two kernels finish together. A tied finish has no remaining
one-sided saving. Duration ratios alone miss the effect of launch offsets.

The gain columns compare median spans before and after the change. The two
"tot" columns compare sums of spans, weighting longer pairs more heavily.
Both describe the selected pairs. Measure the full workload separately.

A ceiling averaged over a group can hide a concentrated one.  A side worth
nothing overall may still be the last to finish at a few launch positions, and
those are exactly the ones a scheduling change moves.  Pass --block N to group
by position within each repeat instead, and read the two tables together
(found by KITE on OpenBind-0 dense attention, where the reader's pooled
ceiling is 0.3% at 1,400 tokens yet it finishes last in 32 of 32 pairs at
positions 0-3).

CSV columns are tokens, start_offset_ns, reader_ns and producer_ns.
Use one unit throughout. Offsets may be signed. Durations must be nonnegative.

    dev/probes/span_ceilings.py pairs.csv
    dev/probes/span_ceilings.py pairs.csv --scale 0.9   # both sides -10%
    dev/probes/span_ceilings.py pairs.csv --block 52    # by launch position

Valid input returns status 0 regardless of the measured gains.
"""
import argparse, csv, math, statistics as st, sys


def span(offset, reader, producer):
    return max(reader, offset + producer) - min(0, offset)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--scale", type=float, default=0.9,
                    help="factor applied to BOTH sides for the symmetric column (default 0.9)")
    ap.add_argument("--group", default="tokens", help="column to group rows by (default tokens)")
    ap.add_argument("--fragility", action="store_true",
                    help="also report which side would finish last if every launch offset were "
                         "zero, to show how much the current answer rests on launch order")
    ap.add_argument("--block", type=int, metavar="N",
                    help="count rows within each group in blocks of N, then pool by "
                         "position within the block, to expose a ceiling concentrated at a few "
                         "launch slots")
    a = ap.parse_args()
    if not math.isfinite(a.scale) or a.scale < 0:
        ap.error("--scale must be a finite nonnegative number")

    try:
        with open(a.csv, newline="") as src:
            rows = list(csv.DictReader(src))
    except OSError as e:
        sys.exit(f"cannot read {a.csv}: {e}")
    if not rows:
        sys.exit(f"{a.csv}: no rows")
    need = {"start_offset_ns", "reader_ns", "producer_ns"}
    missing = need - set(rows[0])
    if missing:
        sys.exit(f"{a.csv}: missing column(s) {', '.join(sorted(missing))}")
    group = a.group if a.group in rows[0] else None
    if a.block is not None:
        if a.block < 1:
            sys.exit("--block must be 1 or more")
        if group:
            # Positions repeat within each value of the grouping column, not across the file.
            seen, idx = {}, []
            for r in rows:
                k = r.get(group)
                idx.append(seen.get(k, 0))
                seen[k] = seen.get(k, 0) + 1
        else:
            idx = list(range(len(rows)))
        for r, i in zip(rows, idx):
            r["__pos"] = str(i % a.block)
        if group:
            vals = {r.get(group) for r in rows}
            if len(vals) > 1:
                print(f"note: --block pools {len(vals)} values of '{group}' into each position; "
                      f"spans of different sizes are being medianed together. Filter to one "
                      f"first if that is not what you want.", file=sys.stderr)
        group = "__pos"

    parsed = []
    for i, r in enumerate(rows, 2):
        try:
            o, d, p = (int(r[c]) for c in ("start_offset_ns", "reader_ns", "producer_ns"))
            if min(d, p) < 0:
                raise ValueError("durations must be nonnegative")
            if span(o, d, p) == 0:
                raise ValueError("zero span has no defined percentage gain")
            parsed.append(((r.get(group) or "all") if group else "all", o, d, p))
        except (ValueError, TypeError) as e:
            sys.exit(f"{a.csv} line {i}: {e}")

    keys = sorted({k for k, *_ in parsed}, key=lambda v: (0, int(v)) if str(v).lstrip("-").isdigit() else (1, v))
    w = max(len("position" if group == "__pos" else str(group or "group")),
            max(len(str(k)) for k in keys))
    print(f"{('position' if group == '__pos' else str(group or 'group')):>{w}} {'n':>5} {'span':>12} {'overlap':>8} "
          f"{'prod free':>12} {'gain':>6} {'reader free':>12} {'gain':>6} "
          f"{'both x'+format(a.scale,'g'):>12} {'gain':>6} {'prod crit':>9} {'r/p':>6} "
          f"{'p tot':>6} {'r tot':>6}")
    for k in keys:
        g = [p for p in parsed if p[0] == k]
        sp = st.median(span(o, r, p) for _, o, r, p in g)
        # A side "free" takes zero time; it still occupies its own launch slot.
        pf = st.median(span(o, r, 0) for _, o, r, p in g)
        rf = st.median(span(o, 0, p) for _, o, r, p in g)
        bo = st.median(span(o, r * a.scale, p * a.scale) for _, o, r, p in g)
        # Overlap is undefined when a side has zero duration: nothing to overlap with.
        ovs = [max(0, min(r, o + p) - max(0, o)) / min(r, p) * 100 for _, o, r, p in g if min(r, p) > 0]
        ov = st.median(ovs) if ovs else float("nan")
        crit = sum(1 for _, o, r, p in g if o + p > r) / len(g) * 100
        # Duration ratio ignores the relative launch time.
        pm = st.median(p for _, o, r, p in g)
        rp = st.median(r for _, o, r, p in g) / pm if pm else float("nan")
        ovs_txt = f"{ov:>7.1f}%" if ov == ov else f"{'n/a':>8}"
        # Total saving divided by the sum of the measured pair spans.
        tsp = sum(span(o, r, p) for _, o, r, p in g)
        ptot = sum(span(o, r, p) - span(o, r, 0) for _, o, r, p in g) / tsp * 100 if tsp else 0.0
        rtot = sum(span(o, r, p) - span(o, 0, p) for _, o, r, p in g) / tsp * 100 if tsp else 0.0
        print(f"{str(k):>{w}} {len(g):>5} {sp:>12.0f} {ovs_txt} {pf:>12.0f} {(sp-pf)/sp*100:>5.1f}% "
              f"{rf:>12.0f} {(sp-rf)/sp*100:>5.1f}% {bo:>12.0f} {(sp-bo)/sp*100:>5.1f}% {crit:>8.0f}% {(format(rp, '.3f') if rp == rp else 'n/a'):>6} {ptot:>5.1f}% {rtot:>5.1f}%")

    if a.fragility:
        # The offsets, not the durations, can be what keeps a side off the critical path.
        # A scheduling change perturbs s, so a result that depends on it is fragile.
        #
        # Classify each row three ways at both schedules, never with a strict >: an exact tie
        # is its own outcome, and folding it into one side invents reversals that did not
        # happen.  Ties arise on either side independently -- o + p == r as launched, p == r
        # at zero offset -- so both need counting.
        #
        # Count the flips per row, never the net: a group can hold as many producer->reader
        # as reader->producer and leave the totals identical while every pair changed sides.
        #
        # (Both found by KITE: rows (s,R,P) = (2,10,9) and (-2,9,10) flip both ways at s=0
        # and keep a producer-last count of 1/2; rows (1,10,10), (-1,9,10), (-1,10,10),
        # (1,10,9) hold two ties as launched and two at zero offset, with no strict
        # reversal between them.)
        def side(last, other):
            return "tie" if last == other else ("producer" if last > other else "reader")

        n = len(parsed)
        pairs = [(side(o + p, r), side(p, r)) for _, o, r, p in parsed]
        now = sum(1 for a_, _ in pairs if a_ == "producer")
        at0 = sum(1 for _, b_ in pairs if b_ == "producer")
        p2r = sum(1 for a_, b_ in pairs if a_ == "producer" and b_ == "reader")
        r2p = sum(1 for a_, b_ in pairs if a_ == "reader" and b_ == "producer")
        tie_now = sum(1 for a_, _ in pairs if a_ == "tie")
        tie_at0 = sum(1 for _, b_ in pairs if b_ == "tie")
        print(f"\nFragility: producer finishes last in {now}/{n} ({now/n*100:.0f}%) as launched, "
              f"{at0}/{n} ({at0/n*100:.0f}%) if every offset were zero.")
        extra = []
        if tie_now:
            extra.append(f"{tie_now} tied as launched")
        if tie_at0:
            extra.append(f"{tie_at0} tied at s=0")
        print(f"  Strict reversals at s=0: {p2r + r2p}/{n} "
              f"({p2r} producer->reader, {r2p} reader->producer"
              f"{'; ' + ', '.join(extra) if extra else ''}).")
        moved = (p2r + r2p) / n * 100
        if moved >= 20:
            print("  Report the offsets alongside any scheduling result: a change that improves one"
                  "\n  side while shifting them can look like a win in that side's column alone.")

    serial = [(r + p) / span(o, r, p) for _, o, r, p in parsed]
    print(f"\nMedian serial duration relative to span over {len(serial)} pairs "
          f"{(st.median(serial)-1)*100:+.1f}% (positive for overlap, negative for gaps).")
    print("Gain compares median spans. A displayed 0.0% can hide small gains or a few affected pairs.")
    print("Totals divide summed savings by summed pair spans. Measure whole-job latency separately.")
    print("r/p divides median durations. Check launch offsets to see which side finishes last.")


if __name__ == "__main__":
    main()
