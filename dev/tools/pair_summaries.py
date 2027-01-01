#!/usr/bin/env python3
"""Pair two runs' AF3 summary_confidences by (stem, seed, sample), and compare them.

Written after a comparison of mine reported 2,700 pairs where the design called for 2,250.
The extra sixth file per job was the top-level copy, and it is not an extra sample:

  af3.cu:4065   copyWhole(bestStem + "_summary_confidences.json", stem + "_summary_confidences.json")

so <stem>_summary_confidences.json is a byte copy of whichever <stem>_sample<k>_summary_confidences.json
won. A glob of *_summary_confidences.json therefore counts the winner twice. Worse, the two runs need
not pick the same winner, so pairing by sorted position can line one run's best sample up against the
other's ordinary one - a mismatched pair, biased toward whichever side wins more often, not a noisy one.

This tool pairs by key and never by position. The key is (stem, seed, sample), where seed is None for a
single-seed run because af3 omits the token then:

  af3.cu:915    tag = (seedList.size() > 1 ? "_seed" + to_string(sd) : "") + "_sample" + to_string(sk)

Usage:

  python3 dev/tools/pair_summaries.py RUN_A RUN_B
  python3 dev/tools/pair_summaries.py RUN_A RUN_B --field=ranking_score
  python3 dev/tools/pair_summaries.py RUN_A RUN_B --top-picks   # compare the winners instead

It prints the pair count, what it dropped and why, the paired mean difference, and - because a single
flipped has_clash moves ranking_score by 100 - the clash flips as a 2x2 of directions rather than a net
count, so a difference that is really five flipped structures cannot be read as a broad shift.
"""

import argparse
import json
import os
import re
import sys

SUFFIX = "_summary_confidences.json"
# <stem>[_seed<d>]_sample<k>_summary_confidences.json
INDEXED = re.compile(r"^(?P<stem>.+?)(?:_seed(?P<seed>\d+))?_sample(?P<sample>\d+)$")


def key_of(path):
    """(stem, seed, sample) for an indexed summary, or None for a top-level copy."""
    name = os.path.basename(path)
    if not name.endswith(SUFFIX):
        return None
    m = INDEXED.match(name[: -len(SUFFIX)])
    if not m:
        return None
    seed = m.group("seed")
    return (m.group("stem"), int(seed) if seed is not None else None, int(m.group("sample")))


def collect(root):
    """Every summary under root, split into indexed (by key) and top-level copies."""
    indexed, top = {}, []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in sorted(filenames):
            if not fn.endswith(SUFFIX):
                continue
            path = os.path.join(dirpath, fn)
            k = key_of(path)
            if k is None:
                top.append(path)
            else:
                indexed[k] = path
    return indexed, top


def load(path):
    with open(path) as fh:
        return json.load(fh)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def compare(a_root, b_root, field="ranking_score", top_picks=False):
    a_idx, a_top = collect(a_root)
    b_idx, b_top = collect(b_root)

    if top_picks:
        # The winners are a separate question: one row a job, keyed by the copy's own stem.
        a_idx = {os.path.basename(p)[: -len(SUFFIX)]: p for p in a_top}
        b_idx = {os.path.basename(p)[: -len(SUFFIX)]: p for p in b_top}
        a_top = b_top = []

    keys = sorted(set(a_idx) & set(b_idx), key=str)
    only_a = sorted(set(a_idx) - set(b_idx), key=str)
    only_b = sorted(set(b_idx) - set(a_idx), key=str)

    deltas, clash = [], {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for k in keys:
        da, db = load(a_idx[k]), load(b_idx[k])
        if field in da and field in db:
            deltas.append(db[field] - da[field])
        ca = int(round(float(da.get("has_clash", 0))))
        cb = int(round(float(db.get("has_clash", 0))))
        clash[(min(ca, 1), min(cb, 1))] += 1

    return {
        "pairs": len(keys),
        "only_a": only_a,
        "only_b": only_b,
        "excluded_top_a": len(a_top),
        "excluded_top_b": len(b_top),
        "field": field,
        "mean_delta": mean(deltas),
        "n_delta": len(deltas),
        "clash": clash,
    }


def report(r, out=sys.stdout):
    print(f"paired on (stem, seed, sample): {r['pairs']}", file=out)
    if r["excluded_top_a"] or r["excluded_top_b"]:
        print(
            f"excluded top-level winner copies: {r['excluded_top_a']} in A, "
            f"{r['excluded_top_b']} in B  (each is a copy of a sample already paired)",
            file=out,
        )
    if r["only_a"] or r["only_b"]:
        print(f"unmatched: {len(r['only_a'])} only in A, {len(r['only_b'])} only in B", file=out)
        for k in r["only_a"][:5]:
            print(f"  only A: {k}", file=out)
        for k in r["only_b"][:5]:
            print(f"  only B: {k}", file=out)
    print(f"mean {r['field']} B-A over {r['n_delta']} pairs: {r['mean_delta']:+.4f}", file=out)

    c = r["clash"]
    flipped_on, flipped_off = c[(0, 1)], c[(1, 0)]
    print("has_clash, A -> B:", file=out)
    print(f"  clean -> clean {c[(0, 0)]:6d}    clean -> clash {flipped_on:6d}", file=out)
    print(f"  clash -> clean {flipped_off:6d}    clash -> clash {c[(1, 1)]:6d}", file=out)
    net = flipped_on - flipped_off
    if net and r["n_delta"]:
        # ranking_score subtracts 100 per clashing structure (cpp af3/src/scores.cuh).
        print(
            f"  net {net:+d} flips account for {-100.0 * net / r['n_delta']:+.4f} "
            f"of the mean above, before any other term",
            file=out,
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--field", default="ranking_score")
    p.add_argument("--top-picks", action="store_true",
                   help="compare the top-level winner copies instead of the indexed samples")
    a = p.parse_args(argv)
    for d in (a.run_a, a.run_b):
        if not os.path.isdir(d):
            print(f"not a directory: {d}", file=sys.stderr)
            return 2
    r = compare(a.run_a, a.run_b, a.field, a.top_picks)
    if not r["pairs"]:
        print("no pairs: nothing shares a (stem, seed, sample) key", file=sys.stderr)
        return 1
    report(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
