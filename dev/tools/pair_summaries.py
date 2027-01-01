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

It prints the pair count, any exclusions and the mean paired difference of the saved scores.
The cf-af3 writer rounds ranking_score and ptm to two decimal places in the summaries. For
multi-sample runs the ranking CSV has extra digits. This tool reads only the JSON.
The clash table gives both directions because the penalty depends on the model family.
"""

import argparse
import json
import os
import re
import sys

SUFFIX = "_summary_confidences.json"
# <stem>[_seed<d>]_sample<k>_summary_confidences.json
INDEXED = re.compile(r"^(?P<stem>.+?)(?:_seed(?P<seed>\d+))?_sample(?P<sample>\d+)$")


def key_of(path, rel_dir=""):
    """(rel_dir, stem, seed, sample) for an indexed summary, or None for an unindexed file."""
    name = os.path.basename(path)
    if not name.endswith(SUFFIX):
        return None
    m = INDEXED.match(name[: -len(SUFFIX)])
    if not m:
        return None
    seed = m.group("seed")
    return (rel_dir, m.group("stem"), int(seed) if seed is not None else None, int(m.group("sample")))


class DuplicateKey(Exception):
    """Two files share a key: the caller must see both paths, never one silently."""


def collect(root):
    """Every summary under root, split into indexed (by key) and unindexed files.

    The key carries the path relative to root, so s50/j_sample0 and s51/j_sample0
    stay distinct; without it they would collapse into one row per arm and which
    one survived would depend on traversal order.
    """
    indexed, unindexed = {}, []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel = os.path.relpath(dirpath, root)
        rel = "" if rel == "." else rel
        for fn in sorted(filenames):
            if not fn.endswith(SUFFIX):
                continue
            path = os.path.join(dirpath, fn)
            k = key_of(path, rel)
            if k is None:
                unindexed.append(path)
            elif k in indexed:
                raise DuplicateKey(f"two files share the key {k}:\n  {indexed[k]}\n  {path}")
            else:
                indexed[k] = path
    return indexed, unindexed


def load(path):
    with open(path) as fh:
        return json.load(fh)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def compare(a_root, b_root, field="ranking_score", top_picks=False):
    a_idx, a_top = collect(a_root)
    b_idx, b_top = collect(b_root)
    # af3 writes indexed samples only when seeds > 1 or samples > 1 (af3.cu:913,928).
    # With one seed and one sample the unindexed file is the ONLY result, not a copy.

    if top_picks:
        # The unindexed files are a separate question: one row a job. Keyed by the
        # path relative to the root, for the same reason the indexed keys are.
        def by_rel(root, paths):
            out = {}
            for p in paths:
                k = os.path.relpath(p, root)[: -len(SUFFIX)]
                if k in out:
                    raise DuplicateKey(f"two unindexed files share the key {k}")
                out[k] = p
            return out
        a_idx, b_idx = by_rel(a_root, a_top), by_rel(b_root, b_top)
        a_top = b_top = []

    keys = sorted(set(a_idx) & set(b_idx), key=str)
    only_a = sorted(set(a_idx) - set(b_idx), key=str)
    only_b = sorted(set(b_idx) - set(a_idx), key=str)

    deltas, clash = [], {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    missing_field = missing_clash = 0
    # Equal counts are not the same rows: one key can carry the score and another
    # the clash flag, and attribution would then move a flip from one row onto a
    # mean computed from a different one. Compare per key, not by size.
    same_cases = True
    for k in keys:
        da, db = load(a_idx[k]), load(b_idx[k])
        has_score = field in da and field in db
        has_clash = "has_clash" in da and "has_clash" in db
        same_cases &= (has_score == has_clash)
        if has_score:
            deltas.append(db[field] - da[field])
        else:
            missing_field += 1
        if not has_clash:
            missing_clash += 1          # unknown, not clean
            continue
        ca = int(round(float(da["has_clash"])))
        cb = int(round(float(db["has_clash"])))
        clash[(min(ca, 1), min(cb, 1))] += 1

    return {
        "pairs": len(keys),
        "only_a": only_a,
        "only_b": only_b,
        "unindexed_a": len(a_top),
        "unindexed_b": len(b_top),
        "no_indexed_a": not a_idx,
        "no_indexed_b": not b_idx,
        "field": field,
        "mean_delta": mean(deltas),
        "n_delta": len(deltas),
        "missing_field": missing_field,
        "same_cases": bool(same_cases),
        "missing_clash": missing_clash,
        "clash": clash,
    }


def report(r, out=None):
    # Resolved here, not in the signature: a default binds sys.stdout at import
    # time, which makes the report impossible to capture or redirect.
    out = sys.stdout if out is None else out
    print(f"paired on (dir, stem, seed, sample): {r['pairs']}", file=out)
    if r["unindexed_a"] or r["unindexed_b"]:
        print(f"unindexed files, not paired here: {r['unindexed_a']} in A, "
              f"{r['unindexed_b']} in B  (--top-picks compares these)", file=out)
    if r["only_a"] or r["only_b"]:
        print(f"unmatched: {len(r['only_a'])} only in A, {len(r['only_b'])} only in B", file=out)
        for k in r["only_a"][:5]:
            print(f"  only A: {k}", file=out)
        for k in r["only_b"][:5]:
            print(f"  only B: {k}", file=out)
    if r["missing_field"]:
        print(f"{r['missing_field']} pairs lack {r['field']} and are excluded from the mean", file=out)
    print(f"mean {r['field']} B-A over {r['n_delta']} pairs: {r['mean_delta']:+.4f}", file=out)

    # cf-af3's summary writer rounds each sample before we read it. A mean
    # can have more decimal places without recovering any of the lost precision.
    if r["field"] in ("ranking_score", "ptm"):
        print(f"cf-af3 writes {r['field']} to 2 decimal places in summary JSON. "
              "A zero mean does not establish identical scores.", file=out)
        if r["field"] == "ranking_score":
            print("For finer ranking differences inspect the paired seed and sample rows "
                  "in *_ranking_scores.csv when available.", file=out)
    c = r["clash"]
    n_clash = sum(c.values())
    if r["missing_clash"]:
        print(f"{r['missing_clash']} pairs lack has_clash: unknown, excluded from the table below", file=out)
    print(f"has_clash, A -> B  ({n_clash} pairs with the field):", file=out)
    print(f"  clean -> clean {c[(0, 0)]:6d}    clean -> clash {c[(0, 1)]:6d}", file=out)
    print(f"  clash -> clean {c[(1, 0)]:6d}    clash -> clash {c[(1, 1)]:6d}", file=out)

    # Attribution is opt-in: the penalty is family-specific (af3 subtracts 100,
    # HelixFold3 subtracts 1), it only applies to ranking_score, and it is only
    # comparable against a mean taken over the same complete cases.
    pen = r.get("clash_penalty")
    if pen is None:
        return
    if r["field"] != "ranking_score":
        print(f"  (no attribution: --clash-penalty applies to ranking_score, not {r['field']})", file=out)
        return
    if not r["same_cases"]:
        print(f"  (no attribution: the pairs carrying {r['field']} and the pairs carrying "
              f"has_clash are not the same rows)", file=out)
        return
    net = c[(0, 1)] - c[(1, 0)]
    if net and n_clash:
        print(f"  net {net:+d} flips at -{pen:g} account for {-pen * net / n_clash:+.4f} "
              f"of the mean above, before any other term", file=out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--field", default="ranking_score")
    p.add_argument("--top-picks", action="store_true",
                   help="compare the unindexed files instead of the indexed samples")
    p.add_argument("--clash-penalty", type=float, default=None, metavar="COEF",
                   help="attribute part of the mean to clash flips, at COEF per flipped "
                        "structure (af3 uses 100, HelixFold3 uses 1); ranking_score only")
    a = p.parse_args(argv)
    for d in (a.run_a, a.run_b):
        if not os.path.isdir(d):
            print(f"not a directory: {d}", file=sys.stderr)
            return 2
    try:
        r = compare(a.run_a, a.run_b, a.field, a.top_picks)
    except DuplicateKey as e:
        print(f"refusing to pair: {e}", file=sys.stderr)
        return 2
    r["clash_penalty"] = a.clash_penalty

    if not r["pairs"]:
        if not a.top_picks and (r["no_indexed_a"] or r["no_indexed_b"]):
            # af3 writes indexed samples only when seeds > 1 or samples > 1
            # (af3.cu:913,928), so a single-seed single-sample run has one
            # unindexed file and no indexed ones. That file is the result.
            print("no indexed samples: a one-seed, one-sample run writes only the "
                  "unindexed file. Re-run with --top-picks to compare those.", file=sys.stderr)
            return 1
        print("no pairs: nothing shares a (dir, stem, seed, sample) key", file=sys.stderr)
        return 1
    if not r["n_delta"]:
        print(f"no pair carries {a.field}: nothing to compare", file=sys.stderr)
        return 1
    report(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
