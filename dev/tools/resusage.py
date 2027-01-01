#!/usr/bin/env python3
"""Per-kernel register, stack and local-memory frames from `cuobjdump -res-usage`, as assertions.

Pull requests state "0 spills", "zero-scratch" or "nothing else moved" in their descriptions, and
checking any of it today means running `cuobjdump -res-usage` by hand and reading a few thousand
lines. This turns the same output into a check that fails.

**A frame is not a performance finding, and it is not a licence to ignore the kernel either.** Two
things were measured here and they are separate. The frame itself costs about nothing: FALSIFY read
`flashGrid2R`'s spill as four SASS instructions, and the same kernel with the same `REG:128 STACK:8`
costs 4.225 ms a launch in one A100 profile and 4.045 ms in another - 4.5% apart, while its share of
the fold moves from 37.44% to 4.90% purely on launch count. But frame-carrying kernels are *not*
reliably cold: HOMIE's 4090 census found them worth ~0% of a fold, and FALSIFY's A100 run found that
false at 1,000 tokens, where one of them is 37% of the fold on the default path. Both hold; they are
answers to different questions.

So `STACK != 0` is a marker of a kernel sitting at the edge of its register budget - a fragility,
not a slowness. It is why `REG:254` with no frame deserves more attention than `REG:86` with none.
A blanket `--no-spill` over a whole binary is therefore wrong twice over: it would call
`goutTrans80I8M128K<0>` a defect, which is capped at `REG:128` for occupancy **by design** where its
default sibling takes `REG:168` and spills nothing, and it would imply a speed claim that the
measurements do not support. Point `--no-spill` at the family a change touches, to hold a property
its author stated, and prefer `--compare` when the question is whether a change stayed where it
meant to - which is the question a frame answers well.

  python3 dev/tools/resusage.py ./cf-af3 --no-spill                  # every kernel: STACK:0 LOCAL:0
  python3 dev/tools/resusage.py ./cf-af3 --match 'f8w12|chernoff'    # one family's frames
  python3 dev/tools/resusage.py ./cf-ef2 --match ef2tr12 --no-spill --reg-headroom 8
  python3 dev/tools/resusage.py stock.res head.res --compare         # what a change moved
  python3 dev/tools/resusage.py ./cf-af3 --json-out frames.json

An argument is either a binary (then `cuobjdump -res-usage` is run on it, and `--cuobjdump` names
another one) or a file already holding that output, which is how a measurement made on a machine
with the toolkit is checked on one without it.

`--reg-headroom N` fails a kernel whose REG is within N of 255. A kernel at REG:254 carries no
frame and is one live value from carrying one; a kernel at REG:86 has room. Both print "STACK:0",
and only the register column tells them apart, so a PR that holds its zero at the ceiling and one
that holds it comfortably read identically unless this is checked. The cliff is per launch bounds:
255 is the hardware limit a single-CTA-per-SM kernel can reach, so N is a margin, not a law.

`--compare` takes two dumps and reports only what differs: kernels present in one and not the
other, and per-column changes for the rest. The common case - a new opt-in switch - should show the
new kernels on one side and **no change at all** in the other columns; anything else is the change
reaching further than its author meant.

SHARED here is the **static** allocation only. A kernel taking shared memory through
`extern __shared__` shows SHARED:0 while using a large dynamic allocation, so this tool cannot say
whether a kernel fits the per-block budget, and `--no-spill` passing is not that claim. Pin a
dynamic allocation with a `static_assert` at its own computation instead.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys

REG_MAX = 255

# cuobjdump writes "  Function <mangled>:" - the name carries the colon, and older releases put one
# after the keyword instead ("Function : <mangled>"). Accept both, and keep the name without it.
_FUNC = re.compile(r"^\s*Function\s*:?\s+(\S+?):?\s*$")
_COLS = re.compile(r"\b(REG|STACK|SHARED|LOCAL)\s*:\s*(\d+)")

COLUMNS = ("REG", "STACK", "SHARED", "LOCAL")


class Error(Exception):
    """A usage or parsing failure that should reach the user as one line."""


def parse(text):
    """Map every kernel in `cuobjdump -res-usage` output to its columns.

    A kernel appearing more than once (several architectures in one binary) keeps the largest
    value seen for each column: the worst case is the one an assertion should act on.
    """
    out = {}
    name = None
    for line in text.splitlines():
        m = _FUNC.match(line)
        if m:
            name = m.group(1)
            continue
        if name is None:
            continue
        cols = _COLS.findall(line)
        if not cols:
            continue
        row = out.setdefault(name, dict.fromkeys(COLUMNS, 0))
        for key, value in cols:
            row[key] = max(row[key], int(value))
        name = None
    return out


def dump_of(path, cuobjdump="cuobjdump"):
    """The res-usage text for `path`: read it if it already holds one, else produce it."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError as exc:
        raise Error("cannot read %s: %s" % (path, exc.strerror or exc))
    # A dump is text; a binary to run cuobjdump on starts with ELF's magic (or holds a NUL early).
    if not head.startswith(b"\x7fELF") and b"\0" not in head:
        with open(path, "r", errors="replace") as fh:
            return fh.read()
    if shutil.which(cuobjdump) is None:
        raise Error(
            "%s is not a res-usage dump and %s is not on PATH; run "
            "`%s -res-usage %s > dump.res` where it is, then pass dump.res"
            % (path, cuobjdump, cuobjdump, path)
        )
    try:
        done = subprocess.run(
            [cuobjdump, "-res-usage", path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise Error("cannot run %s: %s" % (cuobjdump, exc.strerror or exc))
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise Error(
            "%s -res-usage %s failed (%d)%s"
            % (cuobjdump, path, done.returncode, ": " + detail[-1] if detail else "")
        )
    return done.stdout.decode("utf-8", "replace")


def select(kernels, pattern):
    """The kernels whose name matches `pattern`, or all of them when it is None."""
    if pattern is None:
        return dict(kernels)
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise Error("bad --match pattern: %s" % exc)
    return {k: v for k, v in kernels.items() if rx.search(k)}


def spilling(kernels):
    """Those carrying a frame or local traffic, worst first."""
    bad = [(n, r) for n, r in kernels.items() if r["STACK"] or r["LOCAL"]]
    bad.sort(key=lambda kv: (-(kv[1]["STACK"] + kv[1]["LOCAL"]), kv[0]))
    return bad


def tight(kernels, headroom):
    """Those within `headroom` registers of the ceiling, fullest first."""
    near = [(n, r) for n, r in kernels.items() if r["REG"] > REG_MAX - headroom]
    near.sort(key=lambda kv: (-kv[1]["REG"], kv[0]))
    return near


def compare(before, after):
    """What differs between two dumps: kernels only in one, and changed columns for the rest."""
    only_before = sorted(set(before) - set(after))
    only_after = sorted(set(after) - set(before))
    changed = {}
    for name in sorted(set(before) & set(after)):
        delta = {c: (before[name][c], after[name][c])
                 for c in COLUMNS if before[name][c] != after[name][c]}
        if delta:
            changed[name] = delta
    return {"only_before": only_before, "only_after": only_after, "changed": changed}


def report(result, stream):
    """The human-readable form of one run's findings."""
    if "compare" in result:
        cmp = result["compare"]
        for name in cmp["only_before"]:
            print("- %s" % name, file=stream)
        for name in cmp["only_after"]:
            print("+ %s" % name, file=stream)
        for name, delta in cmp["changed"].items():
            cols = " ".join("%s:%d->%d" % (c, a, b) for c, (a, b) in sorted(delta.items()))
            print("~ %s %s" % (name, cols), file=stream)
        if not (cmp["only_before"] or cmp["only_after"] or cmp["changed"]):
            print("identical: %d kernels, no column differs" % result["counts"]["after"],
                  file=stream)
        return
    for name, row in result.get("spilling", []):
        print("spills %s REG:%d STACK:%d LOCAL:%d"
              % (name, row["REG"], row["STACK"], row["LOCAL"]), file=stream)
    for name, row in result.get("tight", []):
        print("tight  %s REG:%d (%d from %d)"
              % (name, row["REG"], REG_MAX - row["REG"], REG_MAX), file=stream)
    print("%d kernels selected of %d" % (result["counts"]["selected"], result["counts"]["total"]),
          file=stream)


def run(argv, stdout=None, stderr=None):
    """Parse `argv`, do the work, and return the exit status."""
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    ap = argparse.ArgumentParser(
        prog="resusage.py",
        description="Per-kernel REG/STACK/SHARED/LOCAL from cuobjdump -res-usage, as assertions.",
    )
    ap.add_argument("paths", nargs="+", metavar="PATH",
                    help="a binary, or a file holding cuobjdump -res-usage output")
    ap.add_argument("--match", metavar="REGEX", help="only kernels whose name matches")
    ap.add_argument("--no-spill", action="store_true",
                    help="fail if any selected kernel has STACK or LOCAL above 0")
    ap.add_argument("--reg-headroom", type=int, metavar="N",
                    help="fail if any selected kernel is within N registers of %d" % REG_MAX)
    ap.add_argument("--compare", action="store_true",
                    help="with two paths, report only what differs between them")
    ap.add_argument("--cuobjdump", default="cuobjdump", metavar="PROG",
                    help="the cuobjdump to run (default: the one on PATH)")
    ap.add_argument("--json", action="store_true", help="write the findings to stdout as JSON")
    ap.add_argument("--json-out", metavar="FILE", help="write the findings to FILE as JSON")
    args = ap.parse_args(argv)

    if args.reg_headroom is not None and args.reg_headroom < 0:
        print("resusage: --reg-headroom must not be negative", file=stderr)
        return 2
    if args.compare and len(args.paths) != 2:
        print("resusage: --compare needs exactly two paths", file=stderr)
        return 2
    if not args.compare and len(args.paths) != 1:
        print("resusage: give one path, or two with --compare", file=stderr)
        return 2

    try:
        dumps = [parse(dump_of(p, args.cuobjdump)) for p in args.paths]
        selected = [select(d, args.match) for d in dumps]
    except Error as exc:
        print("resusage: %s" % exc, file=stderr)
        return 2

    failed = False
    if args.compare:
        result = {
            "compare": compare(selected[0], selected[1]),
            "counts": {"before": len(selected[0]), "after": len(selected[1])},
        }
    else:
        kernels = selected[0]
        result = {
            "counts": {"selected": len(kernels), "total": len(dumps[0])},
            "kernels": kernels,
        }
        if args.no_spill:
            result["spilling"] = spilling(kernels)
            failed = failed or bool(result["spilling"])
        if args.reg_headroom is not None:
            result["tight"] = tight(kernels, args.reg_headroom)
            failed = failed or bool(result["tight"])

    if args.json_out:
        try:
            with open(args.json_out, "w") as fh:
                json.dump(result, fh, indent=2, sort_keys=True, default=list)
                fh.write("\n")
        except OSError as exc:
            print("resusage: cannot write %s: %s" % (args.json_out, exc.strerror or exc),
                  file=stderr)
            return 2
    if args.json:
        json.dump(result, stdout, indent=2, sort_keys=True, default=list)
        stdout.write("\n")
    else:
        report(result, stdout)
    return 1 if failed else 0


def main():
    try:
        return run(sys.argv[1:])
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
