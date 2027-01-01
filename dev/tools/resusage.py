#!/usr/bin/env python3
"""Per-kernel register, stack and local-memory frames from `cuobjdump -res-usage`, as assertions.

Pull requests state "0 spills", "zero-scratch" or "nothing else moved" in their descriptions, and
checking any of it today means running `cuobjdump -res-usage` by hand and reading a few thousand
lines. This turns the same output into a check that fails.

**Whether a frame costs measurable time is an open question, and this tool does not answer it.** It
is being measured in colabfold-agents#127 and the evidence is not in: a 4090 census first put the
spilling kernels at ~0% of a fold and was then corrected by its own author, an A100 run found a
frame-carrying kernel at 37% of a fold on the default path at 1,000 tokens, and the per-launch
comparison that looked like it settled the cost does not settle it, because both arms carry the same
frame and a constant cost cancels in their difference. Read the thread; do not read a verdict here.

What is not in doubt is narrower, and is what the assertions are for. `STACK != 0` marks a kernel at
the edge of its register budget, and a change that moves a frame has moved something its author may
not have intended: that is a reproducibility question, not a speed one. A blanket `--no-frame` over
a whole binary is wrong either way - `goutTrans80I8M128K<0>` carries its 8-byte frame **by design**,
capped at `REG:128` for occupancy, and FASTER.md #947 measured that cap buying 0.8 to 1.0% of trunk
time on a 4090, where the default sibling takes `REG:168` and spills nothing. Point `--no-frame` at
the family a change touches, to hold a property its author stated in their own description, and
prefer `--compare` when the question is whether a change stayed where it meant to.

  python3 dev/tools/resusage.py ./cf-af3 --no-frame                # STACK == 0 and LOCAL == 0
  python3 dev/tools/resusage.py ./cf-af3 --match 'f8w12|chernoff'    # one family's frames
  python3 dev/tools/resusage.py ./cf-ef2 --match ef2tr12 --no-frame --reg-headroom 8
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
whether a kernel fits the per-block budget, and `--no-frame` passing is not that claim. Pin a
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

# A kernel in an anonymous namespace carries its translation unit in its mangled name,
# hashes and all.  The real shape on this tree is
#
#   _ZN12sparsegrid8051_GLOBAL__N__59965a77_18_sparsegrid80_tu_cu_f38563ac14sparseFlash80K...
#              ^^       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#              |        one Itanium component of that many characters: _GLOBAL__N__, a
#              |        hash, the TU's name and a second hash
#              its length, 51 here
#
# Both hashes move when a TU is added, renamed or built from another path, so comparing
# two dumps reports every such kernel once as removed and once as added - which reads as
# a gate leaking, in exactly the pull requests where --compare is worth running, since
# those are the ones that add a TU.  HOMIE measured 304 such phantoms on #2237 against
# its base and nearly filed it against the author twice (#2226).
#
# The substitution reads the component's own length prefix and replaces the whole
# component, rather than matching the first hash alone: a regexp for _GLOBAL__N__<hash>_
# leaves the TU name, the second hash and - worse - the now-wrong length prefix in place,
# so two dumps still differ.  Done in parse(), so both arms of a comparison get the
# identical rule; a normalisation applied to one side only turns every affected kernel
# into an added/removed pair, which is the very thing it is meant to prevent.
_COLS = re.compile(r"\b(REG|STACK|SHARED|LOCAL)\s*:\s*(\d+)")
COLUMNS = ("REG", "STACK", "SHARED", "LOCAL")


class Error(Exception):
    """A usage or parsing failure that should reach the user as one line."""


_ANON_START = "_GLOBAL__N__"
# nvcc also derives host-side component names from its temporary file:
# tmpxft_<hex8>_<hex8>_<n>_<basename>_cpp1_ii_<hex8>.  Those three hex groups move
# between builds of identical source exactly as the anonymous-namespace hashes do -
# HOMIE measured them among the 304 phantoms on #2226 - while <basename> does not and
# is what tells two translation units apart.  Same treatment, same reason.
_TU_START = "tmpxft_"
# Only the hashes move between builds; the translation unit's name inside the component
# does not, and it is what tells two anonymous namespaces apart.  Replacing the whole
# component with one token merges a kernel of the same name in a DIFFERENT TU - ORBIT's
# collision, raised on #2226 - so the hashes alone are replaced, and with a run of the
# SAME LENGTH so that the component's Itanium length prefix stays true and the name
# remains well formed.
_HASH = re.compile(r"(?<=_)[0-9a-f]{8}(?=_|$)")
_HASH_AS = "XXXXXXXX"


def normalise(name):
    """Replace each anonymous-namespace component of a mangled name with a fixed token.

    The length prefix cannot be found by looking backwards from _GLOBAL__N__: in
    _ZN12sparsegrid8051_GLOBAL__N__... the digits before it are "8051", of which only
    "51" is the length and "80" is the tail of the namespace sparsegrid80.  Taking all
    four swallows the rest of the name - including the kernel's own - and makes two
    DIFFERENT kernels compare equal, which is worse than the phantom it fixes.

    So the components are read left to right, each as <length><that many characters>,
    and a component is replaced only when it begins with _GLOBAL__N__.  Anything that
    does not parse as a component sequence is returned unchanged.
    """
    if _ANON_START not in name and _TU_START not in name:
        return name
    out = []
    i = 0
    while i < len(name):
        j = i
        while j < len(name) and name[j].isdigit():
            j += 1
        if j == i:                      # not a length prefix: copy one character on
            out.append(name[i])
            i += 1
            continue
        width = int(name[i:j])
        end = j + width
        if end > len(name):             # not a component after all
            out.append(name[i:])
            break
        part = name[j:end]
        if part.startswith(_ANON_START) or part.startswith(_TU_START):
            out.append(name[i:j] + _HASH.sub(_HASH_AS, part))
        else:
            out.append(name[i:end])
        i = end
    return "".join(out)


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
    return _renamed(out)


def _renamed(out):
    """Apply normalise() to the keys, except where it would merge two of them.

    ORBIT on #2226: one dump can hold two names whose translation unit text is the
    same and whose hashes differ.  Normalising both gives one key, the second set of
    columns overwrites the first through the max-merge, and a kernel disappears -
    which is the same class of fault as the phantom this normalisation exists to
    remove, in the opposite direction.  A collision is rarer than a phantom but it is
    silent, so the colliding group keeps its raw names: those may still read as
    changed across builds, which is the lesser harm and a visible one.
    """
    groups = {}
    for raw in out:
        groups.setdefault(normalise(raw), []).append(raw)
    renamed = {}
    for norm, raws in groups.items():
        if len(raws) == 1:
            renamed[norm] = out[raws[0]]
        else:
            for raw in raws:
                renamed[raw] = out[raw]
    return renamed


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


def framed(kernels):
    """Those failing `STACK == 0 and LOCAL == 0`, largest frame first.

    That predicate, literally, is what --no-frame asserts: it says a kernel
    carries no stack frame and no local traffic, and it says nothing about
    speed.  The name is the predicate rather than a word for its consequences,
    because what a frame costs is not settled (see above).
    """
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
    for name, row in result.get("framed", []):
        print("frame  %s REG:%d STACK:%d LOCAL:%d"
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
    ap.add_argument("--no-frame", action="store_true",
                    help="fail unless every selected kernel has STACK == 0 and LOCAL == 0")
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
        if not selected[0] and not selected[1]:
            # Two empty sides match, and "identical" is the one answer that cannot be
            # wrong - which is what makes it worthless.  HOMIE hit this while testing
            # this tool: a run that passed extracted name lists instead of dumps found
            # no records and reported 0 differences.  Neither a pass nor a failure.
            print("resusage: nothing to compare; neither side holds a kernel"
                  " (wrong input, or --match selected none)", file=stderr)
            return 2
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
        if args.no_frame:
            result["framed"] = framed(kernels)
            failed = failed or bool(result["framed"])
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
