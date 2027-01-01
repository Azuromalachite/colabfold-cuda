#!/usr/bin/env python3
"""Is this kernel in the binary, and is its flag really off by default? Answers from the object, not the comment.

A header comment saying "default off" is a claim about one macro. The macro that decides is often
an architecture override defined somewhere else, and the two are easy to read as one:

    pairfuse80_i8.cuh:23   "... and M=128 goutTrans80I8M128K (default off)."
    pairfuse80_i8.cuh:57   #define LF_PAIRFUSE80_I8_TRANS_M128_SM89 1
    pairfuse80_i8.cuh:64   #define ..._TRANS_M128_ON (..._TRANS_M128 || ..._TRANS_M128_SM89)

The comment is accurate about its own flag and wrong about the kernel, and a review that quotes the
comment inherits the error. This asks the binary instead.

  python3 dev/tools/defaultcheck.py ./cf-af3 --kernel goutTrans80I8M128K
  python3 dev/tools/defaultcheck.py ./cf-af3 --kernel opmRHad64I4 --expect-absent
  python3 dev/tools/defaultcheck.py ./cf-af3 --flag LF_PAIRFUSE80_I8_TRANS_M128 --source af3/src

--kernel reports whether cuobjdump -symbols finds it in a stock build, with its REG/STACK frame.
Present means compiled in; it does not mean launched, and the tool says so rather than implying it.
--expect-absent turns that into an assertion, for a PR claiming a default build contains nothing.

--flag greps the source for every #define and #ifndef of that name and of <name>_SM<nn> siblings,
and prints them together, so an architecture override cannot sit eleven lines below the comment
without appearing next to it.

Exit 1 if an --expect-absent kernel is present, or an --expect-present one is missing.
"""
import argparse, re, subprocess, sys, pathlib

def symbols(binary, cuobjdump):
    """Parse cuobjdump -res-usage. Raises rather than returning an empty dict, because an empty
    dict from a failed run and one from a clean scan are indistinguishable, and --expect-absent
    would pass on a mistyped path."""
    try:
        r = subprocess.run([cuobjdump, '-res-usage', binary], capture_output=True, text=True, timeout=1800)
    except FileNotFoundError:
        raise SystemExit(f"{cuobjdump}: not found (pass --cuobjdump)")
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{cuobjdump} -res-usage {binary}: timed out")
    if r.returncode != 0:
        raise SystemExit(f"{cuobjdump} -res-usage {binary}: exit {r.returncode}\n{r.stderr.strip()[:400]}")
    found, name, images = {}, None, 0
    for line in r.stdout.splitlines():
        if line.startswith('Fatbin elf code:'): images += 1; continue
        m = re.match(r'\s*Function\s+([_A-Za-z0-9]+)', line)
        if m:
            if name is not None:
                raise SystemExit(f"{binary}: Function {name} has no resource row -- dump truncated?")
            name = m.group(1); continue
        m = re.search(r'REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)', line)
        if m and name:
            found.setdefault(name, []).append(tuple(int(g) for g in m.groups())); name = None
    if name is not None:
        raise SystemExit(f"{binary}: Function {name} has no resource row -- dump truncated?")
    if not found:
        raise SystemExit(f"{binary}: no complete function records in {len(r.stdout)} bytes of output "
                         f"({images} image(s)) -- not a CUDA binary, or cuobjdump produced nothing")
    return found


def flag_defs(root, flag):
    hits = []
    pat = re.compile(r'^\s*#\s*(define|ifndef|if)\s+.*\b(' + re.escape(flag) + r'(_SM\d+\w*|_L4)?)\b')
    for p in sorted(pathlib.Path(root).rglob('*')):
        if p.suffix not in ('.cuh', '.h', '.cu', '.inc') or not p.is_file(): continue
        try: lines = p.read_text(errors='replace').splitlines()
        except OSError: continue
        for i, line in enumerate(lines, 1):
            if pat.match(line) or (flag in line and re.match(r'\s*#\s*define', line)):
                hits.append((str(p), i, line.strip()))
    return hits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('binary', nargs='?')
    ap.add_argument('--kernel', action='append', default=[])
    ap.add_argument('--flag'); ap.add_argument('--source', default='af3/src')
    ap.add_argument('--sm-gates', action='store_true',
                    help='list every SM-count threshold in the source: sm_89 does not name the kernel set')
    ap.add_argument('--expect-absent', action='store_true')
    ap.add_argument('--expect-present', action='store_true')
    ap.add_argument('--cuobjdump', default='cuobjdump')
    a = ap.parse_args()
    if (a.expect_absent or a.expect_present) and not a.kernel:
        sys.exit("--expect-absent/--expect-present need at least one --kernel")
    if not (a.kernel or a.flag or a.sm_gates):
        sys.exit("nothing to do: pass --kernel, --flag or --sm-gates")
    rc = 0

    if a.flag:
        hits = flag_defs(a.source, a.flag)
        if not hits:
            print(f"{a.flag}: no #define found under {a.source}")
        else:
            print(f"{a.flag}: {len(hits)} candidate definition(s) -- read them together")
            print("  (candidates, not a resolution: a guarded default can be overridden by a")
            print("   compiler -D, and file order carries no preprocessing meaning)")
            for f, i, line in hits: print(f"  {f}:{i}  {line[:110]}")
            sibs = {re.search(re.escape(a.flag) + r'(_SM\d+\w*|_L4)', l).group(0)
                    for _, _, l in hits if re.search(re.escape(a.flag) + r'(_SM\d+\w*|_L4)', l)}
            if sibs: print(f"  architecture siblings: {', '.join(sorted(sibs))}")

    if a.sm_gates:
        # a gate, not a sentinel: skip declarations and the sms<=0 / sms=0 initialisation idiom,
        # and ignore thresholds below 8, which are all "is it initialised" tests rather than dispatch
        pat = re.compile(r'\b(sms|smCount\(\))\s*([<>]=?|==|!=)\s*(\d+)')
        skip = re.compile(r'\b(int|static|thread_local)\b.*\bsms\b|\bsms\s*=[^=]')
        by_thr = {}
        for p in sorted(pathlib.Path(a.source).rglob('*')):
            if p.suffix not in ('.cuh', '.h', '.cu', '.inc') or not p.is_file(): continue
            try: lines = p.read_text(errors='replace').splitlines()
            except OSError: continue
            for i, line in enumerate(lines, 1):
                if skip.search(line): continue
                for m in pat.finditer(line):
                    thr = int(m.group(3))
                    if thr < 8: continue
                    by_thr.setdefault(thr, []).append((str(p), i, line.strip()))
        if not by_thr:
            print(f"no SM-count gate found under {a.source}")
        else:
            print(f"SM-count thresholds under {a.source}: {', '.join(str(t) for t in sorted(by_thr))}")
            print("a measurement applies to a card on one side of these, not to an architecture")
            for thr in sorted(by_thr):
                print(f"  {thr} SMs: {len(by_thr[thr])} site(s)")
                for f, i, line in by_thr[thr][:4]: print(f"    {f}:{i}  {line[:100]}")

    if a.kernel:
        if not a.binary: sys.exit("--kernel needs a binary")
        found = symbols(a.binary, a.cuobjdump)
        for k in a.kernel:
            match = {n: v for n, v in found.items() if k in n}
            if match:
                for n, frames in sorted(match.items()):
                    per = "  ".join(f"img{i}:REG:{r} STACK:{st} SHARED:{sh}"
                                    for i, (r, st, sh) in enumerate(frames))
                    print(f"PRESENT  {n}")
                    print(f"         {per}")
                print(f"         compiled in -- this does NOT mean the measured job launched it")
                if a.expect_absent: print(f"FAIL     {k} expected absent"); rc = 1
            else:
                print(f"ABSENT   {k}: not in {a.binary}")
                if a.expect_present: print(f"FAIL     {k} expected present"); rc = 1
    sys.exit(rc)

if __name__ == '__main__':
    main()
