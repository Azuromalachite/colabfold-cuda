#!/usr/bin/env python3
"""Every file that calls a run_flags.h helper must be able to reach that header
through ITS OWN include graph.

The defect this exists for compiles cleanly.  ef2/src/inference.cuh called
`lf::detail::parseNonNegativeDouble` without reaching `run_flags.h` from its own
includes; it built because the only translation unit that includes it, the ef2
driver, happens to include `run_flags.h` first.  Nothing in the header said so,
nothing failed, and the header was one reordered include away from breaking.
PLUMB found it by reading the diff.  This is the check that would have found it.

The rule is reachability, not direct inclusion: a file may legitimately pick the
header up through one of its own includes.  What it may not do is depend on
whoever includes *it* having done so first, because that is the includer's
choice and not a property of the file.

Host-only.  No CUDA, no card, no compiler: it reads source.

  python3 dev/check_flag_helpers.py              # every port
  python3 dev/check_flag_helpers.py af3 ef2      # only these
  python3 dev/check_flag_helpers.py --list       # what is scanned, and what it uses
  python3 dev/check_flag_helpers.py --root DIR   # check that tree instead (tests)

Exit 0 clean, 1 on a finding, 2 if it cannot run (which is not a pass).
"""
import os
import re
import sys

PORTS = ("af3", "af2", "ef2", "bioemu2", "rfd4p", "msap", "mfold", "plm")
PROVIDER = "run_flags.h"

# The helpers run_flags.h declares.  Read from the header itself when it is
# there, so a new helper is covered without editing this list.
FALLBACK = ("parseNonNegativeDouble", "parseUnsignedInt", "parseUnsignedIntSpan",
            "doubleFlag", "intFlag")

_DECL = re.compile(r"\b(?:bool|int|void|double)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_INCLUDE = re.compile(r'(?m)^[ \t]*#[ \t]*include[ \t]*[<"]([^">]+)[>"]')
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def uncomment(text):
    """Comments out.  Keeps string literals: an include path IS one."""
    return _COMMENT.sub(" ", text)


def strip(text):
    """Comments and string literals out: a helper named in a comment or a
    message is not a call.  Never use this before reading includes - it blanks
    the path out of `#include "..."` and every file then looks as though it
    includes nothing, which is a uniform false alarm rather than a quiet one."""
    return _STRING.sub('""', uncomment(text))


def helpers(root):
    path = os.path.join(root, "cpp", "featurise", PROVIDER)
    if not os.path.isfile(path):
        return sorted(FALLBACK)
    with open(path, encoding="utf-8", errors="replace") as fh:
        body = strip(fh.read())
    found = {n for n in _DECL.findall(body) if n in FALLBACK or n.endswith("Flag")}
    return sorted(found or FALLBACK)


def includes(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return _INCLUDE.findall(uncomment(fh.read()))
    except OSError:
        return []


def reaches(path, root, seen=None):
    """Does PROVIDER appear anywhere in this file's own include graph?"""
    if seen is None:
        seen = set()
    real = os.path.realpath(path)
    if real in seen:
        return False
    seen.add(real)
    here = os.path.dirname(path)
    for inc in includes(path):
        if os.path.basename(inc) == PROVIDER:
            return True
        nxt = os.path.normpath(os.path.join(here, inc))
        if os.path.isfile(nxt) and reaches(nxt, root, seen):
            return True
    return False


def scan(root, ports, names):
    use = re.compile(r"\blf::(?:detail::)?(" + "|".join(map(re.escape, names)) + r")\b")
    rows = []
    for port in ports:
        base = os.path.join(root, port)
        if not os.path.isdir(base):
            continue
        for dirpath, _, files in os.walk(base):
            for name in sorted(files):
                if not name.endswith((".cu", ".cuh", ".h")):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    with open(path, encoding="utf-8", errors="replace") as fh:
                        body = strip(fh.read())
                except OSError:
                    continue
                used = sorted(set(use.findall(body)))
                if used:
                    rows.append((os.path.relpath(path, root), used,
                                 reaches(path, root)))
    return rows


def main(argv):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    show = "--list" in argv
    rest = []
    it = iter(argv)
    for a in it:
        if a == "--root":
            root = next(it, None)
            if root is None:
                print("check_flag_helpers: --root needs a directory", file=sys.stderr)
                return 2
        elif a.startswith("--root="):
            root = a[len("--root="):]
        elif not a.startswith("-"):
            rest.append(a)
    if not os.path.isdir(root):
        print("check_flag_helpers: not a directory: %s" % root, file=sys.stderr)
        return 2
    ports = rest or list(PORTS)
    bad = [p for p in ports if p not in PORTS]
    if bad:
        print("check_flag_helpers: not a port: %s" % ", ".join(bad), file=sys.stderr)
        print("  known ports: %s" % ", ".join(PORTS), file=sys.stderr)
        return 2
    if not os.path.isdir(os.path.join(root, "cpp", "featurise")):
        print("check_flag_helpers: cpp/ is empty - run"
              " `git submodule update --init cpp` first", file=sys.stderr)
        return 2

    names = helpers(root)
    rows = scan(root, ports, names)
    if not rows:
        print("check_flag_helpers: no file uses a %s helper in %s -"
              " nothing was checked" % (PROVIDER, ", ".join(ports)), file=sys.stderr)
        return 2

    missing = [r for r in rows if not r[2]]
    if show:
        for path, used, ok in rows:
            print("  %-44s %-8s %s" % (path, "reaches" if ok else "MISSING",
                                       ", ".join(used)))
        print()
    for path, used, _ in missing:
        print("%s: calls %s but %s is not reachable from its own includes"
              % (path, ", ".join("lf::" + u for u in used), PROVIDER))
        print("  add  #include \"<relative path>/cpp/featurise/%s\"  to this file;"
              " it is building on its includer's order" % PROVIDER)
    print("checked %d file(s) against %d helper(s): %d reach %s, %d do not"
          % (len(rows), len(names), len(rows) - len(missing), PROVIDER, len(missing)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
