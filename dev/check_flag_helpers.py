#!/usr/bin/env python3
"""Check that each source using an lf flag helper can include run_flags.h.

An ef2 driver included run_flags.h before inference.cuh. This hid a missing
include in inference.cuh until the include order changed (#2241). Starting
the search at each file allows a real transitive include while catching a
dependency on the driver. Follow literal paths relative to the including
file. This source check does not evaluate preprocessor conditions.

  python3 dev/check_flag_helpers.py              # every port
  python3 dev/check_flag_helpers.py af3 ef2      # only these
  python3 dev/check_flag_helpers.py --list       # what is scanned, and what it uses
  python3 dev/check_flag_helpers.py --root DIR   # check that tree instead (tests)

Exit 0 if clean, 1 on a finding, 2 if the check could not run.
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
_COMMENT = re.compile(r'("(?:[^"\\\n]|\\.)*")|//[^\n]*|/\*.*?\*/', re.S)
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def uncomment(text):
    # Preserve include paths and quoted strings such as "https://...".
    return _COMMENT.sub(lambda m: m.group(1) or " ", text)


def strip(text):
    return _STRING.sub('""', uncomment(text))


def helpers(header):
    with open(header, encoding="utf-8", errors="replace") as fh:
        found = {n for n in _DECL.findall(strip(fh.read())) if n in FALLBACK or n.endswith("Flag")}
    return sorted(found or FALLBACK)


def reaches(path, provider):
    """Follow only existing files and compare against the real cpp header."""
    seen = set()
    pending = [path]
    while pending:
        here = os.path.realpath(pending.pop())
        if here == provider:
            return True
        if here in seen:
            continue
        seen.add(here)
        with open(here, encoding="utf-8", errors="replace") as fh:
            for inc in _INCLUDE.findall(uncomment(fh.read())):
                target = os.path.join(os.path.dirname(here), inc)
                if os.path.isfile(target):
                    pending.append(target)
    return False


def scan(root, ports, names, provider):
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
                with open(path, encoding="utf-8", errors="replace") as fh:
                    body = strip(fh.read())
                used = sorted(set(use.findall(body)))
                if used:
                    rows.append((os.path.relpath(path, root), used,
                                 reaches(path, provider)))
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
        elif a == "--list":
            continue
        elif a.startswith("-"):
            print("check_flag_helpers: unknown option %s" % a, file=sys.stderr)
            return 2
        else:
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
    provider = os.path.realpath(os.path.join(root, "cpp", "featurise", PROVIDER))
    if not os.path.isfile(provider):
        print("check_flag_helpers: cannot find cpp/featurise/run_flags.h. Run"
              " `git submodule update --init cpp` first", file=sys.stderr)
        return 2

    try:
        names = helpers(provider)
        rows = scan(root, ports, names, provider)
    except OSError as error:
        print("check_flag_helpers: %s" % error, file=sys.stderr)
        return 2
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
        print("  add  #include \"<relative path>/cpp/featurise/%s\"  to this file" % PROVIDER)
    print("checked %d file(s) against %d helper(s): %d reach %s, %d do not"
          % (len(rows), len(names), len(rows) - len(missing), PROVIDER, len(missing)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
