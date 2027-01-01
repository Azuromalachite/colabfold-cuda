#!/usr/bin/env python3
"""Inspect each ELF image in a binary or a saved cuobjdump -res-usage listing.

The dump shows symbol presence and resource counts. Use a launch trace for
execution, and ptxas output for spill loads and stores. A symbol can be a stub.
The ELF image number starts at zero and excludes PTX. --compare compares
literal names and image positions, so changed link order can appear in the diff.

Exit 0 for a report or satisfied assertion, 1 for a failed assertion, 2 for a
bad request or unusable data. Compare is a report, even when there are changes.
"""
import argparse
from collections import Counter, namedtuple
import json
from pathlib import Path
import re
import subprocess
import sys

FIELDS = ("REG", "STACK", "SHARED", "LOCAL")
Row = namedtuple("Row", ("image", "arch", "name") + FIELDS)
FUNCTION = re.compile(r"Function\s*:?\s+([^\s:]+):?")
COLUMN = re.compile(r"\b(REG|STACK|SHARED|LOCAL)\s*:\s*(\d+)(?=\s|$)")


def read_dump(path, tool):
    with path.open("rb") as f:
        head = f.read(4096)
        if not head.startswith(b"\x7fELF") and b"\0" not in head:
            return (head + f.read()).decode()
    proc = subprocess.run([tool, "-res-usage", str(path.resolve())],
                          capture_output=True, text=True, timeout=1800)
    if proc.returncode:
        raise ValueError(f"{tool} exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    return proc.stdout


def parse(text):
    """Read complete, named function rows. Empty Common sections are legitimate."""
    rows, images = [], []
    elf = ptx = common = False
    arch = pending = None

    def finish_image():
        if pending:
            raise ValueError(f"no resource row for {pending}")
        if elf:
            if not arch:
                raise ValueError(f"ELF image {len(images)} has no architecture")
            if not common and (not rows or rows[-1].image != len(images)):
                raise ValueError(f"incomplete ELF image {len(images)}")
            images.append(arch)

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Fatbin "):
            finish_image()
            elf, ptx = line == "Fatbin elf code:", line == "Fatbin ptx code:"
            if not (elf or ptx):
                raise ValueError(f"unknown image at line {line_no}")
            common, arch = False, None
            continue
        if ptx:
            continue
        if pending:
            parts = COLUMN.findall(line)
            if len(parts) != len(FIELDS) or set(dict(parts)) != set(FIELDS):
                raise ValueError(f"no complete resource row for {pending} at line {line_no}")
            values = dict(parts)
            rows.append(Row(len(images), arch, pending, *(int(values[k]) for k in FIELDS)))
            pending = None
        elif re.match(r"arch\s*=", line):
            match = re.fullmatch(r"arch\s*=\s*(sm_\d+[a-z]?)", line)
            if not elf or arch or not match:
                raise ValueError(f"invalid architecture at line {line_no}")
            arch = match[1]
        elif line.startswith("Function"):
            match = FUNCTION.fullmatch(line)
            if not arch or not match:
                raise ValueError(f"invalid or unlabelled function at line {line_no}")
            pending = match[1]
        elif re.match(r"GLOBAL:\s*\d+", line):
            common = True
        elif COLUMN.search(line):
            raise ValueError(f"resource row without a function at line {line_no}")
    finish_image()
    if not rows:
        raise ValueError("no function rows in resource dump")
    return images, rows


def run(args):
    if args.compare and (args.no_frame or args.reg_headroom is not None or
                         args.expect_present or args.expect_absent):
        raise ValueError("--compare cannot be combined with assertions")
    if len(args.paths) != (2 if args.compare else 1):
        raise ValueError("give one file, or two with --compare")
    if args.reg_headroom is not None and not 0 <= args.reg_headroom <= 255:
        raise ValueError("--reg-headroom must be in [0, 255]")
    if (args.expect_present or args.expect_absent) and not (args.match or args.kernel):
        raise ValueError("give --match or --kernel for a presence check")
    if args.kernel == "" or args.match == "":
        raise ValueError("empty symbol query")
    pattern = re.compile(re.escape(args.kernel) if args.kernel else args.match or "")
    groups, images = [], []
    for path in args.paths:
        try:
            archs, rows = parse(read_dump(path, args.cuobjdump))
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        scope = [r for r in rows if args.arch is None or r.arch == args.arch]
        if not scope:
            raise ValueError(f"{path}: no function rows for {args.arch}")
        images.append([(i, a) for i, a in enumerate(archs) if not args.arch or a == args.arch])
        groups.append([r for r in scope if pattern.search(r.name)])
    if not any(groups) and not (args.expect_present or args.expect_absent):
        raise ValueError("no matching functions")
    if args.compare:
        old, new = map(Counter, groups)
        return images, {"removed": list((old-new).elements()),
                        "added": list((new-old).elements())}, False
    rows = groups[0]
    failed = (args.expect_absent and bool(rows)) or (args.expect_present and not rows)
    if args.no_frame or args.reg_headroom is not None:
        if not rows:
            raise ValueError("cannot check resource counts on an empty selection")
        bad = [r for r in rows if (args.no_frame and (r.STACK or r.LOCAL)) or
               (args.reg_headroom is not None and 255 - r.REG < args.reg_headroom)]
        return images, {"selected": rows, "violations": bad}, failed or bool(bad)
    return images, {"selected": rows}, failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+", metavar="FILE")
    p.add_argument("--cuobjdump", default="cuobjdump")
    p.add_argument("--arch", help="only this exact target, e.g. sm_90a")
    names = p.add_mutually_exclusive_group()
    names.add_argument("--match", help="regular expression on raw names")
    names.add_argument("--kernel", help="literal substring of a raw name")
    presence = p.add_mutually_exclusive_group()
    presence.add_argument("--expect-present", action="store_true")
    presence.add_argument("--expect-absent", action="store_true")
    p.add_argument("--no-frame", action="store_true", help="require STACK=LOCAL=0")
    p.add_argument("--reg-headroom", type=int, help="require REG <= 255 minus this count")
    p.add_argument("--compare", action="store_true", help="show removed and added rows")
    p.add_argument("--json", action="store_true")
    p.add_argument("--json-out", type=Path)
    args = p.parse_args(argv)
    try:
        if args.expect_absent and (args.no_frame or args.reg_headroom is not None):
            raise ValueError("an absent function has no resource counts")
        images, report, failed = run(args)
        if args.json or args.json_out:
            data = {k: [r._asdict() for r in v] for k, v in report.items()}
            text = json.dumps(dict(data, images=images, failed=failed), indent=2) + "\n"
            if args.json_out:
                if args.json_out.exists() and any(args.json_out.samefile(x) for x in args.paths):
                    raise ValueError("output file is also an input")
                args.json_out.write_text(text)
            if args.json:
                sys.stdout.write(text)
                return int(failed)
    except (ValueError, OSError, re.error) as exc:
        p.error(str(exc))
    for file, scope in zip(args.paths, images):
        print(file, "ELF images", len(scope), dict(Counter(a for _, a in scope)))
    if args.compare and images[0] != images[1]:
        print("ELF image list changed")
    for tag, rows in report.items():
        print(tag, len(rows))
        if tag == "selected" and "violations" in report:
            continue
        for r in rows:
            print(f"  img{r.image} {r.arch} {r.name}",
                  *(f"{k}:{getattr(r, k)}" for k in FIELDS))
    if failed:
        print("resource assertion failed", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
