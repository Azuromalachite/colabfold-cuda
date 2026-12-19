#!/usr/bin/env python3
"""Prepare the local AF3 length sweep from the checked-in 5caj MSA."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .sweep import TAIL_WIDTHS, add_length_options, selected_lengths
else:
    from sweep import TAIL_WIDTHS, add_length_options, selected_lengths


def crop(lines, width=200):
    # A3M lowercase insertions do not consume query positions.
    columns = re.compile(rf"(?:[a-z]*[^a-z]){{{width}}}")
    for line in lines:
        if line.startswith(">"):
            yield line
        else:
            match = columns.match(line)
            if not match:
                raise ValueError(f"Expected at least {width} aligned positions per sequence")
            yield match[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--family", choices=["af3", "openbind0"], default="af3")
    add_length_options(parser)
    args = parser.parse_args()
    lengths = selected_lengths(args.large, args.tails)
    root = Path(__file__).resolve().parents[2]
    featuriser = root / "cpp/featurise/af3-featurise"
    lines = (root / "fixtures/5caj-a.a3m").read_text().splitlines()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for n in lengths:
        target = dest / str(n)
        if target.exists():
            raise FileExistsError(f"Use a new directory to avoid overwriting {target}")
    with TemporaryDirectory(dir=dest) as tmp:
        queries = {}
        for n in lengths:
            width = TAIL_WIDTHS[n] if args.tails else (256 if args.large else 200)
            a3m = Path(tmp) / f"{width}.a3m"
            if width not in queries:
                alignment = list(crop(lines, width))
                queries[width] = alignment[1]
                a3m.write_text("\n".join(alignment) + "\n")
            copies, remainder = divmod(n, width)
            if remainder:
                raise ValueError(f"{n} tokens cannot be prepared with width {width}")
            sequence = ":".join([queries[width]] * copies)
            msas = ",".join([str(a3m)] * copies)
            out = Path(tmp) / str(n)
            subprocess.run([featuriser, out, "--no-weights", f"--family={args.family}",
                            f"--sequence={sequence}", f"--a3m={msas}"], check=True)
        for n in lengths:
            (Path(tmp) / str(n)).rename(dest / str(n))


if __name__ == "__main__":
    main()
