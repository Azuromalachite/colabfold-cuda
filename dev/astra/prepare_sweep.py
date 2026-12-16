#!/usr/bin/env python3
"""Prepare the local AF3 length sweep from the checked-in 5caj MSA."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .sweep import LARGE_LENGTHS, LENGTHS
else:
    from sweep import LARGE_LENGTHS, LENGTHS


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
    parser.add_argument("--large", action="store_true", help="Prepare 8 and 16 copies of a 256-position MSA")
    args = parser.parse_args()
    lengths = LARGE_LENGTHS if args.large else LENGTHS
    width = 256 if args.large else 200
    root = Path(__file__).resolve().parents[2]
    featuriser = root / "cpp/featurise/af3-featurise"
    lines = (root / "fixtures/5caj-a.a3m").read_text().splitlines()
    alignment = list(crop(lines, width))
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for n in lengths:
        target = dest / str(n)
        if target.exists():
            raise FileExistsError(f"Use a new directory to avoid overwriting {target}")
    with TemporaryDirectory(dir=dest) as tmp:
        a3m = Path(tmp) / f"{width}.a3m"
        a3m.write_text("\n".join(alignment) + "\n")
        for n in lengths:
            copies = n // width
            sequence = ":".join([alignment[1]] * copies)
            msas = ",".join([str(a3m)] * copies)
            out = Path(tmp) / str(n)
            subprocess.run([featuriser, out, "--no-weights", "--family=af3",
                            f"--sequence={sequence}", f"--a3m={msas}"], check=True)
        for n in lengths:
            (Path(tmp) / str(n)).rename(dest / str(n))


if __name__ == "__main__":
    main()
