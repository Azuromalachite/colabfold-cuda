#!/usr/bin/env python3
"""Prepare the local AF3 length sweep from the checked-in 5caj MSA."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .sweep import LENGTHS
else:
    from sweep import LENGTHS


def crop(lines):
    # A3M lowercase insertions do not consume query positions.
    columns = re.compile(r"(?:[a-z]*[^a-z]){200}")
    for line in lines:
        if line.startswith(">"):
            yield line
        else:
            match = columns.match(line)
            if not match:
                raise ValueError("Expected at least 200 aligned positions per sequence")
            yield match[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    featuriser = root / "cpp/featurise/af3-featurise"
    lines = (root / "fixtures/5caj-a.a3m").read_text().splitlines()
    alignment = list(crop(lines))
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for n in LENGTHS:
        target = dest / str(n)
        if target.exists():
            raise FileExistsError(f"Use a new directory to avoid overwriting {target}")
    with TemporaryDirectory(dir=dest) as tmp:
        a3m = Path(tmp) / "200.a3m"
        a3m.write_text("\n".join(alignment) + "\n")
        for n in LENGTHS:
            copies = n // 200
            sequence = ":".join([alignment[1]] * copies)
            msas = ",".join([str(a3m)] * copies)
            out = Path(tmp) / str(n)
            subprocess.run([featuriser, out, "--no-weights", "--family=af3",
                            f"--sequence={sequence}", f"--a3m={msas}"], check=True)
        for n in LENGTHS:
            (Path(tmp) / str(n)).rename(dest / str(n))


if __name__ == "__main__":
    main()
