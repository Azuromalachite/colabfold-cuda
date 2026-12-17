#!/usr/bin/env python3
"""Warm AF3 timings for prepared MSA complexes, with one lock per length and mode."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .bench import STAGES, fold, stop, wait_for
else:
    from bench import STAGES, fold, stop, wait_for


LENGTHS = tuple(range(200, 1401, 200))
LARGE_LENGTHS = (2048, 4096)
TAIL_WIDTHS = {2050: 205, 4097: 241}


def add_length_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--large", action="store_true", help="Check aligned grids at 2048 and 4096 tokens")
    group.add_argument("--tails", action="store_true", help="Check short final chunks at 2050 and 4097 tokens")


def selected_lengths(large=False, tails=False):
    if tails:
        return tuple(TAIL_WIDTHS)
    return LARGE_LENGTHS if large else LENGTHS


def measure(binary, bundle, inputs, n, half, repeats, *, approx=False):
    with TemporaryDirectory(prefix="astra-sweep-") as tmp, ExitStack() as stack:
        path = Path(tmp)
        stream = stack.enter_context((path / "server.log").open("w"))
        cmd = [binary.resolve(), "-", f"--bundle={bundle.resolve()}", "--family=af3",
               "--fold", "--fast", f"--serve={path}"]
        if half:
            cmd.append("--no-fp8")
        if approx:
            cmd.append("--approx")
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        stack.callback(stop, process)
        wait_for(process, path, lambda: "serving" in (path / "server.log").read_text())
        times = []
        for i in range(repeats + 1):
            key = f"{i:04}"
            values, hashes = fold(process, path, key, inputs.resolve(), timeout=2400 if n > 1400 else 600)
            log = (path / f"{key}.log").read_text()
            if f"trunk: {n} tokens, 1024 MSA rows" not in log:
                raise RuntimeError(f"Unexpected token count or MSA depth\n{log[:700]}")
            if i == 0:
                anchor = hashes
            elif hashes != anchor:
                raise RuntimeError(f"Non-repeatable outputs at {n} tokens on call {i}")
            else:
                times.append(values)
        return {"tokens": n, "structure_format": "pdb", "approx": approx, "no_fp8": half, "binary_sha256": sha256(binary.read_bytes()).hexdigest(),
                "input_sha256": sha256((inputs / "model.bin").read_bytes()).hexdigest(),
                "output_sha256": {k: v.hex() for k, v in anchor.items()},
                "timings_ms": times, "median_ms": dict(zip(STAGES, map(median, zip(*times))))}


def report(directory, large=False, tails=False):
    lengths = selected_lengths(large, tails)
    ratios = [[], []]
    print("tokens  ref_ms  default_ms  half_ms  default_x  half_x")
    for n in lengths:
        rows = [json.loads((directory / f"{n}-{arm}.json").read_text())
                for arm in ("ref", "default", "half")]
        if (len({r["input_sha256"] for r in rows}) != 1 or any(r["tokens"] != n for r in rows)
                or [r["no_fp8"] for r in rows] != [False, False, True]
                or rows[1]["binary_sha256"] != rows[2]["binary_sha256"]):
            raise ValueError(f"Inconsistent benchmark inputs or modes at {n}")
        if any(r.get("structure_format", "pdb") != "pdb" for r in rows):
            raise ValueError(f"Expected PDB structures at {n}")
        modes = [r.get("approx", False) for r in rows]
        if n == lengths[0]:
            expected_modes = [False, modes[1], modes[1]]
            if modes[1]:
                print("Both candidate columns use --approx")
        if modes != expected_modes:
            raise ValueError(f"Inconsistent --approx flags at {n}")
        if n == lengths[0]:
            binaries = [r["binary_sha256"] for r in rows]
        if binaries != [r["binary_sha256"] for r in rows]:
            raise ValueError(f"Executable changed at {n}")
        ref, default, half = [r["median_ms"]["total"] for r in rows]
        for col, val in zip(ratios, (default, half)):
            col.append(ref / val)
        print(n, ref, default, half, *(f"{col[-1]:.5f}" for col in ratios))
    if not (large or tails):
        print("geomean", *(f"{geometric_mean(col):.5f}" for col in ratios))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    add_length_options(parser)
    parser.add_argument("--approx", action="store_true", help="enable --approx only for the new binary")
    args = parser.parse_args()
    if args.approx:
        print("Candidate uses --approx")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.results.mkdir(parents=True, exist_ok=True)
    for n in selected_lengths(args.large, args.tails):
        inputs = args.inputs / str(n)
        arms = [("ref", args.ref), ("default", args.new), ("half", args.new)]
        if args.large or args.tails:
            arms = arms[1:] + arms[:1]
        for arm, binary in arms:
            approx = args.approx and arm != "ref"
            result = args.results / f"{n}-{arm}.json"
            if result.exists():
                row = json.loads(result.read_text())
                if (row["binary_sha256"] != sha256(binary.read_bytes()).hexdigest()
                        or row["input_sha256"] != sha256((inputs / "model.bin").read_bytes()).hexdigest()
                        or row.get("structure_format", "pdb") != "pdb"
                        or row.get("approx", False) != approx
                        or len(row["timings_ms"]) != args.repeats):
                    raise ValueError(f"Stale result {result}. Use a fresh results directory.")
                continue
            with ExitStack() as stack:
                if args.lock:
                    import fcntl
                    lock = stack.enter_context(args.lock.open("a"))
                    fcntl.flock(lock, fcntl.LOCK_EX)
                row = measure(binary, args.bundle, inputs, n, arm == "half", args.repeats, approx=approx)
                temp = result.with_suffix(".tmp")
                temp.write_text(json.dumps(row, indent=2) + "\n")
                temp.replace(result)
            print(n, arm, row["median_ms"], flush=True)
    report(args.results, args.large, args.tails)


if __name__ == "__main__":
    main()
