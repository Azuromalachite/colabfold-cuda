#!/usr/bin/env python3
"""Warm AF3 timings for prepared MSA complexes, with one lock per length and mode."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isfinite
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


def finish_server(process, path):
    """Allow the worker to flush profiling buffers after the last measured call."""
    pending = path / "quit.pending"
    pending.write_text("quit\n")
    pending.rename(path / "quit.job")
    code = process.wait(timeout=45)
    if code:
        raise RuntimeError(f"Worker exited with status {code} during shutdown\n"
                           + (path / "server.log").read_text()[-2000:])


def measure(binary, bundle, inputs, n, half, repeats, *, approx=False, family="af3"):
    with TemporaryDirectory(prefix="astra-sweep-") as tmp, ExitStack() as stack:
        path = Path(tmp)
        stream = stack.enter_context((path / "server.log").open("w"))
        cmd = [binary.resolve(), "-", f"--bundle={bundle.resolve()}", f"--family={family}",
               "--fold", "--fast", f"--serve={path}"]
        if half:
            cmd.append("--no-fp8")
        if approx:
            cmd.append("--approx")
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        stack.callback(stop, process)
        wait_for(process, path, lambda: "serving" in (path / "server.log").read_text())
        openbind = family == "openbind0"
        times = []
        for i in range(repeats + 1):
            key = f"{i:04}"
            values, hashes = fold(process, path, key, inputs.resolve(), timeout=2400 if n > 1400 else 600,
                                 wall=openbind, openbind=openbind)
            log = (path / f"{key}.log").read_text()
            if f"trunk: {n} tokens, 1024 MSA rows" not in log:
                raise RuntimeError(f"Unexpected token count or MSA depth\n{log[:700]}")
            if i == 0:
                anchor = hashes
            elif hashes != anchor:
                raise RuntimeError(f"Non-repeatable outputs at {n} tokens on call {i}")
            else:
                times.append(values)
        finish_server(process, path)
        stages = STAGES + (("wall",) if openbind else ())
        return {"family": family, "tokens": n, "structure_format": "pdb", "approx": approx, "no_fp8": half, "binary_sha256": sha256(binary.read_bytes()).hexdigest(),
                "input_sha256": sha256((inputs / "model.bin").read_bytes()).hexdigest(),
                "output_sha256": {k: v.hex() for k, v in anchor.items()},
                "timings_ms": times, "median_ms": dict(zip(stages, map(median, zip(*times))))}


def arms_for(approx=False, both=False):
    arms = [("ref", False, False), ("default", False, approx), ("half", True, approx)]
    if both:
        arms += [("approx-default", False, True), ("approx-half", True, True)]
    return arms


def check_summary(summary, large, tails):
    if summary is not None and (large or tails or not summary.strip() or len(summary.splitlines()) != 1):
        raise ValueError("A title requires the seven standard lengths and one line of text")


def report(directory, large=False, tails=False, *, summary=None, family="af3"):
    check_summary(summary, large, tails)
    lengths = selected_lengths(large, tails)
    both = summary is not None
    arms = arms_for(both=both)
    ratios = [[] for _ in arms[1:]]
    columns = [name.replace("-", "_") for name, _, _ in arms]
    print("  ".join(["tokens"] + [c + "_ms" for c in columns] + [c + "_x" for c in columns[1:]]))
    for n in lengths:
        rows = [json.loads((directory / f"{n}-{name}.json").read_text()) for name, _, _ in arms]
        if (len({r["input_sha256"] for r in rows}) != 1 or any(r["tokens"] != n for r in rows)
                or [r["no_fp8"] for r in rows] != [half for _, half, _ in arms]
                or len({r["binary_sha256"] for r in rows[1:]}) != 1):
            raise ValueError(f"Inconsistent benchmark inputs or modes at {n}")
        if any(r.get("structure_format", "pdb") != "pdb" for r in rows):
            raise ValueError(f"Expected PDB structures at {n}")
        modes = [r.get("approx", False) for r in rows]
        if n == lengths[0]:
            binaries = [r["binary_sha256"] for r in rows]
            if not both and modes[1]:
                arms = arms_for(approx=True)
                print("Both candidate columns use --approx")
        if modes != [approx for _, _, approx in arms]:
            raise ValueError(f"Inconsistent --approx flags at {n}")
        if binaries != [r["binary_sha256"] for r in rows]:
            raise ValueError(f"Executable changed at {n}")
        if any(r.get("family", "af3") != family for r in rows):
            raise ValueError(f"Inconsistent benchmark family at {n}")
        metric = "wall" if family == "openbind0" else "total"
        times = [r["median_ms"][metric] for r in rows]
        if not all(isfinite(t) and t > 0 for t in times):
            raise ValueError(f"Invalid timing at {n}")
        for column, value in zip(ratios, times[1:]):
            column.append(times[0] / value)
        print(n, *times, *(f"{col[-1]:.5f}" for col in ratios))
    if not (large or tails):
        means = list(map(geometric_mean, ratios))
        print("geomean", *(f"{gm:.5f}" for gm in means))
        if both:
            model = "OB0" if family == "openbind0" else "AF3"
            print(f"{model} geomean {means[0]:.2f}x 8-bit, {means[1]:.2f}x 16-bit "
                  f"(approx {means[2]:.2f}x, {means[3]:.2f}x): {summary.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--family", choices=["af3", "openbind0"], default="af3",
                        help="OpenBind-0 uses seed 1, three recycles and warm wall time")
    parser.add_argument("--repeats", type=int)
    add_length_options(parser)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--title", metavar="SUMMARY", help="measure all four modes and print a performance commit title")
    modes.add_argument("--approx", action="store_true", help="enable --approx only for the new binary")
    args = parser.parse_args()
    try:
        check_summary(args.title, args.large, args.tails)
    except ValueError as exc:
        parser.error(str(exc))
    if args.approx:
        print("Candidate uses --approx")
    if args.repeats is None:
        args.repeats = 2 if args.family == "openbind0" else 3
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.results.mkdir(parents=True, exist_ok=True)
    for n in selected_lengths(args.large, args.tails):
        inputs = args.inputs / str(n)
        arms = arms_for(args.approx, args.title is not None)
        if args.large or args.tails:
            arms = arms[1:] + arms[:1]
        for arm, half, approx in arms:
            binary = args.ref if arm == "ref" else args.new
            result = args.results / f"{n}-{arm}.json"
            if result.exists():
                row = json.loads(result.read_text())
                if (row["binary_sha256"] != sha256(binary.read_bytes()).hexdigest()
                        or row["input_sha256"] != sha256((inputs / "model.bin").read_bytes()).hexdigest()
                        or row.get("structure_format", "pdb") != "pdb"
                        or row.get("family", "af3") != args.family
                        or row.get("approx", False) != approx
                        or len(row["timings_ms"]) != args.repeats):
                    raise ValueError(f"Stale result {result}. Use a fresh results directory.")
                continue
            with ExitStack() as stack:
                if args.lock:
                    import fcntl
                    lock = stack.enter_context(args.lock.open("a"))
                    fcntl.flock(lock, fcntl.LOCK_EX)
                row = measure(binary, args.bundle, inputs, n, half, args.repeats, approx=approx, family=args.family)
                temp = result.with_suffix(".tmp")
                temp.write_text(json.dumps(row, indent=2) + "\n")
                temp.replace(result)
            print(n, arm, row["median_ms"], flush=True)
    report(args.results, args.large, args.tails, summary=args.title, family=args.family)


if __name__ == "__main__":
    main()
