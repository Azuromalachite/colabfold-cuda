#!/usr/bin/env python3
"""Compare warm AF3 forwards on a prepared complex. See TECHNIQUES.md."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time


STAGES = ("trunk", "diffusion", "confidence", "total")
FOLD = re.compile(
    r"fold 1: trunk ([\d.]+) ms \(11 passes\), diffusion ([\d.]+) ms "
    r"\(200 steps x 5\), confidence ([\d.]+) ms, total ([\d.]+) ms"
)
OB_FOLD = re.compile(FOLD.pattern.replace("11 passes", "4 passes"))


def wait_for(process, path, ready, timeout=600):
    deadline = time.monotonic() + timeout
    while not ready():
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"Server exited or timed out waiting for {path.name}\n"
                               + (path / "server.log").read_text()[-2000:])
        time.sleep(.002)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def fold(process, path, key, inputs, timeout=600, *, approx=False, wall=False, openbind=False):
    output = path / key
    output.mkdir()
    job = path / "pending"
    flags = "--approx\n" if approx else ""
    recycles, seed = (3, 1) if openbind else (10, 0)
    job.write_text(f"{inputs}\n--out={output}/fold.pdb\n--recycles={recycles}\n--samples=5\n--seed={seed}\n{flags}")
    start = time.monotonic() if wall else None
    job.rename(path / f"{key}.job")
    done = path / f"{key}.done"
    wait_for(process, path, done.exists, timeout)
    elapsed = (time.monotonic() - start) * 1000 if wall else None
    log = (path / f"{key}.log").read_text()
    match = (OB_FOLD if openbind else FOLD).search(log)
    if done.read_text().strip() != "0" or not match or re.search(r"\b(nan|inf)\b", log, re.I):
        raise RuntimeError(f"Invalid forward or protocol mismatch\n{log[-1800:]}")
    times = tuple(map(float, match.groups()))
    return times + ((elapsed,) if wall else ()), collect_hashes(output)


def collect_hashes(output):
    files = {f.name: f for f in output.iterdir() if f.suffix in (".pdb", ".csv", ".json")}
    expected = {"fold_ranking_scores.csv"}
    for suffix in [""] + [f"_sample{i}" for i in range(5)]:
        for ext in (".pdb", "_confidences.json", "_summary_confidences.json"):
            expected.add("fold" + suffix + ext)
    if not expected.issubset(files):
        raise RuntimeError(f"Missing files {sorted(expected - files.keys())}")
    hashes = {}
    for name, file in files.items():
        if not file.stat().st_size:
            raise RuntimeError(f"Empty {name}")
        hashes[name] = sha256(file.read_bytes()).digest()
        file.unlink()
    return hashes


def compare(args, half):
    order = args.order
    wall = getattr(args, "wall", False)
    stages = STAGES + (("client",) if wall else ())
    print("Output format: PDB + CSV + JSON")
    print("--no-fp8" if half else "default", *stages, "(ms)", flush=True)
    with TemporaryDirectory(prefix="astra-") as tmp, ExitStack() as stack:
        processes = {}
        for arm, binary in zip("AB", (args.ref, args.new)):
            path = Path(tmp) / arm
            path.mkdir()
            log = path / "server.log"
            stream = stack.enter_context(log.open("w"))
            command = [binary.resolve(), "-", f"--bundle={args.bundle.resolve()}",
                       "--family=af3", "--fold", "--fast", f"--serve={path}"]
            if half:
                command.append("--no-fp8")
            if arm == "B" and getattr(args, "approx", False):
                command.append("--approx")
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            stack.callback(stop, process)
            processes[arm] = process
            wait_for(process, path, lambda: "serving" in log.read_text())

        samples = {"A": [], "B": []}
        anchor = None
        for i, arm in enumerate(order * (args.blocks + 1)):
            times, hashes = fold(processes[arm], Path(tmp) / arm, f"{i:04}", args.input.resolve(), wall=wall)
            if anchor is None:
                anchor = hashes
            if not args.timing_only and hashes != anchor:
                changed = sorted(k for k in anchor.keys() | hashes.keys() if anchor.get(k) != hashes.get(k))
                raise RuntimeError(f"Output mismatch on call {i} ({arm}) in {changed}")
            print("warmup" if i < 4 else "timed", i, arm, *times, flush=True)
            if i >= 4:
                samples[arm].append(times)
        a, b = ([median(col) for col in zip(*samples[arm])] for arm in "AB")
        print("median A", *(f"{v:.2f}" for v in a))
        print("median B", *(f"{v:.2f}" for v in b))
        print("A/B", *(f"{x/y:.5f}x" for x, y in zip(a, b)))
        for j in (0, 1, 3, 4) if wall else (0, 1, 3):
            saved = []
            for k in range(0, 2 * args.blocks, 2):
                saved.append(sum(samples["A"][i][j] - samples["B"][i][j] for i in (k, k + 1)) / 2)
            print(stages[j], "ms saved per block", *(f"{v:+.2f}" for v in saved))
        print("Timing only" if args.timing_only else f"{len(anchor)} files matched on every call")
        return a[3], b[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ref", "new", "bundle", "input"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=3, help="timed blocks after one warmup block")
    parser.add_argument("--order", choices=("ABBA", "BAAB"), default="ABBA")
    parser.add_argument("--wall", action="store_true",
                        help="also report submission through worker completion, excluding output hashing")
    parser.add_argument("--timing-only", action="store_true", help="allow differing output bytes")
    parser.add_argument("--approx", action="store_true", help="enable --approx only for the new binary")
    args = parser.parse_args()
    if args.approx:
        print("Candidate uses --approx")
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    baseline, default = compare(args, False)
    _, half = compare(args, True)
    print(f"A default / B total time   default {baseline/default:.5f}x   --no-fp8 {baseline/half:.5f}x")


if __name__ == "__main__":
    main()
