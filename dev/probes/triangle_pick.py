#!/usr/bin/env python3
"""Compare unsplit BF16 or FP8 triangle tiles in one resident AF3 or OpenBind-0 binary."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dev.astra.bench import STAGES, fold, stop, wait_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "cf-af3")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--family", choices=["af3", "openbind0"], default="openbind0")
    parser.add_argument("--approx", action="store_true")
    parser.add_argument("--fp8", action="store_true", help="compare FP8 inputs with BF16 output")
    parser.add_argument("--tile", type=int, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not 0 < args.tile < 2**31:
        parser.error("tile must be a positive 32-bit integer")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        parser.error("add the CUDA toolkit bin directory to PATH")
    cuda = Path(nvcc).resolve().parents[1]
    kind = "FP8" if args.fp8 else "BF16"
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        lib = Path(tmp) / "pick.so"
        subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", Path(__file__).with_suffix(".cpp"),
                        f"-I{cuda}/include", f"-L{cuda}/lib64", "-lcublasLt", "-lcudart", "-ldl", "-o", lib],
                       check=True)
        workers = {}
        for arm, tile in (("A", 0), ("B", args.tile)):
            path = Path(tmp) / arm
            path.mkdir()
            log = path / "server.log"
            command = [args.binary.resolve(), "-", f"--bundle={args.bundle.resolve()}", f"--family={args.family}",
                       "--fold", "--fast", f"--serve={path}"]
            if not args.fp8:
                command.append("--no-fp8")
            if args.approx:
                command.append("--approx")
            proc = subprocess.Popen(command, stdout=stack.enter_context(log.open("w")), stderr=subprocess.STDOUT,
                                    env=dict(os.environ, LD_PRELOAD=str(lib), ASTRA_TRI_TILE=str(tile), ASTRA_TRI_INPUT=kind))
            stack.callback(stop, proc)
            workers[arm] = proc, path
            wait_for(proc, path, lambda: "serving" in log.read_text())
        results = {"A": [], "B": []}
        plans = {}
        order = "BAABABBA" if args.reverse else "ABBABAAB"
        for i, arm in enumerate("AB" + order):
            proc, path = workers[arm]
            try:
                times, hashes = fold(proc, path, str(i), args.input.resolve(), wall=True,
                                     openbind=args.family == "openbind0")
            except RuntimeError:
                detail = path / f"{i}.log"
                print(detail.read_text()[-1500:] if detail.exists() else "", file=sys.stderr)
                raise
            if i == 0:
                reference = hashes
            if hashes != reference:
                raise RuntimeError(f"Output changed on request {i} in {arm}")
            if i < 2:
                text = (path / f"{i}.log").read_text()
                matches = re.findall(r"triangle_pick width=(\d+) pitch=(\d+) tile=(\d+)", text)
                if len(matches) != 1:
                    raise RuntimeError(f"Expected one {kind} triangle plan in {arm}, found {matches}")
                plans[arm] = matches[0]
                print(arm, "width, pitch, tile", plans[arm], flush=True)
                if i and (plans["A"][:2] != plans["B"][:2] or int(plans["B"][2]) != args.tile or
                          plans["A"] == plans["B"]):
                    raise RuntimeError("Need distinct tiles for the same shape")
            else:
                results[arm].append(times)
        print(f"{len(reference)} files matched on all 10 requests, order {order}")
        print("stage             stock ms   trial ms   saved ms")
        for stage, a, b in zip((*STAGES, "wall"), zip(*results["A"]), zip(*results["B"])):
            x, y = statistics.mean(a), statistics.mean(b)
            print(f"{stage:<16} {x:9.2f} {y:10.2f} {x-y:10.2f}")


if __name__ == "__main__":
    main()
