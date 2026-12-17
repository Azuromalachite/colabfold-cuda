#!/usr/bin/env python3
"""Check AF3 request isolation on an eligible H100 protein input with 5 samples."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .bench import collect_hashes, fold, stop, wait_for
else:
    from bench import collect_hashes, fold, stop, wait_for


def explicit_conflict(code, message):
    """Match either flag order without accepting a usage dump or unknown option."""
    return code > 0 and any(
        "--approx" in line and "--exact" in line and
        re.search(r"cannot be combined|incompatible|mutually exclusive|conflict|cannot combine", line, re.I)
        for line in message.splitlines()
    )


def rejected_request(process, path, inputs):
    job = path / "pending"
    job.write_text(f"{inputs}\n--approx\n--exact\n")
    job.rename(path / "conflict.job")
    done = path / "conflict.done"
    wait_for(process, path, done.exists)
    if done.read_text().strip() != "1" or "--exact" not in (path / "conflict.log").read_text():
        raise RuntimeError("Server accepted a conflicting request or failed for another reason")


def check_cold(common, inputs, outputs):
    for mode, expected in outputs.items():
        for count in (1, 2):
            with TemporaryDirectory(prefix="astra-cold-") as tmp:
                paths = [Path(tmp) / str(i) for i in range(count)]
                for path in paths:
                    path.mkdir()
                out = ",".join(str(path / "fold.pdb") for path in paths)
                cmd = [common[0], ",".join([str(inputs)] * count), *common[2:],
                       f"--out={out}", "--recycles=10", "--samples=5", "--seed=0"]
                if mode:
                    cmd.append("--approx")
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if result.returncode:
                    raise RuntimeError((result.stdout + result.stderr)[-1800:])
                for path in paths:
                    if collect_hashes(path) != expected:
                        raise RuntimeError(f"Cold output mismatch for approx={mode}, batch size={count}")
    print("PASS single and two-input prepared batches matched the resident worker")


def check(args, half):
    common = [args.binary.resolve(), "-", f"--bundle={args.bundle.resolve()}", "--family=af3",
              "--fold", "--fast"]
    if half:
        common.append("--no-fp8")
    outputs = {}
    controls = {}
    eligible = args.input.resolve()
    control = args.control.resolve() if args.control else None
    for startup in (False, True):
        with TemporaryDirectory(prefix="astra-approx-") as tmp, ExitStack() as stack:
            path = Path(tmp)
            log = path / "server.log"
            cmd = common + [f"--serve={path}"]
            if startup:
                cmd.append("--approx")
            process = subprocess.Popen(cmd, stdout=stack.enter_context(log.open("w")),
                                       stderr=subprocess.STDOUT)
            stack.callback(stop, process)
            wait_for(process, path, lambda: "serving" in log.read_text())
            jobs = [(eligible, False)]
            if not startup:
                jobs += [(eligible, True), (eligible, False)]
            if control:
                jobs += [(control, False)]
                if not startup:
                    jobs += [(control, True)]
                jobs += [(eligible, not startup)]
            if not startup:
                jobs.append((eligible, False))
            for i, (inputs, request) in enumerate(jobs):
                if not startup and i == len(jobs) - 1:
                    rejected_request(process, path, eligible)
                times, hashes = fold(process, path, f"{i:04}", inputs, approx=request)
                mode = startup or request
                target = controls if inputs == control else outputs
                if hashes != target.setdefault(mode, hashes):
                    raise RuntimeError(f"Output changed for {inputs}, approx={mode}, no_fp8={half}")
                print(f"control={inputs == control} no_fp8={half} startup={startup} "
                      f"request={request} total={times[-1]} ms", flush=True)
    if control:
        if controls[True] != controls[False]:
            raise RuntimeError("The ineligible control changed under --approx")
        if args.cold:
            check_cold(common, control, controls)
        print(f"PASS ineligible control matched across modes in {len(controls[False])} files")
    if outputs[True] == outputs[False]:
        raise RuntimeError("No visible mode change. Check input eligibility and GPU.")
    if args.cold:
        check_cold(common, args.input.resolve(), outputs)
    print(f"PASS repeated default and both opt-ins matched across {len(outputs[True])} files each")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "bundle", "input"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--control", type=Path, help="ineligible prepared input expected to match in both modes")
    parser.add_argument("--cold", action="store_true", help="also check direct and batched prepared inputs")
    args = parser.parse_args()
    if args.control and args.control.resolve() == args.input.resolve():
        parser.error("--control and --input must be distinct")
    print("Output format: PDB + CSV + JSON")
    for flags in (["--exact", "--approx"], ["--approx", "--exact"]):
        conflict = subprocess.run([args.binary.resolve(), "-", "--family=af3", *flags],
                                  capture_output=True, text=True)
        if not explicit_conflict(conflict.returncode, conflict.stderr):
            raise RuntimeError(f"Expected an explicit conflict for {flags}")
    for half in (False, True):
        check(args, half)


if __name__ == "__main__":
    main()
