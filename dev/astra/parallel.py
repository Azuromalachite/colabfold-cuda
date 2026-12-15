#!/usr/bin/env python3
"""Build independent AF3 patches concurrently. Benchmark each as soon as it links."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, SimpleQueue
from pathlib import Path
import os
import shutil
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("build.sh", "af3/src", "af2/src", "ef2/src", "plm", "bioemu2/src",
           "msap/src", "mfold/src", "rfd4p/src", "omm/relax")


def revision(repo, name):
    return sp.check_output(["git", "rev-parse", "--verify", "--end-of-options", name],
                           cwd=repo, text=True).strip()


def archive(repo, commit, dest, *paths):
    dest.mkdir()
    with sp.Popen(["git", "archive", commit, *paths], cwd=repo, stdout=sp.PIPE) as git:
        sp.run(["tar", "xf", "-", "-C", dest], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError(f"git archive failed for {commit}")


def build(base, name, patch):
    folder = base.parent / name
    shutil.copytree(base, folder)
    (folder / "idea.patch").write_bytes(patch)
    # git apply from inside another checkout can silently skip paths.
    env = dict(os.environ, TMPDIR=str(folder / "tmp"), GIT_CEILING_DIRECTORIES=str(folder.parent))
    (folder / "tmp").mkdir()
    with (folder / "build.log").open("w") as log:
        for cmd in (["git", "apply", "idea.patch"], ["bash", "build.sh", "af3"]):
            sp.run(cmd, cwd=folder, env=env, stdout=log, stderr=sp.STDOUT, check=True)
    return folder


def summary(log):
    ratios = [line.split()[-1] for line in log.read_text().splitlines() if line.startswith("A/B ")]
    if len(ratios) != 2:
        raise ValueError(f"missing same-mode ratios in {log}")
    return f"same-mode A/B    default {ratios[0]}    --no-fp8 {ratios[1]}"


def native_hopper(text):
    # -arch=sm_90a also runs cicc for compute_90 PTX. The throwaway
    # benchmark binary runs only on this GPU. Keep its stamp distinct.
    flags = 'archflags="-arch=$arch"'
    if text.count(flags) != 1:
        raise RuntimeError("check build.sh architecture flags before using --hopper-only")
    return text.replace(flags, '''[ "$arch" = sm_90a ] || { echo "--hopper-only requires Hopper" >&2; exit 1; }
archflags="-gencode=arch=compute_90a,code=sm_90a"
arch="sm_90a-bench"''')


def seed_host(base):
    # build.sh checks these stamps against the patched sources in each
    # worker. Copy files, never link mutable outputs into the checkout.
    for relative in ("cpp/featurise/featurise", "cpp/featurise/standalone.o",
                     "cpp/rfd4p/featurise/rfd4p-featurise"):
        binary = ROOT / relative
        stamp = ROOT / (relative + ".stamp")
        if not binary.is_file() or not stamp.is_file():
            continue
        target = base / relative
        if target.parent.is_dir():
            shutil.copy2(stamp, str(target) + ".stamp")
            shutil.copy2(binary, target)


def trials(futures, inputs):
    # Collect completions while the GPU is busy. Give new builds their first
    # measurement before rotating through the remaining inputs.
    ready = SimpleQueue()
    for task in futures:
        task.add_done_callback(ready.put)
    pending = len(futures)
    extra = deque()
    while pending or extra:
        try:
            task = ready.get(block=not extra)
        except Empty:
            task, index = extra.popleft()
        else:
            pending -= 1
            index = 0
        yield task, index
        if task.exception() is None and index + 1 < len(inputs):
            extra.append((task, index + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path, nargs="+")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True, help="new directory on executable storage")
    parser.add_argument("--input", type=Path, action="append", required=True,
                        help="repeat for multiple inputs per build, fastest first")
    for option in ("ref", "bundle"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--order", choices=("ABBA", "BAAB"), default="ABBA")
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--hopper-only", action="store_true",
                        help="build sm_90a machine code without fallback PTX in temporary copies")
    parser.add_argument("--reuse-host", action="store_true",
                        help="copy stamped local featuriser builds for build.sh to recheck after patching")
    args = parser.parse_args()
    names = {p.stem for p in args.patches}
    if len(names) != len(args.patches) or names & {"base", "revision", "", ".", ".."}:
        parser.error("use distinct patch names excluding base and revision")
    if args.jobs < 1 or args.blocks < 1:
        parser.error("jobs and blocks must be positive")
    for path in [args.ref, *args.input, args.bundle, *args.patches]:
        if not path.exists():
            parser.error(f"missing {path}")
    patches = {p.stem: p.read_bytes() for p in args.patches}
    commit = revision(ROOT, args.base + "^{commit}")
    pin = revision(ROOT, commit + ":cpp")
    output = args.out.resolve()
    output.mkdir(parents=True)
    (output / "revision").write_text(f"{commit}\ncpp {pin}\n")
    base = output / "base"
    archive(ROOT, commit, base, *SOURCES)
    archive(ROOT / "cpp", pin, base / "cpp")
    if args.reuse_host:
        seed_host(base)
    script = base / "build.sh"
    marker = "marker=/tmp/localfold-cuda-build log=/tmp/localfold-cuda-build.log"
    text = script.read_text()
    if args.hopper_only:
        text = native_hopper(text)
    if text.count(marker) != 1:
        raise RuntimeError("check build.sh marker and log locations before concurrent builds")
    script.write_text(text.replace(marker, 'marker="$here/build.pid" log="$here/compiler.log"'))
    failed = False
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(build, base, name, data): name for name, data in patches.items()}
        for task, index in trials(futures, args.input):
            name = futures[task]
            case = args.input[index]
            label = name if len(args.input) == 1 else f"{name} [{index + 1}] {case}"
            log_path = output / name / (f"bench-{index + 1}.log" if index else "bench.log")
            try:
                folder = task.result()
                print(f"+{time.monotonic()-start:.1f}s {label} waiting for GPU", flush=True)
                cmd = ["flock", "/tmp/cf-lock", sys.executable, "-u", ROOT / "dev/astra/bench.py",
                       "--ref", args.ref, "--new", folder / "cf-af3", "--input", case,
                       "--bundle", args.bundle, "--blocks", str(args.blocks), "--order", args.order]
                if args.timing_only:
                    cmd.append("--timing-only")
                with log_path.open("w") as log:
                    sp.run(cmd, env=dict(os.environ, TMPDIR=str(folder / "tmp")),
                           stdout=log, stderr=sp.STDOUT, check=True)
                print(f"+{time.monotonic()-start:.1f}s", label, summary(log_path), flush=True)
            except (OSError, ValueError, sp.CalledProcessError) as err:
                failed = True
                location = output / name if task.exception() else log_path
                print(f"{label} failed ({err}), see {location}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
