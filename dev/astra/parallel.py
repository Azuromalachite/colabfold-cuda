#!/usr/bin/env python3
"""Build independent AF3 patches concurrently. Benchmark each as soon as it links."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import shutil
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("build.sh", "af3/src", "af2/src", "ef2/src", "plm", "bioemu2/src",
           "msap/src", "mfold/src", "rfd4p/src")


def revision(repo, name):
    return sp.check_output(["git", "rev-parse", "--verify", "--end-of-options", name],
                           cwd=repo, text=True).strip()


def archive(repo, commit, dest, *paths):
    dest.mkdir()
    with sp.Popen(["git", "archive", commit, *paths], cwd=repo, stdout=sp.PIPE) as git:
        sp.run(["tar", "xf", "-", "-C", dest], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError(f"git archive failed for {commit}")


def build(base, patch):
    folder = base.parent / patch.stem
    shutil.copytree(base, folder)
    (folder / "idea.patch").write_bytes(patch.read_bytes())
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path, nargs="+")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True, help="new directory on executable storage")
    for option in ("ref", "input", "bundle"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--order", choices=("ABBA", "BAAB"), default="ABBA")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    names = {p.stem for p in args.patches}
    if len(names) != len(args.patches) or names & {"base", "revision", "", ".", ".."}:
        parser.error("use distinct patch names excluding base and revision")
    if args.jobs < 1 or args.blocks < 1:
        parser.error("jobs and blocks must be positive")
    for path in [args.ref, args.input, args.bundle, *args.patches]:
        if not path.exists():
            parser.error(f"missing {path}")
    commit = revision(ROOT, args.base + "^{commit}")
    pin = revision(ROOT, commit + ":cpp")
    output = args.out.resolve()
    output.mkdir(parents=True)
    (output / "revision").write_text(f"{commit}\ncpp {pin}\n")
    base = output / "base"
    archive(ROOT, commit, base, *SOURCES)
    archive(ROOT / "cpp", pin, base / "cpp")
    script = base / "build.sh"
    marker = "marker=/tmp/localfold-cuda-build log=/tmp/localfold-cuda-build.log"
    text = script.read_text()
    if text.count(marker) != 1:
        raise RuntimeError("check build.sh marker and log locations before concurrent builds")
    script.write_text(text.replace(marker, 'marker="$here/build.pid" log="$here/compiler.log"'))
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(build, base, p): p.stem for p in args.patches}
        for task in as_completed(futures):
            name = futures[task]
            try:
                folder = task.result()
                print(f"{name} built, waiting for GPU", flush=True)
                cmd = ["flock", "/tmp/cf-lock", sys.executable, "-u", ROOT / "dev/astra/bench.py",
                       "--ref", args.ref, "--new", folder / "cf-af3", "--input", args.input,
                       "--bundle", args.bundle, "--blocks", str(args.blocks), "--order", args.order]
                if args.timing_only:
                    cmd.append("--timing-only")
                with (folder / "bench.log").open("w") as log:
                    sp.run(cmd, env=dict(os.environ, TMPDIR=str(folder / "tmp")),
                           stdout=log, stderr=sp.STDOUT, check=True)
                print(name, summary(folder / "bench.log"), flush=True)
            except (OSError, ValueError, sp.CalledProcessError) as err:
                failed = True
                print(f"{name} failed ({err}), see {output / name}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
