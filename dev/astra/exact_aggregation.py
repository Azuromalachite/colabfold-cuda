#!/usr/bin/env python3
"""Check that the fast atom aggregation switch cannot affect AF3 --exact."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .bench import collect_hashes
else:
    from bench import collect_hashes


def run(args, precision, disable):
    env = os.environ.copy()
    env.pop("AF3_DISABLE_AGGR16", None)
    if disable:
        env["AF3_DISABLE_AGGR16"] = "1"
    with TemporaryDirectory(prefix="astra-aggr-") as tmp:
        path = Path(tmp)
        cmd = [args.binary.resolve(), args.input.resolve(), f"--bundle={args.bundle.resolve()}",
               "--family=af3", "--fold", precision, "--samples=5", "--seed=42",
               "--steps=3", "--recycles=0", f"--out={path / 'fold.pdb'}"]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        log = result.stdout + result.stderr
        if result.returncode or "3 steps x 5" not in log:
            raise RuntimeError(log[-1800:])
        return collect_hashes(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("./cf-af3"))
    parser.add_argument("--input", type=Path, required=True, help="Prepared AF3 protein, 200–1400 tokens")
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    for precision in ("--fast", "--exact"):
        baseline = run(args, precision, False)
        disabled = run(args, precision, True)
        changed = sorted(k for k in baseline.keys() | disabled.keys() if baseline.get(k) != disabled.get(k))
        print(f"{precision} changed {len(changed)} of {len(baseline)} files")
        if precision == "--fast" and not changed:
            raise RuntimeError("No visible fast-path effect. Use an eligible protein input on the 114-SM H100.")
        if precision == "--exact" and changed:
            raise RuntimeError(f"Atom aggregation switch affected exact output {changed}")


if __name__ == "__main__":
    main()
