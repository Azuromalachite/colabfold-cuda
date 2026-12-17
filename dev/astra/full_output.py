#!/usr/bin/env python3
"""Check that a failed confidence write fails the served AF3 job on Linux."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .bench import stop, wait_for
else:
    from bench import stop, wait_for


def check(binary, bundle, inputs, name):
    with TemporaryDirectory(prefix="astra-output-") as tmp:
        path = Path(tmp)
        log = path / "server.log"
        command = [binary, "-", f"--bundle={bundle}", "--family=af3", "--fold",
                   "--fast", f"--serve={path}"]
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            try:
                wait_for(process, path, lambda: "serving" in log.read_text())
                out = path / "out"
                out.mkdir()
                (out / name).symlink_to("/dev/full")
                pending = path / "pending"
                pending.write_text(f"{inputs}\n--out={out}/fold.pdb\n--recycles=10\n--samples=5\n--seed=0\n")
                pending.rename(path / "x.job")
                done = path / "x.done"
                wait_for(process, path, done.exists)
                code = done.read_text().strip()
                if code != "1":
                    raise RuntimeError(f"Expected a failed job for {name}, got {code}")
                status = process.wait(timeout=10)
                text = (path / "x.log").read_text() + log.read_text()
                if status != 1 or f"incomplete output {out / name}" not in text:
                    raise RuntimeError(f"Wrong failure for {name}, status {status}\n{text[-1000:]}")
                print(f"PASS {name} failed with status 1 and a matching job result")
            finally:
                stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "bundle", "input"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if not Path("/dev/full").is_char_device():
        parser.error("requires /dev/full")
    # Exercise a large asynchronous sample write and the buffered final summary.
    for name in ("fold_sample0_confidences.json", "fold_summary_confidences.json"):
        check(args.binary.resolve(), args.bundle.resolve(), args.input.resolve(), name)


if __name__ == "__main__":
    main()
