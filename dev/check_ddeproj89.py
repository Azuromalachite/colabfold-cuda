"""OpenDDE projection regression check on a dedicated RTX 4090.

Use existing OpenDDE input directories, a parent executable and a patched
executable. No weight or input downloads. See ddeproj89.md for an example.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fold(exe, bundle, inputs, dest, flags, trace):
    dest.mkdir()
    outputs = [str(dest / f"f{i}.cif") for i in range(len(inputs))]
    cmd = [str(exe), ",".join(map(str, inputs)), "--family=opendde", f"--bundle={bundle}",
           "--seed=1", "--out=" + ",".join(outputs), *flags]
    if trace:
        cmd.append(f"--profile-trace={dest / 'trace.tsv'}")
    log = dest / "run.log"
    with log.open("w") as out:
        result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(log.read_text()[-1800:])
    files = {p.name: digest(p) for p in dest.glob("f[0-9]*")}
    expected = [".cif", "_summary_confidences.json", "_confidences.json"]
    if "--defaults" in flags:
        expected += [f"_sample{j}{suffix}" for j in range(5) for suffix in expected]
        expected.append("_ranking_scores.csv")
    for i in range(len(inputs)):
        missing = [s for s in expected if f"f{i}{s}" not in files]
        if missing:
            raise RuntimeError(f"missing files for input {i} {missing}")
    return files


EXPECTED_DISPATCH = {
    "off": set(),
    "triangle": {0, 1},
    "graph": {0, 1},
    "both": {0, 1, 2, 3},
    "tail": {0, 1, 2, 3},
}


def check_dispatch(path, mode, diagnostics=None):
    if mode not in EXPECTED_DISPATCH:
        raise ValueError(f"unknown dispatch mode {mode!r}; expected one of {sorted(EXPECTED_DISPATCH)}")
    with path.open() as f:
        if next(f, None) is None:
            raise RuntimeError(f"empty trace file: {path}")
        reader = csv.DictReader(f, delimiter="\t")
        fields = reader.fieldnames or []
        required = {"kernel"} | ({"graph"} if mode == "graph" else set())
        missing = sorted(required - set(fields))
        if missing:
            raise RuntimeError(f"trace {path} missing required columns: {missing}")
        rows = list(reader)
    for idx, r in enumerate(rows, start=1):
        if r.get("kernel") is None or (mode == "graph" and r.get("graph") is None):
            raise RuntimeError(f"truncated trace row {idx} in {path}")
    proj = [r for r in rows if "ddeproj89::project" in r["kernel"]]
    seen = set()
    grids = defaultdict(Counter)
    for r in proj:
        if m := re.search(r"Kind\)(\d+)", r["kernel"]):
            kind = int(m[1])
            seen.add(kind)
            if diagnostics is not None:
                grids[kind][r.get("grid_x") or "?"] += 1
    # Equal launch counts can hide different chunk sizes. Keep the grids
    # in the error before TemporaryDirectory removes the traces.
    if diagnostics is not None:
        for kind in sorted(grids):
            counts = ", ".join(f"{grid} x{n}" for grid, n in grids[kind].items())
            diagnostics.append(f"{path.parent.name} Kind {kind} grid_x: {counts}")
    expected = EXPECTED_DISPATCH[mode]
    if seen != expected or (mode == "off" and proj):
        raise RuntimeError(f"expected {expected}, got {seen}, {len(proj)} projection launches")
    if mode == "graph" and not any(r["graph"] != "0" for r in proj):
        raise RuntimeError("no captured projection")
    return rows


def _parse_grid_x(row):
    raw = row.get("grid_x")
    if raw is None:
        raise RuntimeError("missing grid_x column in trace row")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid grid_x value {raw!r}") from exc


def check_tail(rows, parent):
    # 1,030 tokens, 256-row cap. The fourth chunk borrows 16 rows for the
    # fifth, so both orientations must leave 22 x 1030 pairs to LN and GEMM.
    stop = next((i for i, r in enumerate(rows) if r.get("kernel") == "contactBinsK"), None)
    if stop is None:
        raise RuntimeError("missing contactBinsK marker in trace")
    rows = rows[:stop]
    chunks = [256, 256, 256, 240]
    signatures = []
    for kind, name in [(2, "layerNormK"), (3, "lnPairRowsTransposedK")]:
        count = 0
        panels = []
        for i, r in enumerate(rows):
            key = r.get("kernel")
            if key is None:
                raise RuntimeError("missing kernel column in trace row")
            if f"ddeproj89::Kind){kind}>" in key:
                panels.append(_parse_grid_x(r))
            if name + "<__nv_bfloat16, __half, 384>" not in key or _parse_grid_x(r) != (22 * 1030 + 7) // 8:
                continue
            if not parent and panels != [(n * 1030 + 127) // 128 for n in chunks]:
                raise RuntimeError(f"unexpected projected chunks for {name} {panels}")
            panels = []
            stream = r.get("stream")
            if stream is None:
                raise RuntimeError(f"missing stream column for {name}")
            gemm = next((k for k in rows[i + 1:] if k.get("stream") == stream), None)
            if gemm is None:
                raise RuntimeError(f"missing subsequent kernel on stream {stream!r} after {name}")
            gemm_kernel = gemm.get("kernel")
            if gemm_kernel is None or "gemm" not in gemm_kernel.lower():
                raise RuntimeError(f"missing fallback GEMM for {name}")
            for col in ("grid_x", "grid_y", "grid_z"):
                if gemm.get(col) is None:
                    raise RuntimeError(f"missing {col} column on fallback GEMM for {name}")
            signatures.append((name, gemm_kernel, gemm["grid_x"], gemm["grid_y"], gemm["grid_z"]))
            count += 1
        if count != 104 or panels:
            raise RuntimeError(f"expected 52 layers x two passes for {name}, got {count}")
    return signatures


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "candidate", "bundle"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--case", action="append", required=True, metavar="MODE=DIR",
                   help="Expected dispatch off, triangle, graph, both or tail (1030 tokens) and pre-featurised input")
    p.add_argument("--full", action="store_true", help="Also compare a full default batch and repeat its first job")
    p.add_argument("--memory", help="Set the same --memory cap on both executables")
    args = p.parse_args(argv)
    cases = []
    for case in args.case:
        if "=" not in case:
            p.error(f"invalid --case {case!r}: expected MODE=DIR")
        mode, name = case.split("=", 1)
        if mode not in EXPECTED_DISPATCH:
            p.error(f"invalid --case mode {mode!r}: expected one of {', '.join(sorted(EXPECTED_DISPATCH))}")
        if not name:
            p.error(f"invalid --case {case!r}: missing input directory")
        cases.append((mode, Path(name).resolve()))
    common = ["--fp8"] + ([f"--memory={args.memory}"] if args.memory else [])
    short = [*common, "--recycles=1", "--steps=2", "--samples=1"]

    def compare(inputs, flags, mode=None):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "parent", Path(tmp) / "candidate"
            left = fold(args.parent.resolve(), args.bundle.resolve(), inputs, a, flags, bool(mode))
            right = fold(args.candidate.resolve(), args.bundle.resolve(), inputs, b, flags, bool(mode))
            diff = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
            if diff:
                details = [f"output files differ {diff}"]
                if mode:
                    for dest, expected in ((a, "off"), (b, mode)):
                        try:
                            check_dispatch(dest / "trace.tsv", expected, details)
                        except (RuntimeError, OSError, ValueError, csv.Error) as exc:
                            details.append(f"{dest.name} dispatch: {exc}")
                raise RuntimeError("\n".join(details))
            if mode:
                ar = check_dispatch(a / "trace.tsv", "off")
                br = check_dispatch(b / "trace.tsv", mode)
                if mode == "tail" and check_tail(ar, True) != check_tail(br, False):
                    raise RuntimeError("tail GEMMs changed")
            print(f"{mode or 'full batch'} {inputs} matched {len(left)} files")

    inputs = []
    for mode, path in cases:
        inputs.append(path)
        compare(inputs[-1:], short, mode)
    if args.full:
        compare(inputs + inputs[:1], [*common, "--defaults"])


if __name__ == "__main__":
    main()
