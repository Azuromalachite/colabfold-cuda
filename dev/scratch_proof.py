"""The shared-scratch proof (af3/src/common.cuh, SHARED SCRATCH) for AF2, AF3 and ESMFold2 (--port=, default af2): the
port's gate's fold cases through TEST builds of cf-<port> compiled with -DLF_SCRATCH_PROOF (build.sh --define=), cold
and on a resident server, held atom for atom to the unshared control build. Every port that names SHARED_FAMILIES
(af2.cu, af3.cu, ef2.cu) shares by the same rule, and each one's own families are what its folds prove.

  mode 0   the unshared control (no buffer takes a slot)
  mode 1   the scribble: every slot filled at each change of family
  mode 2   the scribble with every family buffer over 64 KB shared (a long fold's sharing on a short one)
  ship     the shipped build (no define): sharing without the scribble

A family's large buffer that outlives its family's turn reads the scribble's bytes, and the fold moves. Served, the
cases run in the gate's order (and its first again) and, for AF2, in the order that exposed 5476ba9 (an 816-residue
job, the deep alignment, the 816-residue job again): a resident server keeps each buffer's slot from whichever job first made
it large. Folds are compared by their ATOM records' bytes - coordinates and pLDDT - so "identical" means bit-identical.
Run where the path under proof runs: the FP8 path only on sm_89 and newer (an L4, an RTX PRO 6000).

    python3 dev/scratch_proof.py                        # build 0, 1, 2 and ship, fold, compare
    python3 dev/scratch_proof.py --port=af3             # AF3's lineage (--port=ef2: ESMFold2)
    python3 dev/scratch_proof.py --modes=0,1 --no-build # binaries already at <tmp>/cf-<port>.<mode>
    python3 dev/scratch_proof.py --only=5caj-msa,6mrr   # some cases (the served orders keep only these)
    python3 dev/scratch_proof.py --port=af3 --skip-models=af3   # without a model's cases (weights not fetched here)
    python3 dev/scratch_proof.py --repeat                   # check each server's repeated first job and rerun the control
    python3 dev/scratch_proof.py --tmp=<dir>            # default /tmp/<port>-scratch-proof

Leaves cf-<port> as the shipped build when it built one (it builds 'ship' last).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

_PORTS = ("af2", "af3", "ef2")
PORT = "af2"
TMP = os.path.abspath(f"/tmp/{PORT}-scratch-proof")
SKIP = set()
MODES = ["0", "1", "2", "ship"]
ONLY = None
BUILD = True
REPEAT = False
gate = None
_gate_port = None
split = None
stop_server = None
weights = None
_configured = False


def build_parser():
    parser = argparse.ArgumentParser(
        description="Shared-scratch proof for AF2, AF3 and ESMFold2.",
        allow_abbrev=False,
    )
    parser.add_argument("--port", default="af2", choices=("af2", "af3", "ef2"),
                        help="port to prove (default: af2)")
    parser.add_argument("--tmp", default=None,
                        help="working directory (default: /tmp/<port>-scratch-proof)")
    parser.add_argument("--skip-models", default="",
                        help="comma-separated model names to skip")
    parser.add_argument("--modes", default="0,1,2,ship",
                        help="comma-separated distinct modes from 0,1,2,ship")
    parser.add_argument("--only", default=None,
                        help="comma-separated fold case names to run")
    parser.add_argument("--no-build", action="store_true",
                        help="reuse existing binaries in --tmp")
    parser.add_argument("--repeat", action="store_true",
                        help="check the repeated first job on each server and rerun the control mode")
    return parser


def _load_port(port):
    global gate, _gate_port, split, stop_server, weights
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    port_dir = os.path.join(REPO, port)
    if gate is None or _gate_port != port:
        port_dirs = {os.path.abspath(os.path.join(REPO, p)) for p in _PORTS}
        sys.path[:] = [p for p in sys.path if os.path.abspath(p) not in port_dirs]
        sys.path.insert(0, port_dir)
        existing = sys.modules.get("gate")
        existing_file = getattr(existing, "__file__", None)
        wrong_file = existing_file is not None and os.path.abspath(os.path.dirname(existing_file)) != os.path.abspath(port_dir)
        if wrong_file or (_gate_port is not None and _gate_port != port and existing is gate):
            sys.modules.pop("gate", None)
        saved_argv = sys.argv
        try:
            sys.argv = [os.path.join(port_dir, "gate.py"), f"--tmp={TMP}"]
            import gate as _gate
        finally:
            sys.argv = saved_argv
        gate = _gate
        _gate_port = port
    if hasattr(gate, "TMP"):
        gate.TMP = TMP
    if split is None or stop_server is None or weights is None:
        from served import split as _split, stop_server as _stop_server, weights as _weights
        split, stop_server, weights = _split, _stop_server, _weights


def configure(argv):
    global PORT, TMP, SKIP, MODES, ONLY, BUILD, REPEAT, _configured
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tmp is not None:
        if not args.tmp:
            parser.error("--tmp= needs a directory")
        tmp = os.path.abspath(args.tmp)
    else:
        tmp = os.path.abspath(f"/tmp/{args.port}-scratch-proof")
    if args.skip_models != "":
        skip_parts = [x.strip() for x in args.skip_models.split(",")]
        if any(not x for x in skip_parts):
            parser.error("--skip-models contains an empty model name")
        skip = set(skip_parts)
    else:
        skip = set()
    PORT = args.port
    TMP = tmp
    SKIP = skip
    MODES = args.modes.split(",")
    ONLY = set(args.only.split(",")) if args.only is not None else None
    BUILD = not args.no_build
    REPEAT = args.repeat
    _load_port(PORT)
    _configured = True


if __name__ != "__main__" and sys.argv and os.path.basename(sys.argv[0]) == "scratch_proof.py":
    configure(sys.argv[1:])


def binary(mode):
    return os.path.join(TMP, f"cf-{PORT}.{mode}")


def build(mode):
    flags = [] if mode == "ship" else [f"--define=LF_SCRATCH_PROOF={mode}"]
    t = time.time()
    p = subprocess.run(["bash", os.path.join(REPO, "build.sh"), PORT, *flags], cwd=REPO, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"build {mode} failed: {(p.stdout + p.stderr)[-2000:]}")
    shutil.copy2(os.path.join(REPO, f"cf-{PORT}"), binary(mode))
    print(f"built mode {mode} in {time.time() - t:.0f} s", flush=True)


def select_cases(available):
    unknown = (ONLY or set()) - {n for n, *_ in available}
    if unknown:
        sys.exit("unknown --only case(s): " + ", ".join(sorted(unknown)))
    unknown_models = SKIP - {m for _, m, *_ in available}
    if unknown_models:
        sys.exit("unknown --skip-models model(s): " + ", ".join(sorted(unknown_models)))
    return [c for c in available if (not ONLY or c[0] in ONLY) and c[1] not in SKIP]


def fold_cases():
    """[(name, model, the cold fold's flags after the binary)] - the selected gate cases."""
    if gate is None:
        _load_port(PORT)
    assert gate is not None
    if PORT == "af3":
        return [(c[0], c[1], [f"--model={c[1]}", *c[2], *c[3]]) for c in gate.cases(select=select_cases)]
    if PORT == "ef2":
        return select_cases([(c[0], "ef2-fast-600m", list(c[1])) for c in gate.fold_cases()])
    available = [(n, next((f.split("=", 1)[1] for f in i if f.startswith("--model=")), "model_1_ptm"), i)
                 for n, i, _ in gate.fold_cases()]
    return select_cases(available)


def server_for(model):
    """(the server's flags after its binary, the featuriser's argv before the case's own flags with "{dir}" for its
    input directory, the flags a served job drops) - the gate's served arm's."""
    if weights is None:
        _load_port(PORT)
    assert weights is not None
    dirs = weights(model)
    if PORT == "af3":
        return (["-", f"--weights={dirs[0]}", f"--family={model}",
                 *([f"--esm-weights={dirs[1]}"] if len(dirs) > 1 else []), "--fold"],
                [os.path.join(REPO, "cpp", "featurise", "af3-featurise"), "{dir}", "--no-weights", f"--family={model}"],
                ("--model=",))
    if PORT == "ef2":
        return (["-", f"--weights={dirs[0]}", f"--esmc-weights={dirs[1]}", "--warm=96,800"],
                [os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), "{dir}", f"--weights={dirs[0]}"], ())
    return (["-", f"--weights={dirs[0]}", "--warm=64,8,8,0"],
            [os.path.join(REPO, "cpp", "featurise", "af2-featurise"), "{dir}", f"--weights={dirs[0]}"], ("--seed=",))


def atom_lines(pdb):
    with open(pdb, "rb") as f:
        return [line for line in f if line.startswith((b"ATOM", b"HETATM"))]


def cold(mode, run, name, inputs):
    """`run` names the output directory: the mode, or the control's repeat."""
    out = os.path.join(TMP, run, "cold", name + ".pdb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    t = time.time()
    p = subprocess.run([binary(mode), f"--out={out}", *inputs], cwd=REPO, capture_output=True, text=True)
    with open(out[:-4] + ".log", "w") as f:     # (a -DLF_SCRIBBLE_LOG build's slot map is in it)
        f.write(p.stdout + p.stderr)
    if p.returncode or not os.path.exists(out):
        return None, f"exit {p.returncode}: {(p.stdout + p.stderr).strip()[-400:]}"
    return out, f"{time.time() - t:.1f} s"


def _read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        return f.read()


def served_run(mode, run, model, order, tag, startup_timeout=300, job_timeout=1800):
    """One resident server (the gate's served arm's flags) folding `order` [(name, inputs)] back to back: their PDBs."""
    if split is None or stop_server is None:
        _load_port(PORT)
    assert split is not None and stop_server is not None
    root = os.path.join(TMP, run, f"served-{tag}")
    shutil.rmtree(root, ignore_errors=True)
    jobs = os.path.join(root, "jobs")
    os.makedirs(jobs)
    flags, featuriser, dropped = server_for(model)
    for name, inputs in {n: i for n, i in order}.items():
        featurise, _ = split(inputs, PORT)
        p = subprocess.run([a.replace("{dir}", os.path.join(root, name)) for a in featuriser] + featurise, cwd=REPO,
                           capture_output=True, text=True)
        if p.returncode:
            return None, f"featurising {name}: {(p.stdout + p.stderr)[-300:]}"
    server = [binary(mode), *flags, f"--serve={jobs}"]
    log = open(os.path.join(root, "server.log"), "w")
    proc = subprocess.Popen(server, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    outs = []
    try:
        deadline = time.monotonic() + startup_timeout
        while ": serving " not in _read_text(log.name):
            if proc.poll() is not None:
                return None, "server exited: " + _read_text(log.name)[-400:]
            if time.monotonic() > deadline:
                return None, f"server did not start within {startup_timeout}s: " + _read_text(log.name)[-400:]
            time.sleep(0.05)
        for k, (name, inputs) in enumerate(order):
            _, fold = split(inputs, PORT)
            out = os.path.join(root, f"{k:02d}-{name}.pdb")
            job = os.path.join(jobs, f"{k:03d}")
            with open(job + ".tmp", "w") as f:
                f.write("\n".join([os.path.join(root, name), f"--out={out}",
                                   *[x for x in fold if not x.startswith(dropped)]]) + "\n")
            os.rename(job + ".tmp", job + ".job")
            deadline = time.monotonic() + job_timeout
            while not os.path.exists(job + ".done"):
                if proc.poll() is not None:
                    return None, f"server died at {name} (#{k + 1}): " + _read_text(log.name)[-400:]
                if time.monotonic() >= deadline:
                    return None, f"{name} (#{k + 1}): job timeout after {job_timeout}s"
                time.sleep(0.01)
            raw_code = _read_text(job + ".done").strip()
            try:
                code = int(raw_code)
            except ValueError:
                return None, f"{name} (#{k + 1}): invalid exit status {raw_code!r}: " + _read_text(job + ".log")[-300:]
            if code or not os.path.exists(out):
                return None, f"{name} (#{k + 1}) exit {code}: " + _read_text(job + ".log")[-300:]
            outs.append((f"#{k + 1} {name}", out))
    finally:
        shutdown_error = stop_server(proc, jobs)
        log.close()
    if shutdown_error:
        return None, shutdown_error
    return outs, None


def main(argv=None):
    raw = sys.argv[1:] if argv is None else list(argv)
    if argv is not None or raw or not _configured:
        configure(raw)
    if any(m not in ("0", "1", "2", "ship") for m in MODES) or len(set(MODES)) != len(MODES):
        sys.exit("use distinct --modes from 0,1,2,ship (use --repeat to repeat the control)")
    if len(MODES) < 2 and not REPEAT:
        sys.exit("need at least two modes or --repeat for a comparison")
    picked = fold_cases()
    if not picked:
        sys.exit("no fold cases selected")
    os.makedirs(TMP, exist_ok=True)
    if BUILD:
        for mode in sorted(MODES, key=lambda m: m == "ship"):     # ship last: cf-<port> is left the shipped build
            build(mode)
    cases = [(n, i) for n, _, i in picked]
    by_model = {}
    for name, model, inputs in picked:
        # Match af2/gate.py: the resident server rejects the standalone's --defaults.
        if PORT == "af2" and "--defaults" in inputs:
            assert gate is not None
            inputs = [f for f in inputs if f != "--defaults"] + gate.DEFAULTS[model]
        by_model.setdefault(model, []).append((name, inputs))
    orders = [(f"gate-{model}", model, cs + cs[:1]) for model, cs in by_model.items()]
    named = dict(cases)
    if PORT == "af2" and all(n in named for n in ("6mrr-x12-monomer", "5caj-msa")):
        orders.append(("x12-msa-x12", "model_1_ptm", [(n, named[n]) for n in ("6mrr-x12-monomer", "5caj-msa",
                                                                            "6mrr-x12-monomer")]))
    control, failed = MODES[0], 0
    runs = MODES + ([control + "r"] if REPEAT else [])
    results = {}            # mode -> {key: pdb}
    for mode in runs:
        bmode = mode.rstrip("r")
        got = {}
        for name, inputs in cases:
            out, said = cold(bmode, mode, name, inputs)
            print(f"[{mode}] cold {name:24s} {said}", flush=True)
            if out:
                got["cold " + name] = out
            else:
                failed += 1
        for tag, model, order in orders:
            outs, err = served_run(bmode, mode, model, order, tag)
            if err:
                print(f"[{mode}] served {tag}: FAILED {err}", flush=True)
                failed += 1
                continue
            for key, out in outs:
                got[f"served {tag} {key}"] = out
            print(f"[{mode}] served {tag}: {len(outs)} folds", flush=True)
            if REPEAT and order[0] == order[-1]:
                first, last = outs[0], outs[-1]
                records = atom_lines(first[1])
                if not records or records != atom_lines(last[1]):
                    print(f"[{mode}] served {tag}: repeated job {last[0]} differs from {first[0]} or lacks atoms",
                          flush=True)
                    failed += 1
        results[mode] = got
    print(f"\nagainst the control (mode {control}), ATOM records byte for byte:")
    for mode in runs[1:]:
        for key, ref in results[control].items():
            out = results[mode].get(key)
            if not out:
                print(f"  [{mode}] {key:48s} MISSING"); failed += 1; continue
            a, b = atom_lines(ref), atom_lines(out)
            if not a or not b:
                print(f"  [{mode}] {key:48s} missing ATOM/HETATM records ({len(a)} vs {len(b)})")
                failed += 1
                continue
            same = sum(x == y for x, y in zip(a, b))
            total = max(len(a), len(b))
            ok = a == b
            failed += not ok
            print(f"  [{mode}] {key:48s} " + ("identical" if ok else f"DIFFERS ({total - same} of {total} atoms)"),
                  flush=True)
    print(f"\n{failed} problem(s)" if failed else "\nall identical", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
