#!/usr/bin/env python3
"""One AlphaFold 3 fold across several GPUs (cf-af3 --gpus=N): correctness against the one-GPU fold, then scaling.

For a rented multi-GPU box - every GPU a rank (colabfold-cuda's --gpu-map, which let ranks share one GPU for a smoke
test, went in its 6809482 with --mg-times and --mg-simulate; this tool's --gpu-map, --times and --sim arms went with them
and are refused by name):

  python3 dev/tools/check-multigpu.py                  # build, correctness, scaling over 1..every GPU, a report
  python3 dev/tools/check-multigpu.py --sizes=4,12,24  # complexes of 4, 12, 24 copies of 1TIM's chain (247 a copy)
  python3 dev/tools/check-multigpu.py --big=41         # and one fold of 41 copies (10,127 tokens) on every GPU
  python3 dev/tools/check-multigpu.py --model=boltz2 --sizes=  # the correctness half for another model

Correctness: 5CAJ chain A and the 1TIM dimer, each self-templated, folded on one GPU and on N; both scored against
their crystal, and the N-GPU fold against the one-GPU fold (the sharded trunk reorders sums - a few thousandths of
an angstrom, 0.003-0.009 A measured with ranks sharing one A100 while --gpu-map existed). Scaling: each size on 1, 2, 4, ... GPUs
(--steps=25 --recycles=0 unless --full), the fold's own stage times and peak memory on participating GPUs (nvidia-smi, polled).
Writes multigpu-report.md (and .json) under --out.
"""
import argparse, ctypes, json, math, os, re, signal, subprocess, sys, threading, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the colabfold-cuda checkout
BIN = ROOT / "cf-af3"
THREE = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H',
         'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
         'TYR': 'Y', 'VAL': 'V'}
# 5CAJ's construct (the sequence every 5CAJ number in dev/af3.md folds; the crystal's CA records miss its ends)
C5 = "PRGSHMLILISPAKTLDYQSPLTTTRYTLPELLDNSQQLIHEARKLTPPQISTLMRISDKLAGINAARFHDWQPDFTPANARQAILAFKGDVYTGLQAETFSEDDFDFAQQHLRMLSGLYGVLRPLDLMQPYRLEMGIRLENARGKDLYQFWGDIITNKLNEALAAQGDNVVINLASDEYFKSVKPKKLNAEIIKPVFLDEKNGKFKIISFYAKKARGLMSRFIIENRLTKPEQLTGFNSEGYFFDEDSSSNGELVFKRYE"
TIM = ("APRKFFVGGNWKMNGKRKSLGELIHTLDGAKLSADTEVVCGAPSIYLDFARQKLDAKIGVAAQNCYKVPKGAFTGEISPAMIKDIGAAWVILGHSERRHVFGESDELIGQ"
       "KVAHALAEGLGVIACIGEKLDEREAGITEKVVFQETKAIADNVKDWSKVVLAYEPVWAIGTGKTATPQQAQEVHEKLRGWLKTHVSDAVAVQSRIIYGGSVTGGNCKELASQ"
       "HDVDGFLVGGASLKPEFVDIINAKH")


def chains(pdb):
    out = {}
    seen = set()
    seen_model = False
    with open(pdb) as fh:
        for line in fh:
            raw = line.rstrip("\r\n")
            if raw.startswith("ENDMDL"):
                break
            if raw.startswith("MODEL") and (len(raw) == 5 or raw[5].isspace()):
                if seen_model:
                    break
                seen_model = True
                continue
            if not raw.startswith("ATOM") or len(raw) < 22 or raw[12:16].strip() != "CA":
                continue
            chain = raw[21]
            res_key = (chain, raw[22:27])
            if res_key in seen:
                continue
            seen.add(res_key)
            out.setdefault(chain, []).append(THREE.get(raw[17:20], "X"))
    return {k: "".join(v) for k, v in out.items()}


# CUDA skips leading spaces and tabs for decimal ordinals but expects a
# UUID prefix at the start of the token. Trailing whitespace is accepted.
_GPU_TOKEN = re.compile(r"[ \t]*[0-9]+|(?:GPU|MIG)-[A-Za-z0-9-]+(?:/[0-9]+/[0-9]+)?")


# The memory thread joins on every fold exit, including a fold timeout.
# Allow a slow management query to lose one sample without blocking the report.
_SMI_TIMEOUT_S = 5


def _smi(*args):
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=_SMI_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return None


def gpu_count():
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is not None:
        n = 0
        for raw in v.split(","):
            if not _GPU_TOKEN.fullmatch(raw.rstrip(" \t")):
                break
            n += 1
        return n
    r = _smi("-L")
    if r is None:
        return None
    if r.returncode != 0:
        return 0
    return len([l for l in r.stdout.splitlines() if l.startswith("GPU")])


def rank_uuids(gpus):
    """The binary sets CUDA device = rank. Management indices need not follow CUDA order."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0):
            return set()
        ids = set()
        for rank in range(gpus):
            device = ctypes.c_int()
            buf = ctypes.create_string_buffer(16)
            if driver.cuDeviceGet(ctypes.byref(device), rank) or driver.cuDeviceGetUuid_v2(buf, device):
                return set()
            ids.add("GPU-" + str(uuid.UUID(bytes=buf.raw)))
        return ids
    except (OSError, AttributeError):
        return set()


def memory_used(ids):
    r = _smi("--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits")
    if r is None:
        return {}
    sample = {}
    for line in r.stdout.splitlines():
        try:
            i, key, used = map(str.strip, line.split(","))
            if key in ids:
                sample[int(i)] = int(used)
        except ValueError:
            continue
    # A MIG instance has its own UUID. Never substitute its parent or report a partial maximum.
    return sample if not r.returncode and len(sample) == len(ids) else {}


class Peak:
    """Sample whole-device use on the participating cards, keyed by nvidia-smi index."""
    def __init__(self, gpus):
        self.ids = rank_uuids(gpus)
        self.peak = {}
        self.stop = threading.Event()

    def __enter__(self):
        def poll():
            while self.ids and not self.stop.is_set():
                for i, m in memory_used(self.ids).items():
                    self.peak[i] = max(self.peak.get(i, 0), m)
                self.stop.wait(0.5)
        self.t = threading.Thread(target=poll, daemon=True); self.t.start(); return self

    def __exit__(self, *a): self.stop.set(); self.t.join()


# (colabfold-cuda reads no environment variable: AlphaFold 3's terms are a flag)


# How far the N-GPU fold's CA coordinates may sit from the one-GPU fold's (A) before the correctness half fails.
# The sharded trunk reorders sums, so a right kernel still moves the last digits: this file's docstring measured
# 0.003-0.009 A for alphafold3, and dev/af3.md:1907-1911 spans 0.002-0.062 A over the AF3-lineage models (the 0.062
# protenix2's 6MRR, reachable here only with --model=protenix2). This clears that whole band with headroom; a rank
# reading the wrong rows, a dropped all-gather or a removed fence moves whole row blocks and lands angstroms out.
# NOT af3/gate.py:47's TOL_RMSD=0.05, which is a different quantity: how far a crystal RMSD may drift from a
# RECORDED BASELINE (af3/gate.py:510-512), and this tool records no baseline.
TOL_MANY_VS_ONE = 0.08


def _parse_finite_nonneg(tok):
    try:
        v = float(tok)
    except ValueError:
        return None
    return v if math.isfinite(v) and v >= 0.0 else None


def run_fold(cmd, timeout):
    if timeout is None:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    # Ranks inherit the pipes. Stop the whole group before draining them,
    # including when the launcher has already exited.
    with subprocess.Popen(cmd, cwd=ROOT, start_new_session=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def fold(args, gpus, flags, out):
    out_path = Path(out)
    out_path.unlink(missing_ok=True)
    cmd = [str(BIN)] + flags + [f"--out={out}"] + ([f"--gpus={gpus}"] if gpus > 1 else []) + \
          ([f"--model={args.model}"] if args.model else []) + ["--accept-model-terms=alphafold3"]
    with Peak(gpus) as pk:
        t0 = time.monotonic()
        try:
            r = run_fold(cmd, getattr(args, "fold_timeout", None))
        except subprocess.TimeoutExpired:
            r = None
        wall = time.monotonic() - t0
    if r is None:
        return {"gpus": gpus, "ok": False, "timeout_s": args.fold_timeout,
                "wall_s": round(wall, 1), "peak_mib": dict(sorted(pk.peak.items())),
                "error": [f"fold timed out after {args.fold_timeout:g} seconds"]}
    log = r.stdout + r.stderr
    m = re.search(r"fold 1: trunk (\S+) ms.*?diffusion (\S+) ms.*?confidence (\S+) ms, total (\S+) ms", log)
    p = re.search(r"mean pLDDT (\S+)\s+pTM (\S+)", log)
    res = {"gpus": gpus, "ok": r.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0, "wall_s": round(wall, 1),
           "peak_mib": dict(sorted(pk.peak.items()))}
    if m:
        vals = [_parse_finite_nonneg(m[i]) for i in range(1, 5)]
        if all(v is not None for v in vals):
            res.update(trunk_ms=vals[0], diffusion_ms=vals[1], confidence_ms=vals[2], total_ms=vals[3])
        else:
            res["ok"] = False
    if p:
        vals = [_parse_finite_nonneg(p[1]), _parse_finite_nonneg(p[2])]
        if all(v is not None for v in vals):
            res.update(plddt=vals[0], ptm=vals[1])
        else:
            res["ok"] = False
    if not res["ok"]: res["error"] = log.strip().splitlines()[-5:]
    return res


def rmsd(a, b, chain_ids):
    r = subprocess.run([sys.executable, str(ROOT / "af3/score.py"), str(a), str(b), chain_ids], capture_output=True, text=True)
    if r.returncode != 0: return None
    m = re.search(r"CA RMSD (\S+)", r.stdout)
    if not m: return None
    try:
        value = float(m[1])
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, default=0, help="the most GPUs to use (default: every one)")
    ap.add_argument("--gpu-map", default="", help=argparse.SUPPRESS)        # (removed: refused below)
    ap.add_argument("--sizes", default="4,12,24", help="scaling complexes, in copies of 1TIM's 247-residue chain")
    ap.add_argument("--big", type=int, default=0, help="also one fold of this many copies on every GPU, 100 steps")
    ap.add_argument("--full", action="store_true", help="scaling folds at 100 steps and 3 recycles, not 25 and 0")
    ap.add_argument("--fold-timeout", type=float, metavar="SECONDS",
                    help="stop a fold and its ranks after this many seconds and record a failure (default: unlimited). "
                         "The sweep continues after a timeout. Each fold gets the full limit. "
                         "With two GPUs and default sizes, five two-GPU timeouts at 120 seconds each "
                         "take ten minutes before counting the build and single-GPU folds.")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--sim", action="store_true", help=argparse.SUPPRESS)   # (removed: refused below)
    ap.add_argument("--times", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", default="", help="an AF3-lineage model other than alphafold3 (boltz2, protenix2, ...)")
    ap.add_argument("--out", default="multigpu-out")
    args = ap.parse_args()
    # 🔴 REFUSED, NOT IGNORED: each drove a colabfold-cuda hook that 6809482 removed (--gpu-map, --mg-simulate,
    # --mg-times), and the binaries no longer read the environment variables these set: run anyway, each would ask for
    # nothing while the report named it (--sim's rows a whole one-GPU fold labelled as one rank's compute)
    for name, gone in (("--gpu-map", args.gpu_map), ("--sim", args.sim), ("--times", args.times)):
        if gone:
            ap.error(f"{name} is gone: colabfold-cuda removed the hook it drove (its 6809482); "
                     "run on a machine with the GPUs, every GPU a rank (--gpus=N)")
    if args.fold_timeout is not None and not (0 < args.fold_timeout < math.inf):
        ap.error("--fold-timeout must be finite and positive")
    if args.gpus < 0:
        ap.error("--gpus must be non-negative")
    if args.big < 0:
        ap.error("--big must be non-negative")
    try:
        sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    except ValueError:
        ap.error(f"invalid --sizes={args.sizes!r}: expected comma-separated positive integers")
    if any(c < 1 for c in sizes):
        ap.error("--sizes entries must be positive integers")
    most = args.gpus or gpu_count()
    if most is None:
        ap.error("nvidia-smi -L timed out during GPU discovery (set --gpus explicitly)")
    if most < 1:
        ap.error("no visible GPUs (set --gpus>=1 or check CUDA_VISIBLE_DEVICES)")
    out = (ROOT / args.out); out.mkdir(parents=True, exist_ok=True)
    if not args.skip_build:
        subprocess.run(["bash", "build.sh", "af3"], cwd=ROOT, check=True)
    listing = _smi("-L")
    report = {"gpus": most, "nvidia_smi": listing.stdout.strip() if listing is not None else "nvidia-smi -L timed out",
              "correctness": [], "scaling": []}
    counts = [1] + [g for g in (2, 4, 8, 16) if g <= most]
    if most not in counts: counts.append(most)
    # correctness: one GPU against every GPU, self-templated targets scored on their crystal
    fx = ROOT / "fixtures"
    cases = [("5CAJ chain A", C5, "fixtures/5caj-crystal.pdb:A@0",
              fx / "5caj-crystal.pdb", "A"),
             ("1TIM dimer", ":".join([chains(fx / "1tim-crystal.pdb")[c] for c in "AB"]),
              "fixtures/1tim-crystal.pdb:A@0+fixtures/1tim-crystal.pdb:B@1", fx / "1tim-crystal.pdb", "A,B")]
    for name, seq, tmpl, crystal, ids in cases:
        flags = [f"--sequence={seq}", "--seed=1", "--steps=100", f"--template={tmpl}"]
        tag = name.split()[0].lower()
        one_path = out / f"{tag}-1.pdb"
        many_path = out / (f"{tag}-{most}.pdb" if most > 1 else f"{tag}-1b.pdb")
        one = fold(args, 1, flags, one_path)
        many = fold(args, most, flags, many_path)
        row = {"case": name, "one": one, "many": many}
        if one["ok"]: row["one_vs_crystal"] = rmsd(one_path, crystal, ids)
        if many["ok"]: row["many_vs_crystal"] = rmsd(many_path, crystal, ids)
        if one["ok"] and many["ok"]: row["many_vs_one"] = rmsd(many_path, one_path, ids)
        report["correctness"].append(row)
        print(json.dumps(row)[:400], flush=True)
    # scaling
    steps, recycles = (100, 3) if args.full else (25, 0)
    seen = {}
    for copies in sizes:
        seq = ":".join([TIM] * copies)
        seen[copies] = seen.get(copies, 0) + 1
        suffix = "" if seen[copies] == 1 else f"-run{seen[copies]}"
        one = None
        for g in counts:
            flags = [f"--sequence={seq}", "--seed=1", f"--steps={steps}", f"--recycles={recycles}"]
            r = fold(args, g, flags, out / f"tim{copies}-{g}{suffix}.pdb")
            r.update(copies=copies, tokens=copies * len(TIM), steps=steps, recycles=recycles)
            if r["ok"] and r.get("total_ms"):
                if g == 1:
                    one = r["total_ms"]
                if one:
                    r["speedup"] = one / r["total_ms"]
            report["scaling"].append(r)
            print(json.dumps(r)[:400], flush=True)
    if args.big:
        # A separate workload, even when its token count matches a scaling sweep.
        seq = ":".join([TIM] * args.big)
        suffix = "-big" if args.big in seen else ""
        path = out / f"tim{args.big}-{most}{suffix}.pdb"
        r = fold(args, most, [f"--sequence={seq}", "--seed=1", "--steps=100", "--recycles=0"], path)
        r.update(copies=args.big, tokens=args.big * len(TIM), steps=100, recycles=0, big=True)
        report["scaling"].append(r)
        print(json.dumps(r)[:400], flush=True)
    (out / "multigpu-report.json").write_text(json.dumps(report, indent=1))
    lines = ["# Several GPUs on one fold", "", "```", report["nvidia_smi"], "```", "", "## Correctness (self-templated)", "",
             "| case | 1 GPU vs crystal | N GPUs vs crystal | N vs 1 | pLDDT 1 / N |", "|---|---:|---:|---:|---|"]
    for c in report["correctness"]:
        lines.append(f"| {c['case']} | {c.get('one_vs_crystal')} | {c.get('many_vs_crystal')} | {c.get('many_vs_one')} | "
                     f"{c['one'].get('plddt')} / {c['many'].get('plddt')} |")
    lines += ["", "## Scaling", "",
              "| tokens | GPUs | steps / recycles | trunk ms | diffusion ms | confidence ms | total ms | wall s | x vs 1 GPU | peak MiB a GPU | ok |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in report["scaling"]:
        pk = max(r["peak_mib"].values()) if r["peak_mib"] else None
        x = f"{r['speedup']:.2f}" if "speedup" in r else ""
        g = str(r["gpus"])
        lines.append(f"| {r['tokens']} | {g} | {r['steps']} / {r['recycles']} | {r.get('trunk_ms')} | {r.get('diffusion_ms')} | {r.get('confidence_ms')} | "
                     f"{r.get('total_ms')} | {r.get('wall_s')} | {x} | {pk} | {r['ok']} |")
    (out / "multigpu-report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    comparisons = ("one_vs_crystal", "many_vs_crystal", "many_vs_one")
    problems = []
    for c in report["correctness"]:
        if not c["one"]["ok"] or not c["many"]["ok"]:
            problems.append(f"{c['case']}: a fold did not finish")
        missing = [k for k in comparisons if c.get(k) is None]
        if missing:
            problems.append(f"{c['case']}: no score for {', '.join(missing)}")
        got = c.get("many_vs_one")
        # The agreement is checked, not merely scored. Written as `<= tol` and not `> tol` so that a NaN which
        # reached this far fails: every comparison against NaN is False. (rmsd() already returns None for one.)
        if got is not None and not got <= TOL_MANY_VS_ONE:
            problems.append(f"{c['case']}: N GPUs {got} A from the one-GPU fold, past {TOL_MANY_VS_ONE} A")
    problems += [f"{r['tokens']} tokens on {r['gpus']} GPU(s): fold did not finish"
                 for r in report["scaling"] if not r["ok"]]
    for p in problems:
        print("FAIL " + p)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
