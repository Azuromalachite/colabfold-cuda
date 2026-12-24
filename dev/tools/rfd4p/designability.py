"""Designability of cf-rfd4p's designs, FP8 pair transition on against off: each arm generates N designs a length (one
process, --designs=N, the same seeds), every design's own sequence is refolded by a resident cf-ef2 (ESMFold2-Fast on
ESM-C 6B, 200 scheduled steps), and the design is scored against its refold - CA RMSD after superposition (scRMSD),
designable at < 2 A - with the refold's pLDDT.

    python3 dev/tools/rfd4p/designability.py <out dir> <L:N,L:N,...> [seed] [--arm-flag=<flag>] [--weights=<dir>]
                                         [--ef2-trunk=<dir>] [--ef2-tower=<dir>]

The arms: --arm-flag= names the flag the "off" arm adds (default --no-fp8, every FP8 form off: the pair transition and
whatever else the card takes in FP8). Bundles, each a flag: --weights= (~/.cache/localfold/af3am-rfd4p),
--ef2-trunk= (~/.cache/localfold/af3am-esmfold2_fast), --ef2-tower= (~/.cache/localfold/af3am-esmc) - af3-any-model's
blobs, which `cpp/featurise/fetch-weights ef2-fast` fetches. Needs numpy, and cf-rfd4p and cf-ef2 built (bash build.sh rfd4p ef2).
Written on the DGX Spark (2026-11-13); see dev/rfd4p-fp8-handoff.md.
"""
import argparse, glob, os, re, subprocess, sys, time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CACHE = os.path.expanduser("~/.cache/localfold")
THREE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
             MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def cas(path):
    seq, xyz, bf = [], [], []
    with open(path) as f:
        for l in f:
            if l.startswith("ATOM") and l[12:16].strip() == "CA":
                seq.append(THREE.get(l[17:20], "X")); xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
                bf.append(float(l[60:66]))
    return "".join(seq), np.array(xyz), np.array(bf)


def rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return float(np.sqrt(max(0.0, ((a * a).sum() + (b * b).sum() - 2 * s.sum()) / len(a))))


def refold_designs(server_cmd, root, jobs, designs, cwd=REPO):
    """Run all refold jobs on one resident cf-ef2 server, checking each .done exit code and always shutting down."""
    log_path = os.path.join(root, "server.log")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(server_cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                with open(log_path) as lf:
                    if "serving" in lf.read():
                        break
                if proc.poll() is not None:
                    with open(log_path) as lf:
                        raise RuntimeError(lf.read()[-800:])
                time.sleep(0.1)
            rows = []
            for i, (arm, L, f) in enumerate(designs):
                job = os.path.join(jobs, f"{i:04d}"); out = os.path.join(root, f"r{i}.pdb")
                with open(job + ".tmp", "w") as fh:
                    fh.write(f"{os.path.join(root, f'd{i}')}\n--out={out}\n--steps=200\n")
                os.rename(job + ".tmp", job + ".job")
                while not os.path.exists(job + ".done"):
                    if proc.poll() is not None:
                        raise RuntimeError("ef2 server died: " + open(log_path).read()[-800:])
                    time.sleep(0.02)
                with open(job + ".done") as df:
                    raw = df.read().strip()
                try:
                    code = int(raw)
                except ValueError:
                    code = -1
                if code != 0 or not os.path.exists(out):
                    said = ""
                    if os.path.exists(job + ".log"):
                        with open(job + ".log") as jf:
                            said = jf.read().strip()[-400:]
                    raise RuntimeError(f"refold job {i:04d} failed (exit {code}, out exists={os.path.exists(out)}): {said}")
                _, d, _ = cas(f); _, r, b = cas(out)
                rows.append((arm, L, rmsd(d, r), float(b.mean())))
            return rows
        finally:
            if proc.poll() is None:
                quit_tmp = os.path.join(jobs, "~quit.tmp")
                quit_job = os.path.join(jobs, "~quit.job")
                try:
                    with open(quit_tmp, "w") as fh:
                        fh.write("quit\n")
                    os.rename(quit_tmp, quit_job)
                    proc.wait(60)
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description="cf-rfd4p's designability, one switch on against off",
                                     allow_abbrev=False)
    parser.add_argument("out", help="the output directory")
    parser.add_argument("spec", help="L:N,L:N,... - N designs at each length L")
    parser.add_argument("seed", nargs="?", help="the designs' seed (cf-rfd4p --seed=)")
    parser.add_argument("--arm-flag", default="--no-fp8", help="the flag the off arm adds (default --no-fp8)")
    parser.add_argument("--weights", default=os.path.join(CACHE, "af3am-rfd4p"), help="af3-any-model's rfd4p weights")
    parser.add_argument("--ef2-trunk", default=os.path.join(CACHE, "af3am-esmfold2_fast"), help="the refolder's trunk blob")
    parser.add_argument("--ef2-tower", default=os.path.join(CACHE, "af3am-esmc"), help="the refolder's ESM-C blob")
    args = parser.parse_args()
    out_dir = args.out
    spec = [tuple(int(v) for v in x.split(":")) for x in args.spec.split(",")]
    seed = [f"--seed={args.seed}"] if args.seed is not None else []
    trunk, tower, int8 = args.ef2_trunk, args.ef2_tower, args.weights

    os.makedirs(out_dir, exist_ok=True)
    designs = []      # (arm, L, path)
    arm_flag = args.arm_flag     # (the flag the off arm adds)
    for arm, extra in (("off", [arm_flag]), ("on", [])):
        for L, N in spec:
            job = os.path.join(out_dir, f"job-{L}.json")
            with open(job, "w") as fh:
                fh.write('{"contig":"a1:%d-%dP","nsteps":60,"recycleSchedule":"medium"}' % (L, L))
            base = os.path.join(out_dir, f"{arm}-{L}.pdb")
            t = time.time()
            p = subprocess.run([os.path.join(REPO, "cf-rfd4p"), f"--job={job}", "--weights=" + int8,
                                f"--out={base}", f"--designs={N}"] + seed + extra, cwd=REPO, capture_output=True, text=True)
            if p.returncode: sys.exit(p.stdout[-800:] + p.stderr[-800:])
            files = [base] + [base[:-4] + f"_{k}.pdb" for k in range(2, N + 1)]
            print(f"{arm} L={L}: {N} designs in {time.time() - t:.0f} s", flush=True)
            designs += [(arm, L, f) for f in files]

    # refold every design's sequence on one resident cf-ef2
    root = os.path.join(out_dir, "ef2"); subprocess.run(["rm", "-rf", root]); jobs = os.path.join(root, "jobs"); os.makedirs(jobs)
    for i, (_, _, f) in enumerate(designs):
        seq = cas(f)[0]
        p = subprocess.run([os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), f"{root}/d{i}", f"--weights={trunk}",
                            f"--sequence={seq}"], cwd=REPO, capture_output=True, text=True)
        if p.returncode: sys.exit(p.stderr[-500:])
    server_cmd = [os.path.join(REPO, "cf-ef2"), "-", f"--weights={trunk}", f"--esmc-weights={tower}",
                  "--warm=96,800", "--passes=21", f"--serve={jobs}"]
    try:
        rows = refold_designs(server_cmd, root, jobs, designs, cwd=REPO)
    except RuntimeError as e:
        sys.exit(str(e))

    for L, _ in spec:
        for arm in ("off", "on"):
            r = [x for x in rows if x[0] == arm and x[1] == L]
            sc = np.array([x[2] for x in r]); pl = np.array([x[3] for x in r])
            print(f"L={L} {arm_flag} {arm:3s}  n={len(r):2d}  scRMSD median {np.median(sc):5.2f} mean {sc.mean():5.2f}  designable(<2A) "
                  f"{(sc < 2).sum():2d}/{len(r)}  pLDDT mean {pl.mean():5.1f}   each: " + " ".join(f"{v:.1f}" for v in sc))
    print("DESIGNABILITY-DONE")


if __name__ == "__main__":
    main()
