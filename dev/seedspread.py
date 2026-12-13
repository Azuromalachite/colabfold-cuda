#!/usr/bin/env python3
"""The seed-spread acceptance test: is a faster build's output inside the reference build's own seed-to-seed spread?

The other group's rule for an approximate mode (bioRxiv 2026.11.29.770035, e.g. S1.3): its predictions' CA RMSD to the
reference's seed-42 structure must fall, AS A WHOLE, inside the spread the reference itself shows across seeds. Here:

  anchor   the reference binary's structure at --anchor (42)
  ref      the reference binary at each of --seeds: CA RMSD to the anchor   (the model's own spread)
  new      the candidate binary at the same seeds:  CA RMSD to the anchor

and the candidate PASSES when all three hold:
  1. a one-sided Mann-Whitney test does not find new's distances larger than ref's (p >= 0.05);
  2. new's median distance is no more than ref's 90th percentile;
  3. REPORTED, NOT A CONDITION (the user, 2026-12-13: "no need for strict plddt cutoff"): new's mean pLDDT minus ref's, with
     twice its standard error. --plddt-drop=<points> makes it one. On these targets the shift is systematic - the same on
     every seed, sd of the mean 0.1-0.3 - so read it: a point is ten seeds' spread.
  4. several chains: the same as 1-2 with each chain superposed alone (a homomer's arrangement can vary by 10+ A between
     the reference's own seeds - ESMFold2 on a 522-residue homodimer: 13-28 A - which hides a change to the fold itself).
(1-2 are our reading of "as a whole"; 3 is the size of the pLDDT shifts the paper reports, 0.05-0.11; 4 is ours.)

  python3 dev/seedspread.py --ref=<main's cf-af3> --new=./cf-af3 --input=<batch file> [--seeds=1-12] [--anchor=42]
                            [--ref-args="..."] [--new-args="..."] -- --model=boltz2 --recycles=10 --samples=5

With --keep=<dir> the reference's folds are made once and read back after (a quick screen: --seeds=1-4 at one size; the
full test before a push that changes the arithmetic - a byte-identical change needs neither, compare checksums).
--input is a --batch file; its LAST line's input flags are the job (its output path is replaced). THE REFERENCE FOR ACCURACY IS MAIN'S BUILD, not the speed baseline 28175e1: main carries Chai-1 fixes (its confidence head's
weights among them) that move Chai-1's pLDDT by 0.6 at 522 tokens with no approximation involved. Everything after
`--` goes to both binaries. cf-ef2: a structure a seed. cf-af3: one job over all the seeds, every sample of every seed a
structure (--samples=5 and --seeds=1-4 are twenty), the anchor seed 42's sample 0. Equal-length chains
(a homomer of 2-4) are matched to the anchor's in the order that fits best. Exit status 0 = pass, 1 = fail,
2 = a run that did not produce its structures. Run it at 261 AND at 500+ tokens: 8-bit forms have failed only at length.
"""
import math, os, shlex, subprocess, sys, tempfile


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def read_ca(path):
    xyz, b, ch = [], [], []
    for l in open(path):
        if l.startswith("ATOM") and l[12:16] == " CA ":
            xyz.append((float(l[30:38]), float(l[38:46]), float(l[46:54]))); b.append(float(l[60:66])); ch.append(l[21])
    return Structure(xyz, b, ch)


class Structure(tuple):
    """(xyz, pLDDT); .chains = each chain's slice of them, in file order"""
    def __new__(cls, xyz, b, ch):
        self = tuple.__new__(cls, (xyz, b)); self.chains = []
        for i, c in enumerate(ch):
            if i == 0 or c != ch[i - 1]: self.chains.append([i, i + 1])
            else: self.chains[-1][1] = i + 1
        return self


def distance(new, anchor):
    """CA RMSD to the anchor; equal-length chains (2-4 of them: a homomer) in the order that fits best"""
    import itertools
    xyz, cs = new[0], new.chains
    if not (2 <= len(cs) <= 4) or len({b - a for a, b in cs}) != 1: return rmsd(xyz, anchor[0])
    return min(rmsd([p for k in perm for p in xyz[cs[k][0]:cs[k][1]]], anchor[0]) for perm in itertools.permutations(range(len(cs))))


def rmsd(a, b):
    import numpy as np
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape or not len(a): raise SystemExit("structures of different sizes")
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return math.sqrt(max(0.0, ((a ** 2).sum() + (b ** 2).sum() - 2 * (s[0] + s[1] + d * s[2])) / len(a)))


def chain_distance(new, anchor):
    """each chain superposed on the anchor's same chain alone, the mean: the fold without the chains' arrangement"""
    cs = new.chains
    return sum(rmsd(new[0][a:b], anchor[0][a:b]) for a, b in cs) / len(cs)


def mann_whitney_greater(x, y):
    """P(the ranks of x are this much above y's by chance): normal approximation, ties and continuity corrected."""
    allv = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    ranks, i, tie = [0.0] * len(allv), 0, 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2 + 1
        t = j - i + 1; tie += t ** 3 - t; i = j + 1
    n1, n2 = len(x), len(y); n = n1 + n2
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0: return 1.0
    z = (u - n1 * n2 / 2 - 0.5) / math.sqrt(var)
    return 0.5 * math.erfc(z / math.sqrt(2))


def pct(v, q):
    v = sorted(v); k = (len(v) - 1) * q; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def run(binary, extra, shared, job, seeds, tag, work):
    """every structure of every seed, as {seed: [Structure, ...]} - cf-ef2: a batch line a seed (its line takes --seed), one
    structure each; any other binary (cf-af3): ONE job with --seeds=..., whose every sample is written as
    <out>_seed<N>_sample<k>.pdb (so --samples=5 gives five structures a seed for one trunk each)"""
    import glob
    ef2 = "ef2" in os.path.basename(binary)
    batch = os.path.join(work, tag + ".txt")
    base = os.path.join(work, tag)
    files = lambda sd: [os.path.join(work, "%s-seed%d.pdb" % (tag, sd))] if ef2 else sorted(glob.glob("%s_seed%d_sample*.pdb" % (base, sd)))
    with open(batch, "w") as f:
        if ef2:
            for sd in seeds: f.write("%s %s --seed=%d\n" % (files(sd)[0], job, sd))
        else: f.write("%s.pdb %s\n" % (base, job))
    cmd = [binary] + shared + extra + ([] if ef2 else ["--seeds=" + ",".join(map(str, seeds))]) + ["--batch=" + batch]
    # the reference's folds do not change: kept in --keep, they are read back when the same command made them
    stamp = os.path.join(work, tag + ".cmd"); key = " ".join(cmd) + "\n" + job + "\n" + ",".join(map(str, seeds))
    have = lambda: all(files(sd) and all(os.path.exists(o) for o in files(sd)) for sd in seeds)
    if not (tag == "ref" and os.path.exists(stamp) and open(stamp).read() == key and have()):
        for sd in seeds:
            for o in files(sd):
                if os.path.exists(o): os.remove(o)
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        open(os.path.join(work, tag + ".log"), "w").write(r.stdout)
        if r.returncode or not have():
            sys.stderr.write("%s: exit %d, structures missing; log %s\n" % (" ".join(cmd), r.returncode, os.path.join(work, tag + ".log")))
            sys.exit(2)
        open(stamp, "w").write(key)
    return {sd: [read_ca(o) for o in files(sd)] for sd in seeds}


def main():
    argv = sys.argv[1:]
    shared = []
    if "--" in argv: k = argv.index("--"); shared = argv[k + 1:]; argv = argv[:k]
    opt = {"seeds": "1-12", "anchor": "42", "ref-args": "", "new-args": "", "keep": "", "plddt-drop": ""}
    for a in argv:
        if not a.startswith("--") or "=" not in a: raise SystemExit(__doc__)
        k, v = a[2:].split("=", 1); opt[k] = v
    for need in ("ref", "new", "input"):
        if need not in opt: raise SystemExit(__doc__)
    seeds = parse_seeds(opt["seeds"]); anchor = int(opt["anchor"])
    if anchor in seeds: raise SystemExit("--anchor must not be one of --seeds")
    lines = [l for l in open(opt["input"]).read().split("\n") if l.strip()]
    job = lines[-1].split(" ", 1)[1]
    work = opt["keep"] or tempfile.mkdtemp(prefix="seedspread-")
    os.makedirs(work, exist_ok=True)
    ref = run(opt["ref"], shlex.split(opt["ref-args"]), shared, job, [anchor] + seeds, "ref", work)
    new = run(opt["new"], shlex.split(opt["new-args"]), shared, job, seeds, "new", work)
    anchor_s = ref[anchor][0]; a_xyz = anchor_s[0]
    ref = [anchor_s] + [x for sd in seeds for x in ref[sd]]
    new = [x for sd in seeds for x in new[sd]]
    d_ref = [distance(x, ref[0]) for x in ref[1:]]
    d_new = [distance(x, ref[0]) for x in new]
    pl_ref = [sum(b) / len(b) for _, b in ref[1:]]
    pl_new = [sum(b) / len(b) for _, b in new]
    n = len(d_new)
    mean = lambda v: sum(v) / len(v)
    sd = lambda v: math.sqrt(sum((x - mean(v)) ** 2 for x in v) / max(1, len(v) - 1))
    p = mann_whitney_greater(d_new, d_ref)
    dpl = mean(pl_new) - mean(pl_ref)
    se = math.sqrt(sd(pl_new) ** 2 / n + sd(pl_ref) ** 2 / len(d_ref))
    tol = float(opt["plddt-drop"]) if opt["plddt-drop"] else None
    c1 = p >= 0.05
    c2 = pct(d_new, 0.5) <= pct(d_ref, 0.9)
    multi = len(ref[0].chains) > 1
    if multi:
        k_ref = [chain_distance(x, ref[0]) for x in ref[1:]]; k_new = [chain_distance(x, ref[0]) for x in new]
        pk = mann_whitney_greater(k_new, k_ref)
        c4 = pk >= 0.05 and pct(k_new, 0.5) <= pct(k_ref, 0.9)
    c3 = tol is None or dpl >= -tol
    print("seed-spread test: %d tokens' CA atoms, %d seeds, %d structures, anchor seed %d (%s)" % (len(a_xyz), len(seeds), n, anchor, work))
    for name, d, pl in (("ref", d_ref, pl_ref), ("new", d_new, pl_new)):
        print("  %s  CA RMSD to anchor: median %.3f  mean %.3f  p10 %.3f  p90 %.3f  max %.3f A   mean pLDDT %.2f (sd %.2f)"
              % (name, pct(d, 0.5), mean(d), pct(d, 0.1), pct(d, 0.9), max(d), mean(pl), sd(pl)))
    print("  1. new not farther than ref (Mann-Whitney, one-sided p = %.3f, needs >= 0.05): %s" % (p, "ok" if c1 else "FAIL"))
    print("  2. new's median %.3f <= ref's 90th percentile %.3f: %s" % (pct(d_new, 0.5), pct(d_ref, 0.9), "ok" if c2 else "FAIL"))
    print("  3. mean pLDDT new - ref = %+.2f +- %.2f (%s)" % (dpl, 2 * se, "reported, not a condition" if tol is None else "allowed -%.2f: %s" % (tol, "ok" if c3 else "FAIL")))
    ok = c1 and c2 and c3
    if multi:
        print("  4. each chain alone (%d chains): ref median %.3f p90 %.3f, new median %.3f p90 %.3f A, p = %.3f: %s"
              % (len(ref[0].chains), pct(k_ref, 0.5), pct(k_ref, 0.9), pct(k_new, 0.5), pct(k_new, 0.9), pk, "ok" if c4 else "FAIL"))
        ok = ok and c4
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
