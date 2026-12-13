#!/usr/bin/env python3
"""steptrace.py <nsys sqlite> [fold|step|gaps|seq <kernel> [n]]: a warm cf-af3 fold from an nsys trace, by what each
kernel ADDS to the critical path (plain durations overlap and mislead).
  nsys profile -o $S/t --force-overwrite true --trace=cuda --cuda-graph-trace=node ./cf-af3 --batch=$S/p522-b.txt --model=af3 --recycles=10 --samples=5
  nsys export --type sqlite -o $S/t.sqlite --force-overwrite true $S/t.nsys-rep
fold: the warm job's kernels ranked; step: one denoiser step (between two stepPreCopyK) by kernel; gaps: idle GPU by
the kernels on either side; seq: the launch sequence around a mid-run launch of a kernel."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "fold"
rows = db.execute("select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,k.blockX from CUPTI_ACTIVITY_KIND_KERNEL k "
                  "join StringIds s on k.shortName=s.id order by k.start").fetchall()
n = len(rows)
g, i = max((rows[k + 1][0] - rows[k][1], k) for k in range(n // 3, n - 1)); warm = rows[i + 1:]    # the second job
def key(r): return r[2][:44] + (" g%d,%d,%d b%d" % r[3:7] if r[2].startswith("Kernel") or "gemm" in r[2] else "")
def rank(seg, top):
    inc = collections.Counter(); cnt = collections.Counter(); pe = seg[0][0]
    for r in seg: inc[key(r)] += max(0, r[1] - max(pe, r[0])) / 1e3; cnt[key(r)] += 1; pe = max(pe, r[1])
    tot = sum(inc.values()); print("span %.1f ms, critical path %.1f ms" % ((seg[-1][1] - seg[0][0]) / 1e6, tot / 1e3))
    for k, v in inc.most_common(top): print("%10.1f us %5.1f%% %6d x %8.1f  %s" % (v, v / tot * 100, cnt[k], v / cnt[k], k))
if mode == "fold": rank(warm, 32)
elif mode == "step":
    c = [j for j, r in enumerate(warm) if r[2] == "stepPreCopyK"]; rank(warm[c[-50]:c[-49]], 40)
elif mode == "gaps":
    pe = warm[0][1]; by = collections.Counter(); cn = collections.Counter()
    for j in range(1, len(warm)):
        r = warm[j]
        if r[0] > pe: by[(warm[j - 1][2][:26], r[2][:26])] += (r[0] - pe) / 1e6; cn[(warm[j - 1][2][:26], r[2][:26])] += 1
        pe = max(pe, r[1])
    print("idle %.1f ms of %.0f" % (sum(by.values()), (warm[-1][1] - warm[0][0]) / 1e6))
    for k, v in by.most_common(16): print("%8.2f ms %6d x  %s -> %s" % (v, cn[k], k[0], k[1]))
elif mode == "seq":
    name = sys.argv[3]; cntn = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    idx = [j for j, r in enumerate(warm) if r[2] == name]; j = idx[len(idx) * 3 // 4]
    seg = warm[j - 3:j + cntn]; t0 = seg[0][0]; pe = seg[0][1]
    for r in seg:
        print("%9.1f %9.1f +%7.1f  %-40s %s" % ((r[0] - t0) / 1e3, (r[1] - t0) / 1e3, max(0, r[1] - pe) / 1e3, r[2][:40], r[3:])); pe = max(pe, r[1])
