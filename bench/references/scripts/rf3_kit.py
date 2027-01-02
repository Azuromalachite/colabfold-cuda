# rf3_kit.py <mode> <cfg> <case>: rf3_h2h_r4.py run in the Anthropic rosettafold3 kit's opt interpreter with ROSETTAFOLD3_OPT=<mode> (its README: `source configs/<card>.env && ROSETTAFOLD3_OPT=<mode> opt/venv/bin/python -m rf3.cli fold`)
# rf3_h2h.py: RoseTTAFold3 (foundry, rf3_foundry_01_24_latest_remapped.ckpt) through rf3_run.py - two copies of each case in
# one process, each prediction's validation step timed; 4 passes (n_recycles 4), 200 steps, 1 sample, early stop off
import json, os, re, subprocess, sys, time, threading, pathlib, shutil
MODE, CFG = sys.argv[1], sys.argv[2]
cases = json.load(open("cases.json")); only = sys.argv[3:] or list(cases)
H = os.path.expanduser("~")
def peak_watch(stop, out):
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        out.append(int(v.split()[0])); time.sleep(0.2)
import shlex
E2E = os.environ.get("E2E") == "1"  # e2e_all.sh: one fold per fresh process
KENV = dict(os.environ); KENV["ROSETTAFOLD3_OPT"] = MODE if MODE != "stock" else ""; KENV["ROSETTAFOLD3_OPT_CKPT"] = f"{H}/uplift/rf3w/rf3_foundry_01_24_latest_remapped.ckpt"
if MODE == "stock":
    PY = f"{H}/uplift/rf3kit-venv/bin/python"
else:
    PY = f"{H}/uplift/repo/rosettafold3/opt/venv/bin/python"
_dump = subprocess.run(["bash", "-c", f"source {H}/uplift/repo/rosettafold3/configs/{CFG}.env >&2 && env -0"], capture_output=True, text=True, env=KENV, cwd=f"{H}/uplift/repo/rosettafold3")
assert _dump.returncode == 0, _dump.stderr[-800:]
KENV = dict(x.split("=", 1) for x in _dump.stdout.split("\0") if "=" in x)
if MODE == "stock": KENV = {k: v for k, v in KENV.items() if not k.startswith(("ROSETTAFOLD3_OPT", "MODEL_OPT"))}
print("kit env:", {k: v for k, v in KENV.items() if k.startswith(("ROSETTAFOLD3", "MODEL_OPT"))}, flush=True)
res = {}
for name in only:
    seq, a3m = cases[name]
    comp = {"seq": seq, "chain_id": "A"}
    if a3m: comp["msa_path"] = a3m
    work = pathlib.Path("rf3") / ("one-fold" if E2E else "")
    work.mkdir(parents=True, exist_ok=True)
    jp = pathlib.Path(f"{work}/{name}_r4.json").absolute()
    jp.write_text(json.dumps([{"name": f"{name}_{i}", "components": [comp]} for i in range(1 if E2E else 2)]))
    out = pathlib.Path(f"{work}/outkit{MODE}-{name}").absolute()
    if out.exists(): shutil.rmtree(out)
    stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
    t0 = time.time()
    p = subprocess.run([PY, f"{H}/h2h/rf3_kit_run.py", "fold", f"inputs={jp}",
                        f"ckpt_path={H}/uplift/rf3w/rf3_foundry_01_24_latest_remapped.ckpt", f"out_dir={out}",
                        "n_recycles=4", "diffusion_batch_size=1", "num_steps=200", "seed=1", "early_stopping_plddt_threshold=null"],
                       capture_output=True, text=True, env=KENV)
    t = time.time() - t0; stop.set(); th.join()
    open(f"{work}/{name}_kit_{MODE}.log","w").write(p.stdout + p.stderr)
    ms = [float(x) for x in re.findall(r"H2H validation_step (\d+) ms", p.stdout + p.stderr)]
    if p.returncode or len(ms) < (1 if E2E else 2): print(name, "FAILED", (p.stdout + p.stderr)[-2000:]); continue
    if E2E:
        # The end-to-end measurement ends with a saved structure, as in if2_fast.py.
        if not any(q.is_file() and q.stat().st_size for q in out.rglob("*")
                   if q.name.lower().endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz", ".pdb", ".pdb.gz"))):
            print(name, "FAILED: no nonempty structure", flush=True)
            continue
        print("e2e rf3 kit", MODE, name, {"process_s": round(t, 1)}, flush=True)
        continue
    res[name] = {"process_s": round(t, 1), "first_ms": round(ms[0]), "warm_ms": round(ms[1]), "gpu_peak_mib": max(mem)}
    print("rf3 kit", MODE, name, res[name], flush=True)
# Only the two-prediction run owns the warm record, including an empty failed run.
if not E2E: json.dump(res, open(f"rf3_kit_{MODE}.json", "w"), indent=1)
