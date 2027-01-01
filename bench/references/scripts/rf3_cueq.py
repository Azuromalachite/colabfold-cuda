# rf3_cueq.py: rf3_h2h_r4.py with cuEquivariance 0.14 (cu13) installed in venv_rf3 - RF3 uses it automatically when importable
# rf3_h2h.py: RoseTTAFold3 (foundry, rf3_foundry_01_24_latest_remapped.ckpt) through rf3_run.py - two copies of each case in
# one process, each prediction's validation step timed; 4 passes (n_recycles 4), 200 steps, 1 sample, early stop off
import json, os, re, subprocess, sys, time, threading, pathlib, shutil
cases = json.load(open("cases.json")); only = sys.argv[1:] or list(cases)
H = os.path.expanduser("~")
def peak_watch(stop, out):
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        out.append(int(v.split()[0])); time.sleep(0.2)
res = {}
for name in only:
    seq, a3m = cases[name]
    comp = {"seq": seq, "chain_id": "A"}
    if a3m: comp["msa_path"] = a3m
    jp = pathlib.Path(f"rf3/{name}_r4.json").absolute(); jp.write_text(json.dumps([{"name": f"{name}_{i}", "components": [comp]} for i in range(2)]))
    out = pathlib.Path(f"rf3/outcueq-{name}").absolute(); shutil.rmtree(out, ignore_errors=True)
    stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
    t0 = time.time()
    p = subprocess.run([f"{H}/venv_rf3/bin/python", f"{H}/h2h/rf3_run.py", "fold", f"inputs={jp}",
                        f"ckpt_path={H}/.foundry/checkpoints/rf3_foundry_01_24_latest_remapped.ckpt", f"out_dir={out}",
                        "n_recycles=4", "diffusion_batch_size=1", "num_steps=200", "seed=1", "early_stopping_plddt_threshold=null"],
                       capture_output=True, text=True)
    open(f"rf3/{name}_cueq.log","w").write(p.stdout + p.stderr)
    t = time.time() - t0; stop.set(); th.join()
    ms = [float(x) for x in re.findall(r"H2H validation_step (\d+) ms", p.stdout + p.stderr)]
    if p.returncode or len(ms) < 2: print(name, "FAILED", (p.stdout + p.stderr)[-2000:]); continue
    res[name] = {"process_s": round(t, 1), "first_ms": round(ms[0]), "warm_ms": round(ms[1]), "gpu_peak_mib": max(mem)}
    print("rf3 cueq", name, res[name], flush=True)
json.dump(res, open("rf3_cueq.json", "w"), indent=1)
