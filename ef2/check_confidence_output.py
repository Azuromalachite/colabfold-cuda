"""Compare EF2 coordinates with and without scoring, including multiple samples."""
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryDirectory
from check_inference import INPUT, FLAGS, ROOT, run, weights


def atoms(path):
    rows = [s.split() for s in path.read_text().splitlines() if s.startswith(("ATOM ", "HETATM "))]
    assert rows
    return rows


def check(work):
    base = [INPUT, *FLAGS]
    raw = [*base, "--confidence=none"]
    for bad in [["--confidence=bad"], ["--confidence=prepared-summary"], ["--confidence"], ["--confidence=full", "--confidence=none"]]:
        run(work, *base, *bad, error="--confidence=")
    if Path("/dev/full").exists():
        for ext in ("cif", "pdb"):
            for suffix in ("", "_sample1"):
                name = "lost" + str(len(suffix))
                path = work / f"{name}{suffix}.{ext}"
                path.symlink_to("/dev/full")
                run(work, *raw, "--samples=2", f"--out={name}.{ext}", error=path.name)
        for mode, suffix in [("full", "confidences"), ("summary", "summary_confidences")]:
            path = work / f"failed_{mode}_{suffix}.json"
            path.symlink_to("/dev/full")
            run(work, *base, f"--confidence={mode}", f"--out=failed_{mode}.cif", error=path.name)
    short = work / "summary"
    short.mkdir()
    for flag in ("--confidence-arrays", "--embeddings-only"):
        run(work, *raw, flag, error="--confidence=none")
    for count in (1, 3):
        extras = [f"--samples={count}"]
        for name, args in [("scored", [*base, "--confidence-arrays"]),
                           ("summary/scored", [*base, "--confidence=summary", "--confidence-arrays"]), ("raw", raw)]:
            run(work, *args, *extras, f"--out={name}.cif")
        expected = {p.name: p.read_bytes() for p in work.glob("scored*") if p.suffix != ".json" or
                    p.name.endswith("_summary_confidences.json")}
        assert "scored_pae.npy" in expected and "scored_summary_confidences.json" in expected
        assert expected == {p.name: p.read_bytes() for p in short.iterdir()}
        run(work, *base, "--confidence=summary", "--out=scored.cif", error="fresh output prefix")
        for i in range(count):
            suffix = f"_sample{i}" if count > 1 else ""
            x = atoms(work / f"raw{suffix}.cif")
            y = atoms(work / f"scored{suffix}.cif")
            assert [r[:14] for r in x] == [r[:14] for r in y]
            assert all(float(r[14]) == 0 for r in x)
            if not i:
                assert x == atoms(work / "raw.cif")
        assert not list(work.glob("raw*.json"))
    run(work, *base, "--confidence=summary", "--out=summary/scored.cif", error="scored_ptm.npy")
    assert expected == {p.name: p.read_bytes() for p in short.iterdir()}
    stale = work / "raw_sample2_pae.npy"
    stale.touch()
    before = {p: p.read_bytes() for p in work.glob("raw*")}
    run(work, *raw, "--samples=3", "--save-embeddings", "--out=raw.cif", error=stale.name)
    assert before == {p: p.read_bytes() for p in work.glob("raw*")}


def raw_input(work):
    trunk, tower = weights("ef2-fast-600m")
    features = work / "features"
    features.mkdir()
    subprocess.run([ROOT / "cpp/featurise/ef2-featurise", features, f"--weights={trunk}", INPUT], cwd=work, check=True)
    sentinel = features / "confidence/fold_confidences.json"
    sentinel.parent.mkdir()
    sentinel.write_text("keep")
    args = ["features", f"--weights={trunk}", f"--esmc-weights={tower}", *FLAGS, "--out=fold.cif"]
    for bad in (["--confidence=bad"], ["--confidence=none", "--confidence=full"]):
        run(work, *args, *bad, error="--confidence=")
    run(work, *args, "--confidence=summary")
    run(work, *args[:-1], "--samples=2", "--confidence=summary", "--out=/dev/null")
    assert sentinel.read_text() == "keep"
    assert (work / "fold_summary_confidences.json").is_file() and not (work / "fold_confidences.json").exists()


def batch(work):
    # All four CIFs use the same server. The last line inherits the original summary default.
    job = ROOT / "fixtures/rcsb/6mrr.cif.zst"
    modes = {"first": "", "full": " --confidence=full", "none": " --confidence=none", "last": ""}
    (work / "jobs").write_text("".join(f"{name}.cif --job={job}{flag}\n" for name, flag in modes.items()))
    run(work, *FLAGS, "--confidence=summary", "--batch=jobs")
    for name in modes:
        assert (work / f"{name}.cif").is_file()
        assert (work / f"{name}_confidences.json").exists() == (name == "full")
        summary = work / f"{name}_summary_confidences.json"
        if name == "none":
            assert not summary.exists()
        else:
            assert summary.read_bytes() == (work / "full_summary_confidences.json").read_bytes()

    # Explicit arrays belong beside each published structure, including prepared samples.
    for mode in ("summary", "full"):
        run(work, *FLAGS, f"--job={job}", "--samples=2", "--confidence-arrays",
            f"--confidence={mode}", f"--out=arrays_{mode}.cif")
    for sample in ("", "_sample0", "_sample1"):
        for key in ("pae", "plddt", "ptm", "iptm", "pair_chains_iptm"):
            suffix = f"{sample}_{key}.npy"
            assert (work / ("arrays_summary" + suffix)).read_bytes() == (work / ("arrays_full" + suffix)).read_bytes()

    # A failed prepared publication must leave an unrelated file alone and let the next job finish.
    previous = work / "untouched"
    previous.write_text("keep")
    (work / "failed_summary_confidences.json").symlink_to(previous)
    (work / "jobs").write_bytes(f"bad.cif --job={job} --confidence=bad\r\n"
                                f"duplicate.cif --job={job} --confidence=full --confidence=none\r\n"
                                f"failed.cif --job={job} --confidence=summary\r\n"
                                f"after.cif --job={job} --confidence=none\r\n".encode())
    r = subprocess.run([ROOT / "cf-ef2", *FLAGS, "--batch=jobs"], cwd=work, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "failed_summary_confidences.json" in r.stdout + r.stderr, (r.stdout, r.stderr)
    assert "line 1," in r.stdout and "line 2," in r.stdout, r.stdout
    assert not list(work.glob("bad*")) and not list(work.glob("duplicate*"))
    assert previous.read_text() == "keep" and not (work / "failed.cif").exists()
    assert (work / "after.cif").is_file()

    r = subprocess.run([ROOT / "cf-ef2", *FLAGS, f"--job={job}", "--confidence=summary", "--detach-output",
                        "--out=failed.cif"], cwd=work, capture_output=True, text=True, timeout=120)
    assert r.returncode and "ef2: done" not in r.stdout and previous.read_text() == "keep"

    # Writer failures must fail the job, not terminate the server's frame thread.
    frames = work / "blocked"
    (frames / "frame-0001-0001.pdb.tmp").mkdir(parents=True)
    (work / "jobs").write_text(f"failed_frame.cif {INPUT} --steps=1 --frames=blocked\nnext.cif {INPUT}\n")
    r = subprocess.run([ROOT / "cf-ef2", *FLAGS, "--batch=jobs"], cwd=work, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "frame-0001-0001.pdb.tmp" in r.stdout + r.stderr, (r.stdout, r.stderr)
    assert (work / "next.cif").is_file() and not (work / "failed_frame.cif").exists()


def server(work):
    job = ROOT / "fixtures/rcsb/6mrr.cif.zst"
    folder = work / "server"
    for default in ("summary", "full"):
        pid = folder / "pid"
        pid.unlink(missing_ok=True)
        proc = subprocess.Popen([ROOT / "cf-ef2", *FLAGS, f"--confidence={default}", f"--serve={folder}"],
                                cwd=work, stdout=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if pid.exists() and pid.read_text().strip():
                    break
                assert proc.poll() is None
                time.sleep(0.05)
            assert pid.read_text().strip() == str(proc.pid)
            assert (folder / "flags").read_text().strip() == f"--confidence={default}"
            for name, flags in (("override", ["--confidence=none"]), ("inherit", [])):
                stem = f"{default}_{name}"
                run(work, f"--job={job}", f"--server={folder}", f"--out={stem}.cif", *flags)
                assert (work / f"{stem}.cif").is_file()
                assert (work / f"{stem}_summary_confidences.json").exists() == (name == "inherit")
                assert (work / f"{stem}_confidences.json").exists() == (name == "inherit" and default == "full")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
        raw_input(Path(folder))
        batch(Path(folder))
        server(Path(folder))
    print("ESMFold2 confidence output checks passed")
