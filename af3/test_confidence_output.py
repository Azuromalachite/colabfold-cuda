"""Check full, summary and unscored output of a local cf-af3 checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def atoms(path):
    rows = [s.split() for s in path.read_text().splitlines() if s.startswith(("ATOM ", "HETATM "))]
    assert rows
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--family", default="af3")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "features").mkdir()
        family = f"--family={args.family}"
        seq = json.loads((root / "fixtures/bioemu2/6mrr.json").read_text())["sequences"][0]["protein"]["sequence"]
        subprocess.run([root / "cpp/featurise/af3-featurise", "features", "--no-weights", family, "--sequence=" + seq],
                       cwd=work, check=True)
        base = [root / "cf-af3", "features", f"--weights={args.bundle.resolve()}", family,
                "--no-fp8", "--recycles=1", "--steps=8", "--seed=7", "--samples=2"]
        if args.family == "chai1":
            base.append(f"--esm-weights={Path.home()}/.cache/localfold/af3am-esm2")
        for flags in (["--confidence=bad"], ["--confidence=none", "--confidence=full"]):
            r = subprocess.run([*base, *flags], cwd=work, capture_output=True, text=True, timeout=60)
            assert r.returncode and "--confidence=" in r.stderr, r.stderr
        for mode in ("none", "summary"):
            r = subprocess.run([*base, "--confidence=" + mode, "--seeds=7,7", "--out=bad.cif"],
                               cwd=work, capture_output=True, text=True)
            assert r.returncode and "duplicate seed 7" in r.stderr and not (work / "bad.cif").exists(), r.stderr
        if args.family == "boltz2":
            (work / "jobs").write_text(f"bad.cif --sequence={seq} --affinity=A\n")
            r = subprocess.run([root / "cf-af3", "--model=boltz2", f"--weights={args.bundle.resolve()}",
                                "--batch=jobs", "--confidence=none"], cwd=work, capture_output=True, text=True)
            assert r.returncode > 0 and "--affinity requires confidence" in r.stderr + r.stdout
            assert not (work / "bad.cif").exists()
        # A directional chain array belongs to EF2, not to this port.
        (work / "raw_pair_chains_iptm.npy").touch()
        for name, flags in [("ranked", []), ("raw", ["--confidence=none"])]:
            subprocess.run([*base, *flags, f"--out={name}.cif"], cwd=work, check=True)
        assert (work / "ranked_ranking_scores.csv").exists()
        short = work / "summary"
        short.mkdir()
        # A raw input's own files must never become the frontend's scratch files.
        private = work / "features/confidence"
        private.mkdir()
        sentinel = private / "ranked_confidences.json"
        sentinel.write_text("keep")
        subprocess.run([*base, "--confidence=summary", "--out=summary/ranked.cif"], cwd=work, check=True)
        assert list(private.iterdir()) == [sentinel] and sentinel.read_text() == "keep"
        expected = {p.name: p.read_bytes() for p in work.glob("ranked*") if p.suffix != ".json" or
                    p.name.endswith("_summary_confidences.json")}
        assert len(expected) == 7 and expected == {p.name: p.read_bytes() for p in short.iterdir()}
        r = subprocess.run([*base, "--confidence=summary", "--out=ranked.cif"], cwd=work, capture_output=True, text=True)
        assert r.returncode and "fresh output prefix" in r.stderr
        r = subprocess.run([*base, "--confidence=summary", "--samples=1", "--out=summary/ranked.cif"],
                           cwd=work, capture_output=True, text=True)
        assert r.returncode and "ranked_ranking_scores.csv" in r.stderr
        assert expected == {p.name: p.read_bytes() for p in short.iterdir()}
        assert (work / "raw_pair_chains_iptm.npy").read_bytes() == b""
        (work / "raw_pair_chains_iptm.npy").unlink()
        assert sorted(p.name for p in work.glob("raw*")) == ["raw.cif", "raw_sample0.cif", "raw_sample1.cif"]
        assert atoms(work / "raw.cif") == atoms(work / "raw_sample0.cif")
        for i in range(2):
            raw = atoms(work / f"raw_sample{i}.cif")
            ref = atoms(work / f"ranked_sample{i}.cif")
            assert all(float(row[14]) == 0 for row in raw)
            assert [row[:14] for row in raw] == [row[:14] for row in ref]
        before = (work / "ranked.cif").read_bytes()
        r = subprocess.run([*base, "--confidence=none", "--out=ranked.cif"], cwd=work, capture_output=True, text=True)
        assert r.returncode and "fresh output prefix" in r.stderr and (work / "ranked.cif").read_bytes() == before
        for suffix in ("summary_confidences", "affinity"):
            stale = work / f"raw_sample1_{suffix}.json"
            stale.touch()
            before = {p: p.read_bytes() for p in work.glob("raw*")}
            r = subprocess.run([*base, "--confidence=none", "--out=raw.cif", "--save-embeddings"],
                               cwd=work, capture_output=True, text=True)
            assert r.returncode and stale.name in r.stderr
            assert before == {p: p.read_bytes() for p in work.glob("raw*")}
            stale.unlink()
        stale = work / "summary/ranked_sample1_affinity.json"
        stale.touch()
        r = subprocess.run([*base, "--confidence=summary", "--out=summary/ranked.cif"],
                           cwd=work, capture_output=True, text=True)
        assert r.returncode and stale.name in r.stderr
        if args.family == "af3":
            job = root / "fixtures/rcsb/6mrr.cif.zst"
            (work / "held.cif").write_text("old structure")
            (work / "held_ranking_scores.csv").write_text("old ranking")
            (work / "held_sample1_summary_confidences.json").mkdir()
            (work / "jobs").write_text(f"bad.cif --job={job} --confidence=invalid\n"
                                       f"duplicate.cif --job={job} --confidence=none --confidence=full\n"
                                       f"held.cif --job={job}\nnext.cif --job={job}\n")
            r = subprocess.run([root / "cf-af3", f"--weights={args.bundle.resolve()}", "--batch=jobs",
                                "--steps=8", "--recycles=1", "--samples=2", "--confidence=summary"],
                               cwd=work, capture_output=True, text=True, timeout=120)
            log = r.stdout + r.stderr
            assert r.returncode == 1 and "line 1," in log and "line 2," in log, log
            assert not list(work.glob("bad*")) and not list(work.glob("duplicate*"))
            assert "held_sample1_summary_confidences.json" in log and "-> " + str(work / "held.cif") not in log
            assert (work / "held.cif").read_text() == "old structure"
            assert (work / "held_ranking_scores.csv").read_text() == "old ranking"
            assert (work / "next.cif").exists() and (work / "next_ranking_scores.csv").is_file()
            assert not (work / "next_confidences.json").exists()

            (work / "blocked_ranking_scores.csv").mkdir()
            r = subprocess.run([*base, "--confidence=summary", "--out=blocked.cif"], cwd=work,
                               capture_output=True, text=True, timeout=60)
            assert r.returncode == 1 and "blocked_ranking_scores.csv" in r.stderr, r.stderr
            assert not (work / "blocked.cif").exists() and "-> blocked.cif" not in r.stdout and "best:" not in r.stdout
        if args.family == "af3" and Path("/dev/full").exists():
            for ext in ("cif", "pdb"):
                for suffix in ("", "_sample1"):
                    name = "lost" + str(len(suffix))
                    path = work / f"{name}{suffix}.{ext}"
                    path.symlink_to("/dev/full")
                    r = subprocess.run([*base, "--confidence=none", f"--out={name}.{ext}"],
                                       cwd=work, capture_output=True, text=True, timeout=60)
                    assert r.returncode and path.name in r.stderr, r.stderr
            for mode, suffix in [("full", "confidences"), ("summary", "summary_confidences")]:
                path = work / f"{mode}_{suffix}.json"
                path.symlink_to("/dev/full")
                r = subprocess.run([*base, "--samples=1", f"--confidence={mode}", f"--out={mode}.cif"],
                                   cwd=work, capture_output=True, text=True)
                assert r.returncode == 1 and path.name in r.stderr, r.stderr
                assert f"-> {mode}.cif" not in r.stdout
        print(args.family, "confidence output checks passed")


if __name__ == "__main__":
    main()
