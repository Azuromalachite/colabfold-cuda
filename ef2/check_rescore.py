"""Check one-trunk scoring against a fold and the same poses in different orders."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_inference import INPUT, SEQ, run


def external(work):
    # An independent atom table, with authored residue numbers distinct from the model indices.
    job = {"name": "fixture", "modelSeeds": [7], "residueNumbering": {"TEST": [11, 17]},
           "sequences": [{"protein": {"id": "TEST", "sequence": "GG"}},
                         {"ligand": {"id": "ION", "ccdCodes": ["CA"]}}]}
    (work / "target.json").write_text(json.dumps(job))
    table = """data_test
LOOP_
_atom_site.label_asym_id
_atom_site.auth_seq_id
_atom_site.type_symbol
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ION 1 Ca CA CA 4 3 2
TEST 17 O GLY O 5 1 0
TEST 17 C GLY C 5 0 0
TEST 17 C GLY CA 4 -1 0
TEST 17 N GLY N 3 0 0
TEST 11 O GLY O 2 1 0
TEST 11 C GLY C 2 0 0
TEST 11 C GLY CA 1 -1 0
TEST 11 N GLY N 0 0 0
"""
    name = ' pose,"X".cif'
    (work / name).write_text(table)
    (work / name.strip()).write_text("wrong file")
    (work / "external.list").write_bytes(f"# comment\r\n\r\n{name}\r\n".encode())
    args = ["--job=target.json", "--score-structures=external.list", "--passes=1", "--confidence=summary"]
    run(work, *args, "--out=ranked")
    with (work / "ranked_pose_ranking_scores.csv").open() as f:
        row, = csv.DictReader(f)
    assert row["structure"] == name and row["pose"] == "1"
    assert {p.name for p in work.glob("ranked*")} == {"ranked_pose_1_summary_confidences.json", "ranked_pose_ranking_scores.csv"}
    (work / name).write_text(table.replace("TEST 17", "TEST 2"))
    run(work, *args, "--out=wrong", error="unknown or duplicate atom")
    assert not list(work.glob("wrong*"))


def check(work):
    args = [INPUT, "--passes=2", "--seed=7", "--confidence-arrays"]
    run(work, *args, "--steps=8", "--out=own.cif")
    poses = work / "poses"
    poses.mkdir()
    lines = (work / "own.cif").read_text().splitlines()
    ids = [i for i, line in enumerate(lines) if line.startswith(("ATOM ", "HETATM "))]
    assert ids
    reverse = lines.copy()
    for i, j in zip(ids, reversed(ids)):
        reverse[i] = lines[j]
    (poses / "reverse.cif").write_text("\n".join(reverse) + "\n")
    moved = lines.copy()
    for i in ids:
        fields = lines[i].split()
        if fields[6] == "B":
            fields[10] = str(float(fields[10]) + 100)
            moved[i] = " ".join(fields)
    (poses / "moved.cif").write_text("\n".join(moved) + "\n")
    manifest = poses / "list"
    manifest.write_text("../own.cif\nmoved.cif\nreverse.cif\n")
    score = [*args, "--score-structures=poses/list"]
    valid = manifest.read_bytes()
    manifest.write_bytes(b"../own.cif\n../own.cif\x00suffix\n")
    run(work, *score, "--out=invalid", error="NUL byte")
    assert not list(work.glob("invalid*"))
    manifest.write_bytes(valid)
    run(work, *score, "--confidence=none", "--out=unscored", error="one local sequence")
    assert not list(work.glob("unscored*"))
    run(work, *score, "--out=result")
    suffixes = {"confidences.json", "summary_confidences.json", "plddt.npy", "pae.npy",
                "ptm.npy", "iptm.npy", "pair_chains_iptm.npy"}
    expected = {f"{i}_{suffix}" for i in range(1, 4) for suffix in suffixes} | {"ranking_scores.csv"}
    assert {p.name[len("result_pose_"):] for p in work.glob("result_pose_*")} == expected
    run(work, *score, "--out=brief", "--confidence=summary")
    brief = expected - {f"{i}_confidences.json" for i in range(1, 4)}
    assert {p.name[len("brief_pose_"):] for p in work.glob("brief_pose_*")} == brief
    for path in work.glob("result_pose_*"):
        suffix = path.name[len("result"):]
        other = work / ("brief" + suffix)
        if suffix.endswith("_confidences.json") and not suffix.endswith("_summary_confidences.json"):
            assert not other.exists()
        else:
            assert other.read_bytes() == path.read_bytes(), suffix
    kept = {p: p.read_bytes() for p in work.glob("brief_pose_*")}
    assert kept, "no brief_pose_* to protect - the refusal case is not set up"
    run(work, *score, "--out=brief", error="fresh output prefix")
    assert {p: p.read_bytes() for p in work.glob("brief_pose_*")} == kept     # (nothing changed, added or removed)
    with (work / "result_pose_ranking_scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 and {r["pose"] for r in rows} == {"1", "2", "3"}
    scores = [float(r["ranking_score"]) for r in rows]
    assert scores == sorted(scores, reverse=True)
    np.testing.assert_allclose(scores, [0.8 * float(r["iptm"]) + 0.2 * float(r["ptm"]) for r in rows])
    order = [r["pose"] for r in rows]
    assert order.index("1") < order.index("3")
    for suffix in ("ptm", "iptm", "plddt", "pae", "pair_chains_iptm"):
        def load(prefix):
            return np.load(work / f"{prefix}_{suffix}.npy")

        a = load("result_pose_1")
        np.testing.assert_array_equal(a, load("result_pose_3"))
        # The mmCIF writer rounds coordinates to 0.001 A before distances are binned.
        delta = np.abs(a - load("own"))
        print(suffix, "mean absolute difference", delta.mean(), "max", delta.max())
        assert delta.mean() < (0.1 if suffix == "pae" else 0.01)
        if suffix == "pae":
            assert not np.array_equal(a, load("result_pose_2"))
    # The same default stem can be used for sampling and rescoring without replacing the fold.
    run(work, *args, "--steps=8", "--samples=2", "--out=fold.cif")
    original = {p: p.read_bytes() for p in work.glob("fold*")}
    run(work, *score)
    assert (work / "fold_pose_ranking_scores.csv").exists()
    assert all(p.read_bytes() == data for p, data in original.items())
    run(work, *score, error="fresh output prefix")
    for suffix in ("2_pae.npy", "ranking_scores.csv", "1_confidences.json"):
        existing = work / f"taken_pose_{suffix}"
        existing.write_bytes(b"prior")
        run(work, INPUT, "--score-structures=poses/list", "--out=taken", error=existing.name)
        assert existing.read_bytes() == b"prior" and list(work.glob("taken_pose_*")) == [existing]
        existing.unlink()

    # Only tag names are case-insensitive. Loop rows may span or share lines.
    tag = "_atom_site.pdbx_PDB_model_num"
    folded = lines.copy()
    folded[folded.index(tag)] = tag.lower()
    folded[ids[0]] += " " + folded[ids[1]]
    folded[ids[1]] = ""
    (poses / "reverse.cif").write_text("\n".join(folded) + "\n")
    run(work, *score, "--out=wrapped")
    np.testing.assert_array_equal(np.load(work / "wrapped_pose_3_pae.npy"), np.load(work / "wrapped_pose_1_pae.npy"))
    folded[ids[-1]] = folded[ids[-1]].rsplit(None, 1)[0] + " 2"
    (poses / "reverse.cif").write_text("\n".join(folded) + "\n")
    run(work, *score, "--out=mixed", error="expected model 1")
    (poses / "reverse.cif").write_text("\n".join(lines) + f"\n{tag.lower()} 1\n")
    run(work, *score, "--out=duplicate", error="expected one _atom_site")
    for extra, message in [("loop_\n_atom_site.extra\n1", "one _atom_site"),
                           ("data_second", "one CIF data block")]:
        (poses / "reverse.cif").write_text("\n".join(lines) + "\n" + extra + "\n")
        run(work, *score, "--out=extra", error=message)
        assert not list(work.glob("extra*"))
    for column, value, message in [(10, "nan", "invalid coordinate"), (4, "B", "expected model 1"),
                                   (6, "unknown", "unknown or duplicate atom")]:
        wrong = lines.copy()
        fields = wrong[ids[0]].split()
        fields[column] = value
        wrong[ids[0]] = " ".join(fields)
        (poses / "reverse.cif").write_text("\n".join(wrong) + "\n")
        run(work, *score, "--out=wrong", error=message)
        assert not list(work.glob("wrong*"))
    reverse[ids[0]] = reverse[ids[1]]
    (poses / "reverse.cif").write_text("\n".join(reverse) + "\n")
    run(work, *score, "--out=bad", error="duplicate atom")
    assert not list(work.glob("bad*"))
    for flag in ("--no-confidence", "--samples=1", "--steps=3", "--warm=2,8", "--batch=poses/list",
                 "--server=unused", "--serve=unused", "--prepared=test.json", "--gpus=2",
                 "--embeddings-only", "--save-embeddings", "--save-plm-embeddings", "--save-distogram",
                 "--frames=frames", "--oracle=unused", "--distogram-logits", "--no-churn",
                 "--load-pair-embedding=pair.npy", "--out=/dev/null", "--score-structures=other"):
        run(work, *score, flag, error="one local sequence")
    run(work, "--job=own.cif", "--score-structures=poses/list", error="one local sequence")

    mono = [f"--sequence={SEQ}", "--passes=2", "--seed=7", "--f32"]
    run(work, *mono, "--steps=8", "--out=mono.cif")
    manifest.write_text("../mono.cif\n")
    run(work, *mono, "--score-structures=poses/list", "--out=single")
    with (work / "single_pose_ranking_scores.csv").open() as f:
        row, = csv.DictReader(f)
    assert row["iptm"] == "" and 0 < float(row["ptm"]) <= 1


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        external(Path(tmp))
        check(Path(tmp))
    print("ESMFold2 rescore checks passed")
