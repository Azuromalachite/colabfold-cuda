#!/usr/bin/env python3
"""Compare two samples written by structure.h. Requires NumPy.

Use the same input, seed and original sample index. A displacement measures
change. Determining quality requires scores against a reference.
"""
import argparse
import re
from collections import Counter

import numpy as np


# Only the ordered, single-line atom rows emitted by writeCif, with or without B.
FIRST = ("group_PDB id type_symbol label_atom_id label_alt_id label_comp_id "
         "label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code "
         "Cartn_x Cartn_y Cartn_z occupancy").split()
LAST = "auth_seq_id auth_asym_id pdbx_PDB_model_num".split()
TOKEN = re.compile(r"""(?:'.*?'|".*?"|\S+)(?=\s|$)""")
BACKBONE = {"N": "N", "CA": "C", "C": "C", "O": "O"}


def read_atoms(path):
    atoms, columns = {}, []
    with open(path) as data:
        for i, line in enumerate(data, 1):
            line = line.strip()
            if line.startswith("_atom_site."):
                if atoms:
                    raise ValueError(f"{path}:{i} multiple atom tables")
                columns.append(line.split(".", 1)[1])
                continue
            if not columns:
                continue
            if line == "#":
                break
            if not atoms and columns not in (FIRST + LAST, FIRST + ["B_iso_or_equiv"] + LAST):
                raise ValueError(f"{path}:{i} expected structure.h atom columns")
            fields = [t[1:-1] if t[0] in "'\"" else t for t in TOKEN.findall(line)]
            if len(fields) != len(columns) or fields[0] not in ("ATOM", "HETATM"):
                raise ValueError(f"{path}:{i} expected a single {len(columns)}-field atom row")
            kind, _, element, name, alt, comp, chain, _, seq, ins = fields[:10]
            if alt != "." or fields[-1] != "1":
                raise ValueError(f"{path}:{i} expected one model without alternate atoms")
            residue = (chain, comp, seq, fields[-3], ins)
            key = (residue, name)
            if key in atoms:
                raise ValueError(f"{path}:{i} duplicate atom {key}")
            try:
                xyz = tuple(map(float, fields[10:13]))
                if not np.isfinite(xyz).all():
                    raise ValueError
            except ValueError:
                raise ValueError(f"{path}:{i} invalid coordinates for {key}") from None
            atoms[key] = (kind, element, xyz)
    if not atoms:
        raise ValueError(f"{path} has no structure.h atoms")
    return atoms


def select(atoms, mode):
    # Keep the full residue tuple for grouping too. Several chains can have ALA 1.
    result, residues = {}, set()
    for (res, name), (kind, element, xyz) in atoms.items():
        if mode != "all":
            if kind != "ATOM":
                continue
            if mode == "pseudobeta":
                residues.add(res)
                if name != ("CA" if res[1] == "GLY" else "CB") or element != "C":
                    continue
            elif BACKBONE.get(name) != element or (mode == "ca" and name != "CA"):
                continue
        result[(res, name, kind, element)] = xyz
    if residues and len(result) != len(residues):
        raise ValueError("incomplete protein pseudo-beta selection (CB, CA for GLY)")
    if not result:
        raise ValueError(f"no matching atoms for {mode}")
    return result


def paired(a, b, mode):
    x, y = select(a, mode), select(b, mode)
    if list(x) != list(y):
        why = "different order" if x.keys() == y.keys() else "different atoms"
        raise ValueError(f"{mode} selection has {why} ({len(x)} vs {len(y)})")
    return list(x), np.array(list(x.values())), np.array(list(y.values()))


def deviations(x, y, align=True):
    if align:
        x, y = x - x.mean(0), y - y.mean(0)
        u, _, vt = np.linalg.svd(x.T @ y)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        x = x @ u @ vt
    return np.linalg.norm(x - y, axis=1)


# confidence.cuh, confidenceBinK. RF3 counts strict comparisons. The
# ordinary 39-bin branch leaves open endpoints unassigned (-1).
RF3 = 3.25 + np.arange(39) * (47.5 / 39)
AF3_SQ = np.append((3.25 + 47.5 * np.arange(39) / 38) ** 2, 1e8)


def bin_row(x, i, mode):
    # x is rounded to float32 before subtraction. The GPU may fuse products.
    d = x[i+1:] - x[i]
    sq = (d * d).sum(axis=1, dtype=np.float32).astype(np.float64)
    if mode == "rf3":
        dist = np.sqrt(sq + 1e-10)
        return dist, np.searchsorted(RF3, dist, side="left")
    j = np.searchsorted(AF3_SQ, sq, side="left")
    valid = (j > 0) & (j < len(AF3_SQ))
    valid &= sq < AF3_SQ[np.minimum(j, len(AF3_SQ) - 1)]
    return np.sqrt(sq), np.where(valid, j - 1, -1)


def bin_report(x, y, mode):
    # One upper-triangle row at a time. Linear storage even on long inputs.
    n = len(x)
    if n < 2:
        raise ValueError("need two or more representatives for distance bins")
    x, y = x.astype(np.float32), y.astype(np.float32)
    total = n * (n - 1) // 2
    counts = Counter()
    absolute = worst = 0.0
    for i in range(n - 1):
        da, a = bin_row(x, i, mode)
        db, b = bin_row(y, i, mode)
        if not (np.isfinite(da).all() and np.isfinite(db).all()):
            raise ValueError("non-finite pair distance")
        gap = np.abs(da - db)
        absolute += gap.sum()
        worst = max(worst, gap.max())
        hit = a == b
        unassigned = (a < 0) | (b < 0)
        counts["equal"] += int(hit.sum())
        counts["one missing"] += int((~hit & unassigned).sum())
        shifts = np.abs(a[~unassigned] - b[~unassigned])
        for k in (1, 2):
            counts[k] += int((shifts == k).sum())
    other = total - sum(counts.values())
    return (f"{mode} estimate from printed protein coordinates, {n} representatives, {total} pairs\n"
            f"equal bins {100 * counts['equal'] / total:.2f}%   one bin {counts[1]}   "
            f"two bins {counts[2]}   larger {other}   one unassigned {counts['one missing']}\n"
            f"absolute distance change, mean {absolute / total:.4f} A   max {worst:.3f} A")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--select", choices=("all", "ca", "backbone", "pseudobeta"), default="all")
    p.add_argument("--no-superpose", action="store_true")
    p.add_argument("--per-residue", action="store_true", help="ten largest atom deviations by residue")
    p.add_argument("--dgram", choices=("rf3", "af3"), help="also compare protein pseudo-beta bins")
    args = p.parse_args()
    try:
        a, b = read_atoms(args.a), read_atoms(args.b)
        keys, x, y = paired(a, b, args.select)
        d = deviations(x, y, not args.no_superpose)
        if args.dgram:
            _, u, v = paired(a, b, "pseudobeta")
            report = bin_report(u, v, args.dgram)
    except (OSError, ValueError, np.linalg.LinAlgError) as err:
        p.error(str(err))
    how = "raw" if args.no_superpose else "superposed"
    print(f"{args.select} {len(d)} atoms   RMSD {np.sqrt((d*d).mean()):.4f} A ({how})   "
          f"max {d.max():.3f} A   >1 A {int((d > 1).sum())}")
    if args.per_residue:
        worst = {}
        for (res, *_), delta in zip(keys, d):
            worst[res] = max(worst.get(res, 0.0), delta)
        for res in sorted(worst, key=worst.get, reverse=True)[:10]:
            print(f"{res}   {worst[res]:.3f} A")
    if args.dgram:
        print(report)


if __name__ == "__main__":
    main()
