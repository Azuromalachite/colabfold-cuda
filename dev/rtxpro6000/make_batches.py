#!/usr/bin/env python3
"""make_batches.py <scratch dir> <repo dir>: the protocol's batch files, as the RTX PRO 6000 agent measured with them.
p<n>-b.txt: 5CAJ chain A (261 residues) x 1..5 chains with its alignment a chain (261, 522, 783, 1044, 1305 tokens), two
identical jobs a file - the second fold is the warm one. e<n>-b.txt: the same without the alignment (261, 522).
x<n>-b.txt: sequence-only inputs at intermediate lengths (whole chains plus a truncated one): for the diffusion's
length scans only, their absolute times are not protocol numbers."""
import sys, os
S, CF = sys.argv[1], sys.argv[2]
a3m = os.path.join(CF, "fixtures/5caj-a.a3m")
seq = open(a3m).read().split("\n")[1].strip().replace("-", "")
assert len(seq) == 261, len(seq)
for k in range(1, 6):
    n = 261 * k
    with open(f"{S}/p{n}-b.txt", "w") as f:
        for j in (1, 2): f.write(f"{S}/p{n}-{j}.pdb --sequence={':'.join([seq] * k)} --a3m={','.join([a3m] * k)}\n")
    if k <= 2:
        with open(f"{S}/e{n}-b.txt", "w") as f:
            for j in (1, 2): f.write(f"{S}/p{n}-{j}.pdb --sequence={':'.join([seq] * k)}\n")
for n in (200, 320, 400, 450, 512, 600, 700):
    chains, left = [], n
    while left > 0: chains.append(seq[:min(261, left)]); left -= 261
    with open(f"{S}/x{n}-b.txt", "w") as f:
        for j in (1, 2): f.write(f"{S}/x{n}-{j}.pdb --sequence={':'.join(chains)}\n")
print("wrote the batch files in", S)
