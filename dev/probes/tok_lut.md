# How often could token attention replace a packed exponential with a lookup?

WARP and NEON proposed two raw half-bit ranges for a 16 KiB shared
table and a wider range with a more expensive encoding. A fallback
that runs whenever any lane misses needs all 64 inputs of the warp's
half2 instruction to hit. Measure this directly on the native AF3 path.
The instrumented kernel includes masked keys and padded queries because
those lanes also participate. The counters perturb timing.

In a disposable checkout on Hopper, use one prepared input directory
per process. Run the direct command with native attention. Serving
bypasses the report and batch runs accumulate counts.

```bash
git apply dev/probes/tok_lut.patch
bash build.sh af3
for bits in 8 16; do
  extra=()
  if [ "$bits" = 16 ]; then extra=(--no-fp8); fi
  ./cf-af3 "$input" --bundle="$bundle" --family=af3 --fold --fast \
    --recycles=10 --samples=5 --seed=0 "${extra[@]}" --out="/tmp/lut-$bits.pdb"
done
git apply -R dev/probes/tok_lut.patch
```

Each stderr line gives `LUT id scalar_hits full_warp_hits scalar_fraction warp_fraction`.
Check that row 0 has positive counts with exactly 64 scalars per warp.
The intervals include both endpoints.

| ID | Coverage |
|---|---|
| 0 | All inputs |
| 1 | Half bits 0xac00 through 0xcbff |
| 2 | Half bits 0xae81 through 0xce80 |
| 3 | Values from −26 through +4.5 |
| 4 | Values from −∞ through +4.5, assuming a separate path for masks and the negative tail |
| 5, 6, 7 | From −26 through −1, −0.875 or −0.125 respectively |
| 8, 9, 10 | Same upper bounds as 5, 6, 7 with the lower bound extended to −∞ |

IDs 3 and 4 measure potential coverage only. They make no assumption
about the cost or numerical accuracy of the index mapping.

## H100 PCIe measurements

CUDA 12.8, 114 SMs, native attention, five samples and 200 diffusion
steps. At 261 tokens in the 8-bit run, 522,240,000 warp packets covered
33,423,360,000 half inputs. The first five counters agreed exactly
with a separate five-interval build. Here are full-warp hit percentages
on this card, including the 600 and 1000 token results from that build.

| Tokens | Output | ID 1 | ID 2 | ID 3 | ID 4 |
|---:|---|---:|---:|---:|---:|
| 261 | E4M3 | 41.72 | 50.06 | 77.84 | 99.32 |
| 261 | Half | 41.78 | 50.00 | 77.96 | 99.33 |
| 600 | E4M3 | 36.16 | 51.22 | 74.35 | 98.74 |
| 600 | Half | 36.60 | 51.49 | 74.67 | 98.74 |
| 1000 | E4M3 | 33.34 | 49.90 | 71.53 | 98.77 |
| 1000 | Half | 33.93 | 50.29 | 71.91 | 98.76 |

At 261, E4M3, IDs 5 through 10 hit 29.67%, 31.15%, 48.84%, 47.70%,
49.28% and 67.92% of warps respectively. Run
`bash dev/probes/exp2_range.sh` before assuming saturation is safe.
On this card native packed exp2 first returned zero at −24.015625
and stayed zero through −∞. This differs from rounding a double
exponential to half.

A separate timing-only test replaced 2, 4, 8 or 16 of the 16 packed
words in a full token tile with unconditional shared loads using the
low 13 bits of each half. The table contained a constant and included
initialization time. At 1000 tokens the half-output kernel ran at
0.982×, 0.977×, 0.950× and 0.756× native speed respectively.
Even this simplified indexing lost on the two-query, three-stage grid.
