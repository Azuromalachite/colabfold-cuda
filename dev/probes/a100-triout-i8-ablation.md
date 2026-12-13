# triOutI8K alone, a term at a time (A100, 2026-12-13)

A harness that includes af3/src/pairtrack.cuh and calls to8::run<half, 256> on random planes, twenty calls timed, with
macros around the kernel's terms. us a call at 261 / 522 / 783 tokens:

| arm | 261 | 522 | 783 |
|---|---:|---:|---:|
| the kernel | 162 | 525 | 1,124 |
| the product gather from 4 MB (cache-resident) | 153 | 489 | 971 |
| the product gather not issued | 138 | 447 | 906 |
| the pair and gate from 4 MB | 145 | 455 | 973 |
| no MMAs | 152 | 506 | 1,085 |
| no quantisation arithmetic | 161 | 528 | 1,119 |
| no row statistics | 128 | 455 | 988 |
| no weight staging | 160 | 520 | 1,111 |
| a linear gate for the sigmoid | 161 | 525 | 1,124 |
| no gather, traffic, MMAs or quantisation | 100 | 331 | 712 |
| ...and no statistics | 63 | 194 | 412 |

(Reading every operand from ONE address is 5-7x slower, not faster: the stores to it serialise.)
