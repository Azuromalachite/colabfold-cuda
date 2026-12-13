---
name: commit-titles-carry-speedup
description: "colabfold-cuda: commits that made an improvement carry \"1.?x\", the model name and 8-bit or 16-bit in the title"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f9633e13-8e21-4182-a09f-8f2192226d4f
  modified: 2026-12-13T18:36:16.468Z
---

On 2026-12-13 the user said (colabfold-cuda, branch fable-52-opt-rtxpro6000, multi-agent speed-up effort): "in all commits include in title the speedup: 1.35x for example", then narrowed it the same day: "only include in the title 1.?x and model name, 8 or 16-bit for commits that made an improvement".

**Why:** not stated. My reading: the user scans commit titles across several agents' branches (the inbox lists titles only), so the ratio, model and column in the title let them compare work without opening notes.

**How to apply:** for a commit that made something faster, the title's first line carries the ratio (e.g. `1.35x`), the model name, and `8-bit` or `16-bit` (the default column or the `--no-fp8` column). Commits that made no improvement (notes, tools, probes, fixes, exact no-gain changes) keep a plain title with no ratio. Which ratio was not specified; my interpretation is the affected model's whole-fold speedup against the baseline 28175e1 under the protocol flags. If the user clarifies the denominator, update this. Related: [[accuracy-bar-seed-spread-not-plddt]].
