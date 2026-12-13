---
name: accuracy-bar-seed-spread-not-plddt
description: colabfold-cuda accuracy bar for approximations is the seed-spread test on structure; no strict pLDDT cutoff
metadata:
  node_type: memory
  type: feedback
  originSessionId: f9633e13-8e21-4182-a09f-8f2192226d4f
  modified: 2026-12-13T13:45:04.734Z
---

On 2026-12-13 the user said, about the colabfold-cuda speed work: "no need for strict plddt cutoff". Earlier the same day another agent relayed the user as saying "losing 1-5 pLDDT is not a big deal".

**Why:** small pLDDT shifts (0.1-0.5) were being used to gate off faster 8-bit forms; the user cares that structures stay inside the model's own seed-to-seed spread, not about a tight pLDDT number.

**How to apply:** accept an approximation by `dev/seedspread.py` (CA RMSD inside the reference's seed spread) at 261 and 500+ tokens; report the pLDDT shift but do not gate on a few tenths. My interpretation: a multi-point drop is still worth flagging to the user. Related: [[audit-8bit-forms-at-length]].
