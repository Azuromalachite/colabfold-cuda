---
name: audit-8bit-forms-at-length
description: "colabfold-cuda 8-bit (FP8/INT8) kernel forms must be accuracy-audited past 500 tokens against main, not only at 261"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f9633e13-8e21-4182-a09f-8f2192226d4f
  modified: 2026-12-13T06:04:03.588Z
---

In colabfold-cuda, an 8-bit form that audits level on 5CAJ at 261 tokens can still lose accuracy at length. Found 2026-12-13 on the RTX PRO 6000 branch after the user relayed another group's report (Chai-1 losing 3-7 pLDDT above 500 tokens with FP8): Protenix-2 was -0.4 pLDDT at 522 tokens and -0.7 at 783 against main from two earlier forms (256-channel e4m3 triangle input, FP8 transition) that were level at 261; Chai-1 -0.16 at 783 from the 8-bit attention output.

**Why:** the user's bar is that an approximation must hold on targets that fold well at real lengths; ligand-bond and pLDDT audits at 261 tokens alone missed this.

**How to apply:** for any new or borrowed 8-bit form, besides the 24-seed 5CAJ + ATP audit, fold 5CAJ's homodimer and homotrimer with its alignment per chain (`--sequence=$SEQ:$SEQ:$SEQ --a3m=a,a,a`, 522 / 783 tokens) over 8 seeds on the branch and on main (`/home/shadeform/cf-main/cf-af3`) and compare mean pLDDT. Sensitivity is model-specific (Protenix-2 and Chai-1 failed on different forms), so check each model that takes the form. The mechanism was not identified (my note, not the user's).
