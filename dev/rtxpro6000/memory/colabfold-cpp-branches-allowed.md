---
name: colabfold-cpp-branches-allowed
description: Agents may open branches in sokrypton/colabfold-cpp (the cpp/ submodule of colabfold-cuda)
metadata:
  node_type: memory
  type: project
  originSessionId: f9633e13-8e21-4182-a09f-8f2192226d4f
  modified: 2026-12-12T11:50:49.707Z
---

On 2026-12-12, during the four-agent colabfold-cuda speedup work (RTX PRO 6000 agent, branch `fable-52-opt-rtxpro6000`), the user said: "its ok for agents to open branches in colabfold-cpp".

**Why:** `cpp/` is the sokrypton/colabfold-cpp submodule shared with colabfold-metal; I had been treating it as off-limits, which blocked any kernel work needing a featuriser/host-header change.

**How to apply:** A change that needs `cpp/` can be committed on a new branch inside `cpp/` and pushed to colabfold-cpp as a branch. My interpretation: this covers branches only - not colabfold-cpp's `main`, and not the pin procedure in CLAUDE.md (`dev/check_cpp.sh` requires the pinned commit to be colabfold-cpp's main), so a branch pin on my own branch should be flagged in the notes and to the user. Still never push to the other agents' colabfold-cuda branches.
