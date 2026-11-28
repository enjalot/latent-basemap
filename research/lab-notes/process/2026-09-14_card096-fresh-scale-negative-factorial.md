# Card096 — fresh scale × negative-policy factorial

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card096-closeout.json`

All four400K fresh endpoints are execution-valid. Only ordinary_uniform was newly trained; three historical cells were validated and replayed, then all four were reprojected through the same CPU evaluation path. The independent numerical audit passes1725 checks.

| Cell | AUC | Radius correlation | B250 | B2000 | T15 | C15 |
|---|---:|---:|---:|---:|---:|---:|
| ordinary_ranked | 0.271855 | 0.581594 | 0.754729 | 0.861102 | 0.834768 | 0.867084 |
| half_ranked | 0.275911 | 0.644012 | 0.760060 | 0.862644 | 0.837782 | 0.868792 |
| ordinary_uniform | 0.281288 | 0.587265 | 0.752204 | 0.866892 | 0.856465 | 0.871083 |
| half_uniform | 0.286440 | 0.639079 | 0.754206 | 0.868603 | 0.861439 | 0.870020 |

The half-scale+uniform combination raises AUC by0.014585 versus ordinary-ranked (95% query interval[0.010597,0.018512]), radius correlation by0.057485, B2000 by0.007500 and trustworthiness by0.026671. B250 falls0.000523 at the point estimate (interval[-0.004265,0.003122]); this is not an equivalence result. B250 source and sparse-region retention margins still cross their descriptive limits.

The primary AUC interaction is0.001095 with interval[-0.004055,0.006305]. It does not establish synergistic gain, nor prove additivity or absence of interaction. Scale improves AUC under each negative policy; uniform negatives improve AUC and broader-budget recall but introduce local/source tradeoffs. Thus the evidence does not support an early global optimum, and it does not establish a new universally best recipe.

Scope: one training seed and shared untrained initialization; three archived cells previously exposed. Secondary intervals are descriptive and unadjusted. Full-reference density is a separate Card097 experiment. No camera projection or promotion gate.

GPU-stage occupancy6936.230s; CPU outer334.87s including0.01s quantization, within the single1800s cap. Original producer receipts and historical verdicts remain unchanged.
