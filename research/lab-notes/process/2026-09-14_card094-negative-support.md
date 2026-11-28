# Card094 — positive support depends on the negative policy

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card094-scoring/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card094-closeout.json`

The matched four-cell continuation experiment supports a conditional interaction: broader positive support raises rank-panel AUC under ranked negatives, but its AUC effect under uniform negatives is unresolved. The registered interaction (uniform support effect minus ranked support effect) is −0.004350, paired 95% CI [−0.007131, −0.001751]. This is evidence about these fixed queries and this seed/parent, not a population of training seeds.

| Negative policy | Positive support | Panel AUC | Radius Spearman | Recall B250 | Recall B2000 | Trustworthiness15 | Continuity15 |
|---|---|---:|---:|---:|---:|---:|---:|
| uniform | original15 | 0.291403 | 0.642443 | 0.774596 | 0.868700 | 0.854040 | 0.873713 |
| uniform | mixture | 0.290605 | 0.659358 | 0.775350 | 0.870447 | 0.855228 | 0.874358 |
| ranked | original15 | 0.271737 | 0.645262 | 0.770807 | 0.862378 | 0.821576 | 0.865286 |
| ranked | mixture | 0.275288 | 0.661763 | 0.771003 | 0.864349 | 0.828456 | 0.865468 |

Broader support changes AUC by +0.003551 [0.001694, 0.005598] under ranked negatives and −0.000798 [−0.002779, 0.001050] under uniform negatives. Radius preservation improves in both pairs: +0.016501 and +0.016915 respectively. The radius metric is correlation of encoder and map neighbor radii; it does not certify visual density or semantics. These secondary intervals are descriptive and unadjusted for multiple comparisons.

The combined uniform/broad cell improves all six aggregate point estimates over ranked/original15; the corresponding descriptive intervals exclude zero. It does **not** improve all six over uniform/original15: that comparison trades a small unresolved AUC decrease for better radius preservation and B2000 recall. Broader support therefore appears useful for a different objective balance, not an automatic best recipe. Source-level gains are not universal: combined versus ranked/original15 B250 is −0.000556 for LAION despite positive equal-source mean. No old Card088 failure is relabeled, and no map is promoted.

All cells share the fixed Card023 parent, 60K successful updates, seed42, positive draw cadence, native3D evaluation and unchanged 10660-query/250K-reference/1800-panel instruments. The uniform cells reuse Card088 only after exact historical replay and bit-identical coordinates. Ranked policy includes its rank window and base scaling; this is not a test of rank sampling alone. Previously exposed uniform outcomes make this a development factorial. Query bootstrap intervals do not measure training-seed uncertainty or full-corpus density behavior.

The independent numerical audit passed 1701 checks, including all panel AUC/trustworthiness/continuity values, all summaries and paired contrasts, and sampled full-reference recall/radius checks. It did not independently recompute every per-query radius. Root verified the audit-to-score, query-array and eight coordinate hashes, then reviewed the registered interpretation. GPU-stage occupancy is 2877.974370 seconds; the separate completion CPU clock is 282.030298 seconds. Both preserve the original producer artifacts.

Next: retain this measured interaction and the radius/recall tradeoff; do not expand a combination merely because its combined-versus-weakest-control contrast is positive. The distinct fresh-training scale-by-negative-policy factorial and native upstream baseline remain the next questions. Any confirmation of this support tradeoff requires prospective seed/query and product-density scope.
