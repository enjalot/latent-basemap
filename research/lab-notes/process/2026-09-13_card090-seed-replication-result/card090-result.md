# Card090: continuation-seed replication

The registered two-seed conjunction **fails**: seed43 misses the +0.01 multiscale-overlap requirement, while seed44 passes all27 conditions. Both effects are positive with paired query intervals above zero, and all48 retention checks pass. This supports the direction of the policy effect in both additional seeds, but not the required gain in every tested seed. No public replacement.

| Seed | Uniform minus ranked R_NX AUC | Paired95% interval | Registered seed result |
| --- | ---: | --- | --- |
| 43 | +0.00944746 | [+0.00724943,+0.01161735] | FAIL: point gain <0.01 |
| 44 | +0.01169802 | [+0.00943455,+0.01397474] | PASS |

The registered benefit rule combines a point gain of at least0.01 with an interval above zero; it does not require the interval’s lower endpoint above0.01. The observed mean gain0.01057274 and range[0.00944746,0.01169802] are descriptive across two seeds, not a training-population confidence interval. Passing48 point-margin guards is not confidence-bounded noninferiority.

| Head | R_NX AUC | Equal-source B250 | Equal-source B2000 | Radius Spearman |
| --- | ---: | ---: | ---: | ---: |
| original | 0.275911 | 0.760060 | 0.862644 | 0.644012 |
| ranked43 | 0.282470 | 0.771647 | 0.866881 | 0.646125 |
| uniform43 | 0.291918 | 0.774433 | 0.868507 | 0.642679 |
| ranked44 | 0.280178 | 0.771731 | 0.864554 | 0.648190 |
| uniform44 | 0.291876 | 0.773725 | 0.868334 | 0.642974 |

## Scope and validation

Four continuations from the same original023 half-scale3D endpoint use the fixed2M graph/radii and fresh AdamW, LR1e-4, batch16384 and60,000 successful positive-LR updates. Seeds43/44 vary the continuation randomness; they are not new initializations, independent corpus draws or fresh evaluation queries. The policy contrast includes ranked-window/base-repulsion/RNG changes. Uniform treatments have distinct saved states from their matched ranked controls. AMP skips were retained in attempted exposure: ranked43/uniform43/ranked44/uniform44 have25/21/25/23 skips respectively; all finish at60K, with no nonfinite loss or model-gradient skips.

The exposed instrument retains10,660 validation queries against250K references and a1,800-point geometry panel. Independent audit passed2,995 checks: full1,800 rank-interval AUC and tie-aware trustworthiness/continuity for five heads, separate8,000 within-source paired query bootstraps for each seed, all54 decision conditions and source/decile/global summaries, and direct250K distance/tie/radius probes on18 queries per head. It does not repeat training/model inference or the secondary local confidence intervals. The canonical validators and original-loader checks cover the separate execution evidence.

Charged GPU-stage occupancy is 4465.189886 seconds, including preparation/controller, within6500; each arm remains below1400 and shared work below900. CPU score/audit controller stages used 241.859889 seconds separately. These are not GPU-compute utilization estimates.

Card091 retained all four endpoints independently of this result. Its first actual full-reference timing admission stopped at an estimated6,069seconds, so no complete Card091 map or quality result exists at this closeout. The scientific rules for090 remain unchanged while engineering cost diagnosis proceeds separately.
