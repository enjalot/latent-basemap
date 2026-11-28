# P4 R4 reviewed revision

**October 30, 2026. Binding clarification of the frozen R4 proposal; no new fit, architecture or budget.** This note supersedes only the source-locator and information-equivalence wording identified below. The full [original proposal](round4-proposal.md), [math](round4-math.md), [sources](round4-sources.md), checks and original manifest remain preserved and operative for all other details. This is not an execution admission.

## R4-1: explicit NGLOD equation mapping

For the linked [NGLOD arXiv v1](https://arxiv.org/html/2101.10994v1), use this unambiguous mapping:

| Paper location | What it specifies |
|---|---|
| §3.2, Equation 2 | Multilevel feature summation and the level-specific signed-distance decoder |
| §3.2, Equation 3 | Continuous LOD blending of predicted signed distances |
| §3.3, Equation 4 | The training objective summed across discrete levels |
| §3.4 | Rendering, including sphere tracing and sparse traversal |

The original ledger lists §3.2 Equations 2–3, §3.3 Equation 4 and §3.4 together; this revision attaches each claim to its individual location. Equation 4 is not the blending equation. No paper result or basemap mechanism changes. R4 borrows neither the signed-distance supervision nor a continuous transition guarantee between basemap charts.

## Mask reconstruction: exact-arithmetic statement only

The inverse in original math §3 is an identity in real arithmetic for the four mask moments and a known cell. It is **not** evidence that rounded FP32 moments retain every mask bit, that a dense MLP can reconstruct them accurately, or that decoding them is as easy as the candidate's direct indexed lookup. The inverse divides by cell area; small cells can amplify rounding and conditioning differences. The scalar rational fixture verifies the identity, not its FP32 stability or learned accessibility.

All arms use the same frozen bitmap producer, full H+x/u/chart inputs and identical computed moment features. A additionally uses its exact sparse registry to address learned coefficients; U and D do not acquire an equally easy inverse merely by receiving the common moments. Accordingly, the control matches source-support provenance and the declared delivered side features, not a demonstrated FP32 information equivalence between moment decoding and direct slot access. Any favorable result remains evidence about the complete allocation/representation/optimization package, including those access and conditioning differences. It cannot uniquely attribute improvement to occupancy statistics, isolate slot location from the changed resolution quotas, or prove a useful field contribution when the full-input path may dominate.

Future qualification still requires canonical bitmap/rank and moment kernels, finite-range checks, identical common-feature bytes across arms, initial A/U function parity and declared serving invariances. It does not require training a reconstruction head or adding a fourth fit. A numerical failure or excessive conditioning remains scoped as such; no hidden clipping or new normalization is authorized.

## Unchanged decision and complete comparison

Retain A/U/D, each at 80,000 successful updates, the 650,874-update LR horizon, nine calibration passes, two support rebuilds and ten final reference profiles. The 2.50 GPU-stage-hour replacement ceiling, full producer/observer/scorer costs and all CPU, memory, retention, scratch and root admission limits remain unchanged. No diagnostic or new tranche is requested.

**R1 J/C/R_HX remains first. R4 remains archived as a conditional alternative**, to be reconsidered only if useful local geometry, consequential allocation evidence and a complete affordable comparison justify selecting the new question. The original 06:45 evidence cutoff and all earlier artifacts remain unchanged.
