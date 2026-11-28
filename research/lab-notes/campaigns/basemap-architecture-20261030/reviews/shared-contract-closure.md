# Shared-contract audit closure

**October 30, 2026, 04:15 UTC. S1–S6 are closed as document/design issues.** I checked the actual revised [comparison contract](../comparison-contract.md), [navigation contract](../navigation-contract.md) and [density note](../density-and-capacity.md), not only the [coordinator response](shared-contract-response.md). The [original review](shared-contract-review.md) remains unchanged. No numerical work was needed or performed.

| Finding | Verified change | Closure |
|---|---|---|
| S1 — Coverage invariant | Comparison contract now requires identical query/reference identities, full-source truth and eligibility sets, including all upstream membership transformations. It explicitly permits current-neighbor C to change under density growth. The density table's routing contrast no longer requires a common local decoder. | Closed. The invariant now applies to the intended geometry-only comparison. |
| S2 — Selector dependencies | Navigation API distinguishes immutable-registry selection from `select_region(rectangle, release, population_revision)` and returns the index revision. The release freezes the membership function rather than an impossible roster of all future records. | Closed. Population-dependent selection is disclosed without weakening coordinate persistence. |
| S3 — Frame and overlap semantics | Navigation note separates within-view fidelity, heldout admissible-overlap transition residuals and user-visible motion. It requires declared normalization/common display conventions and assigns N/A to absent sibling overlap or incommensurate coordinates. N/A is explicitly neither zero nor failure. | Closed. Point-selected A experiments remain admissible without claiming seamless spatial zoom. |
| S4 — Bounded control scope | Comparison contract names one prospective post-hoc family with declared information, correspondences, conditioning and work cap. Parameter, active-FLOP and time matching are alternative comparisons, not three mandatory rosters. Navigation/geometry tradeoffs remain informative when retained-fidelity success is unestablished. | Closed. The repair avoids an unbounded baseline search and adds no universal fit requirement. |
| S5 — Inherited exposure | Comparison contract distinguishes the exact known-role union from encoder provenance and unknown identity overlap, forbids adding overlapping counts as a distinct union, and separates basemap-unseen from encoder-unseen. | Closed. Unknown provenance narrows claims rather than preventing every experiment. |
| S6 — Projection assumptions | Density note adds finite positive locally regular projected density, makes density/angular constants explicit and retains the typical-scale rather than exact-rank interpretation. | Closed. The exponent is appropriately scoped to the stated heuristic. |

No substantive shared-contract blocker remains from this audit. The documents remain a menu: each admitted card must bind one primary question, its decisive comparator, actual population/eligibility, an appropriate endpoint and the complete cost forecast. They do not require every component attribution, seed/draw comparison, overlap test or density tier in each first screen.

This closure establishes that the specifications answer the review. It does **not** establish empirical fidelity, router hardening, reproducible numerical inference, transition conditioning or a feasible 48-hour execution roster. Those remain future implementation/admission checks under each selected card. The future baseline refresh is an execution-handoff responsibility; it is not a reason to prolong the bounded research loop.

Checked SHA256 values:

- Comparison: `25fa7c07961c98c0679630799a595c17089a395a9760a39daf706a0d6a1263a0`.
- Navigation: `59c4038ffaf430fd02ba7374af5ceba2a50480b224440eaa82252e7b4c4886e3`.
- Density: `8ce3aaa569046294c475b8236195d0e381b1980991139f83b902889dd5c0ecff`.

The P1 review and all its artifacts are preserved. P1 revision closure remains a separate pending task.
