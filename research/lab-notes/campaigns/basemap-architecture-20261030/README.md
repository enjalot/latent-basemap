# Basemap architecture research

**Research and design only; four rounds complete.** Owner-requested eight-hour session: **October 30, 2026, 02:40:17–10:40:17 UTC**. Eight Astra researchers investigate four plausible architectures and four moonshots. Each submits an independent proposal, receives an independent adversarial review, and revises it. Further rounds deepen, replace or combine hypotheses until the research window closes.

The deliverable is an evidence-backed research program for a **future total of 48 GPU-stage hours**. This session uses **no GPU**, starts no numerical basemap campaign and changes no active campaign controller, protected role or allocation.

The architecture question is whether learned higher-dimensional coarse geometry, attention, explicit structure or other mechanisms inside a network can improve persistent 2D/3D placement and reusable local windows for unseen points.

## Research tracks

| Track | Initial direction and frozen first proposal | Researcher |
| --- | --- | --- |
| P1 | [High-dimensional routing and a learned atlas](tracks/p1-latent-atlas/round1-proposal.md) | Astra, plausible |
| P2 | [Per-point attention to learned anchor relations](tracks/p2-anchor-attention/round1-proposal.md) | Astra, plausible |
| P3 | [Unrolled placement with bounded computation](tracks/p3-unrolled-placement/round1-proposal.md) | Astra, plausible |
| P4 | [Joint geometric bottleneck and scale-conditioned decoder](tracks/p4-multiscale-decoder/round1-proposal.md) | Astra, plausible |
| M1 | [Curved hidden geometry and local tangent charts](tracks/m1-curved-geometry/round1-proposal.md) | Astra, moonshot |
| M2 | [Transport routing and flow-based local placement](tracks/m2-transport-flow/round1-proposal.md) | Astra, moonshot |
| M3 | [Amortized spectral fields and multiscale coordinates](tracks/m3-spectral-operator/round1-proposal.md) | Astra, moonshot |
| M4 | [Multi-sheet representations and chart transitions](tracks/m4-covering-atlas/round1-proposal.md) | Astra, moonshot |

Track folders retain original proposals, primary sources, derivations, CPU sketches, reviewer objections and responses. The shared [research brief](brief.md) binds current evidence, scope and reporting requirements. The coordinator maintains a dated journal, status registry and final portfolio rather than relying on chat history.

All **32 round submissions** have completed independent adversarial review, researcher response and closure. The research window ran02:40:17–10:40:17UTC; final closure checks and portfolio packaging continued briefly afterward. Design closure means a repaired, scoped proposal or analysis, not empirical success or qualified runtime cost.

Start with the [findings](findings.md), [48-hour program](program-48h.md) and [copyable future-agent handoff](handoff.md). The [32-submission catalogue](idea-catalog.md) and [literature map](literature-map.md) preserve alternatives and twelve added canonical paper notes. The program's machine-readable [version/allocation plan](program-plan.json), [effective roster limits](effective-roster-limits.md) and [mandatory dimension/density stage](shared-stage.md) make the handoff concrete. No numerical task is admitted by these documents.

The [journal](journal.md) and [status registry](status.json) retain progress and review identities. Shared references include the [comparison contract](comparison-contract.md), [navigation contract](navigation-contract.md), [capacity theory](capacity-theory.md), [window resolution](window-resolution.md), [density explanation](density-and-capacity.md), [geometric scope](geometry-ceilings.md), [admission contract](admission-and-budget.md) and [selection policy](selection-policy.md). Their independent audits remain under `reviews/`. The [final context refresh](evidence/context-update-final.md) captures the separate campaign's published10:20UTC evidence; that campaign is still active and must be reconciled again before future architecture execution.

## Current scientific context

Read the [current universality batch](../basemap-universality-capacity/batch2/README.md), its [hierarchy contract](../basemap-universality-capacity/batch2/hierarchy-plan.md), the [owner goal clarification](../basemap-universality-capacity/goal-alignment-2026-10-29.md), and the [completed first-batch synthesis](../basemap-universality-capacity/checkin-review-2026-10-29.md). The October 29 reopening of reusable windows supersedes their earlier exclusion; it does not turn fitted layouts into evidence of unseen insertion.

Small-panel higher-dimensional and native3D results motivate architecture hypotheses. They do not prove a universal 2D ceiling or supply an unseen projector. A successful proposal must show how hidden structure reaches useful 2D/3D geometry, and separate routing coverage from coordinate fidelity.
