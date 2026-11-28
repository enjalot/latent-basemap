# Campaign 2026-08-04 — composition-controlled nested size ladder (owner-issued)

**Status:** COMPLETE. Owner-issued by the 2026-08-04 instruction to pursue the
recommended next composition-controlled nested ladder. This campaign began
after accepted R0180–R0184 and the completed dose-ladder campaign, and closed
after accepted Review 0187 released the nested-ladder capability and verified
the `composition-controlled-size-regression` branch. The next scientific
priority requires a new preregistered seed-43 replay at the half-to-full Pile
FFR boundary.

## Objective

Resolve the confound in the prompted-English size evidence. The accepted 2M
reference is FineWeb-only, while R0180's 7,952,419-row endpoint mixes FineWeb,
RedPajama, and Pile. A size conclusion therefore requires nested populations
whose corpus composition is fixed while N changes.

Run one seed-42 ladder over the accepted R0165 population:

| rung | FineWeb | RedPajama | Pile | total |
| --- | ---: | ---: | ---: | ---: |
| quarter | 719,108 | 702,656 | 566,340 | 1,988,104 |
| half | 1,438,216 | 1,405,313 | 1,132,680 | 3,976,209 |
| full | 2,876,432 | 2,810,627 | 2,265,360 | 7,952,419 |

Within each corpus, rank retained canonical rows once by a frozen SHA-256 of
the corpus name and canonical row ID. Select the lowest quarter and half ranks,
then restore R0165 canonical order. This makes quarter ⊂ half ⊂ full while
preserving exact composition. Reuse the accepted R0180 model as the full
endpoint; do not retrain or reinterpret it.

## Frozen estimand

- `Document: ` Jina-v5 embeddings, exact R0165 duplicate-controlled
  representatives, multiplicity as metadata;
- h2048, seed 42, accepted optimizer/AMP/precision and host-fp16 endpoint path;
- fuzzy k50, IVF8192, nprobe 64, graph seeds 113/114, complete fp32 shard
  search, and the accepted weighted fuzzy-edge sampler;
- exact R0180 target exposure, represented by the rational
  `2,026,478 × 409 / 603,086,368` consumed positive rows per directed edge;
  each new horizon is the first whole update at or above that target;
- one fixed mixed comparison core (the complete quarter population), fixed
  FineWeb/RedPajama/Pile slices of that core, and R0171's genuinely disjoint
  post-8M Pile query reserve.

The common per-corpus cores are in-support diagnostics. The accepted embedded
first view contains no genuinely held-out prompted FineWeb or RedPajama
reserve. Do not label those cores OOD and do not add re-embedding to this
campaign. Density and Pile projection FFR remain diagnostic; the primary
functional vector is mixed FFR, mixed purity fidelity at k256/k1024, Pile OOD
recall@10, and per-corpus FFR.

This is the deployable matched-dose scaling estimand: every rung receives the
same consumed-positive-draw exposure and a complete cosine schedule, so N also
changes the schedule horizon. It is not a fixed-step optimizer-trajectory
ablation.

## Decision branches

Apply a preregistered `0.97×` per-step retention margin to every primary metric
for quarter→half and half→full.

- Every step passes: record composition-controlled scale retention; the prior
  FineWeb-only/mixed contrast was composition-confounded. Do not run seed 43.
- A metric declines at both steps and full/quarter is below `0.97² = 0.9409`:
  record a composition-controlled size-regression signal. Replay seed 43 only
  at the first materially failing boundary. If confirmed, one targeted h4096
  sibling at that boundary may be drafted; do not launch a width ladder.
- Any other miss: boundary/discordant. Replay seed 43 only at the first
  sub-0.97 boundary before making a size or capacity claim.

The near-2M mixed quarter cell may be compared descriptively to the accepted
FineWeb-only 2M family to estimate the composition shift, but that comparison
is not a causal size cell.

## Budget and boundary

Authorize one autonomous queue, expected about `4.6 GPU-h`, hard-capped at
`7.5 GPU-h`: CPU population derivation; quarter graph/train/panels; half
graph/train/panels; evaluation-only replay of the accepted R0180 full model on
the same core; synthesis. No new embeddings, seed sweep, capacity run,
registry/publishing action, SAE claim, or unrelated filler is authorized.

Fold two correctness fixes into the model-producing release: literal requested
and consumed dose fields in each train receipt, and an exact nonempty
`train_checks` set. Do not create a governance-only round for either fix.

The campaign becomes complete when this queue is terminal, its result and
independent review are published, and the decision branch is recorded. A
seed-43 or capacity follow-up requires a new preregistered round under the
branch above.
