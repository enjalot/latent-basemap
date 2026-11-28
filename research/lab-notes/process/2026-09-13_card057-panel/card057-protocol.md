# Card057 — targeted, bounded repair of collapsed outputs

2026-09-13, root-owned prospective development experiment. **NOT GPU RELEASED.**
This freezes the quality contract after ID selection and before any repaired
real-data coordinates or quality outcomes. It does not change historical gates.

## Question and fixed treatment

Does information before the final ReLU recover useful neighbors for known
collapsed outputs when only those outputs can move? Test the existing
`card057_confined_repair.py` operator without training or a coefficient sweep:
slope 1e-4, margin gate m/(m+1), FP64 offset cap 0.001R, then actual FP32 output.
Every active output must remain bit-identical to the original forward.
R is the frozen teacher-only reference RMS in `card057-panel/manifest.json`.
The two model checkpoints, 512 targeted queries per head, existing 900 general
queries and complete 250K reference are fixed by that manifest. Its 46-check
audit has passed. These are exposed-teacher, targeted development samples,
not fresh confirmation, corpus prevalence or replicated training seeds.

## Comparators and precision

Compare teacher, repair and per-row-norm-matched shuffled offset directions.
Shuffle reference, targeted queries and general queries separately with seeds
570570, 570571 and 570572 plus head index, persisting all permutations and
actual FP32 outputs. No query direction may enter the reference control.
Require at least32 nonzero offset donors in each targeted and reference set;
otherwise the directional hypothesis is uninformative, never a pass. Report
fixed points and realized FP32 norms; rounding need not preserve matched norms
exactly. A general set with fewer than2 nonzero donors remains unchanged in
the shuffled diagnostic and is disclosed. That finite-panel control is not
a deployable input-to-map function.

Each path uses its own complete reference coordinates. Primary retrieval uses
persisted device FP32 coordinates, evaluated with FP64 squared distances and
uniform expected inclusion at exact boundary ties. Encoder truth must likewise
handle ties at its 15-neighbor boundary: fractional inclusion weights sum to15,
and expected recovered mass is the dot product of encoder and map inclusion
weights divided by15. Persist deterministic/minimum/maximum map-tie diagnostics
as secondary outputs. Do not interpret arbitrary ID ordering as successful
separation. Reject or explicitly preserve failed input/projection fidelity
checks; never widen tolerance after viewing retrieval outcomes.

## Prospective decision, independently for each head

All conditions are required for a **development candidate**:

- Targeted mean B15 gain is at least0.01 against BOTH teacher and shuffled,
  with paired query-bootstrap confidence intervals entirely above0. Use
  4000 resamples, seed570573 plus head index, and two-sided98.75% intervals
  for the four predeclared head-by-comparator contrasts. Query uncertainty
  is conditional on the chosen models, reference and targeted population.
- Targeted B250 and B2000 losses against teacher are no greater than0.005.
- General equal-source B250/B2000 losses against teacher are no greater than
  0.005; no source loses more than0.01. General sparse deciles8–10 lose no more
  than0.005 in aggregate or0.01 in any decile, at both budgets. Deciles use
  the original encoder 15-neighbor RMS radii in the complete reference,
  with equal-count order broken by query ID before treatment scoring.
- General-panel trustworthiness and continuity at K15 lose no more than
  0.005 against teacher. Their reference population is the fixed900 general
  queries, distinct from the 250K retrieval reference. Report R_NX AUC as
  an additional diagnostic, not another promotion threshold.
- Active outputs are bit-identical and maximum actual FP32 displacement is
  at most0.0011R. The operator's FP64 cap remains0.001R; the larger measured
  bound is an explicitly prospective rounding allowance, not a claim that
  FP64 arithmetic certifies an exact FP32 cap. Report all norms and erasure.
- Median end-to-end projection time is at most1.10 times teacher on a fixed
  mixed input benchmark with one backbone, identical batches and alternating
  order, including correction, synchronization and output transfer. Persist
  at least5 measured repeats after warm-up, individual times and inactive
  prevalence. Also time an all-collapsed panel as a disclosed worst-case test.

Retention limits are practical point-estimate screens. Report their paired
intervals as well; passing these screens is not CI-based noninferiority.
Fewer unique output coordinates or prettier separation alone cannot pass.
Any selected candidate needs a separate confirmation decision and fresh panel
before a public model replacement; this card does not authorize replacement.

## Required implementation and admission

Freeze the normalized encoder input contract, original-source fingerprints,
HD tie/truth implementation, benchmark IDs, scorer, audit and runtime hashes
before real treatment outputs. Independently validate distance/tie arithmetic
on crafted ties and direct-distance real probes. Compare the actual original
device forward with stored teacher coordinates under the established035 bound
2e-4 + 2e-5*abs(reference); require exact support-mask identity for the admitted
rows and exact active-output identity against the same live forward. All
failures remain preserved. Audit real FP32 treatment/control outputs and gates
independently before declaring a candidate.

CPU preparation and scoring: CUDA hidden, at most16GiB and two math threads,
bounded services. Proposed GPU occupancy cap900s including canaries, failed
attempts, projections and benchmarks; cost admission is mandatory and may
stop the card without truncating its comparisons. Run only after054, inside
both existing leases, global VRAM below30GiB, host memory below48GiB and the
owner's existing deadline of2026-09-13T23:50:55Z. No launch release exists yet.
