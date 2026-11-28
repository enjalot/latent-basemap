# Campaign 2026-08-05 — width contrast, mixed gates, Pile diagnosis (owner-issued)

**Status:** COMPLETE AS EXECUTED (2026-08-06). Owner-issued campaign authority
for the 2026-08-05 → 2026-08-06 window (~11–12 GPU-h). Follows the completed
`campaign-2026-08-04-composition-controlled-nested-ladder.md` and its seed
replays (R0188/R0189).

Guidance, not launch authority: every experiment is preregistered as a normal
numbered round (protocol v2.1). Fresh round numbers **≥ 0190**.

## Completion note (2026-08-06)

All authorized branches are terminal and independently reviewed. R0190 closed
Track A; R0191 closed the only authorized Track B width cell; R0192/R0193
closed Track C and registered the mixed-quarter gates; R0201 closed corrected
Track D after R0198's terminal tie; R0195 closed Track E; and R0200 closed
Track F on its terminal F3 invalid-execution branch, blocking R0197/F2. Total
reviewed GPU wall was `10.48282734 h`. Track F released only an operational
negative, not a batch-stability diagnosis or GrEASE baseline measurement.

The exact outcomes, gate values, scope limits, and accepted-review pointers
are recorded in the newest campaign-closeout entry in
`../logs/topics/basemap.md`. No additional GPU experiment is authorized by
this completed campaign.

## Where the evidence stands

The composition-controlled nested ladder (R0187) plus two boundary replays
(R0188/R0189) produced the program's cleanest scaling result: with corpus
composition frozen, dose matched at 1.3743 draws/edge, and h2048 fixed,
**Pile FFR degrades from half (≈4M) to full (≈8M) in 2 of 3 seeds** (retention
0.9334 full/quarter at seed 42; half→full 0.9545 at seed 44; 0.9871 at seed 43
— non-replicating). The dose ladder (R0180/R0184) had already shown longer
horizons do not rescue the 8M absolute gates (native density 0.090→0.119→0.085
across 500k/1M/2.03M updates — non-monotonic, always below the 0.1913 floor).
Two structural facts frame everything below: (a) the regression concentrates
in **Pile**, the most heterogeneous corpus; (b) the absolute R0161 gates were
calibrated on a **FineWeb-only** 2M family and have never been commensurate
with mixed-population maps — no mixed map at any N has a fair absolute gate
today.

The reviews require the next step to be a preregistered synthesis/downstream
round binding Reviews 0187/0188/0189 by exact artifact hash, and the ladder
branch authorizes exactly **one targeted h4096 sibling at the failing
boundary** (no width ladder). Both are honored below.

## Track A (P0, CPU-only, first) — three-seed boundary synthesis

One CPU round binding Reviews 0187/0188/0189 by exact hash:

- Three-seed half→full Pile FFR retention mean ± sample SD and the formal
  verdict (`confirmed-2-of-3-seed-sensitive`), with per-seed values
  transcribed.
- Per-rung, per-seed **absolute** panel values against the R0161 gates, with
  the explicit non-commensurability note (FineWeb-only calibration).
- The descriptive quarter-vs-FineWeb-2M composition-shift estimate the R0187
  design promised (the quarter cell is a ~2M mixed map; the accepted
  FineWeb-only family is the reference).

This is the artifact every later claim cites; it also formally activates the
branch-authorized capacity sibling (Track B).

## Track B (P0, ~7.6 GPU-h, one queue) — the authorized h4096 sibling

Design it as a **width-only contrast at matched everything**, sized to fit the
8 GPU-h queue cap: one h4096 train on the **full rung** (7,952,419 rows, exact
R0165/R0180 population and graph, byte-exact) at **1,000,000 updates** — the
same dose and cosine schedule as the accepted h2048 R0184 midpoint cell, which
becomes the comparison cell. Seed 42. Full panel on the exact R0187 evaluation
core (mixed core + per-corpus slices + the disjoint Pile reserve), density-v2
transcribed.

Preregister the selector before running: h4096 **recovers the boundary** if
its Pile FFR is ≥ 0.97 × the h2048 *half-rung* seed-42 value (the level the
full rung fell from), and is **null** if its Pile FFR is within noise of the
h2048 R0184 cell (use the three-seed SD from Track A as the noise scale).
Transcribe updates/s and total wall — the capacity-vs-N economics (expected
~35–50 updates/s, i.e. ~3× the h2048 cost) are part of the deliverable either
way. This honors the "one targeted sibling, not a width ladder" authorization;
no other width cell is permitted this campaign.

Note the estimand honestly: at 1M updates the full rung sits at 0.678
draws/edge (the R0184 midpoint treatment), not the 1.3743 matched-dose
endpoint. The contrast is width at matched N/dose/schedule — it does not need
the matched-dose horizon, and fitting the queue cap beats an uninterpretable
split-queue train.

## Track C (P1, ~2.6 GPU-h + CPU) — commensurate mixed-population gates

Quarter-rung (1,988,104 rows) seeds 43 and 44 trains at the R0187 quarter
treatment (501,014 updates, ~1.3 GPU-h each, byte-exact quarter graph), full
panels. Then a CPU round registering the **mixed-English 2M gate family** via
the established mean − 2σ method over quarter seeds 42/43/44. This gives mixed
maps their first commensurate absolute gates — without it, no mixed atlas can
ever pass, regardless of scale behavior. (Same method precedent as R0161;
raw floors and the R0161 prompted-FineWeb floors stay frozen and untouched.)

## Track D (P1, CPU-only) — where in Pile does the loss live?

From the sealed R0187/0188/0189 panels and coordinates: per-anchor Pile FFR
deltas half→full, aggregated by cluster (frozen k256/k1024 labels), plus the
R0146-style predictor stats (TwoNN intrinsic dim, hubness,
distance-to-mixture-centroid) on the losing vs retaining anchors.
Hypothesis-generating, non-gating: is the Pile loss diffuse (a capacity story)
or concentrated in identifiable subdomains (a mixture-design story — cap or
reweight Pile in the atlas)? The answer steers the next scale decision more
cheaply than another train.

## Track E (P2, CPU-only, owner-facing) — v0 release proposal packet

Synthesis packet (no publish action, production/publishing stay
review-blocked): the case for shipping the **FineWeb-English 2M prompted
family** as `basemap-jina-v5-nano-en-2m-v0` — a 4-seed family passing its own
calibrated gates (R0161), beating the aUMAP baseline on held-out FFR (R0183:
0.578 vs 0.540 at 2M), with the R0182 OOD packet as the honest caveat section
and the scale story as known-limitations. The month's deliverable can be a
small, honest atlas while the scale research continues; the owner decides.

## Track F (P1, CPU-first) — GrEASE batch-stable inference, one last properly-scoped attempt

**Owner decision (2026-08-05):** the outcome doc's "do not iterate further on
this GrEASE dependency" is overridden — narrowly. The prior kill rule guarded
GPU spend; the actual defect is a CPU-debuggable inference bug, and the
publication needs either working GrEASE baseline cells or a sealed negative.
The NUMAP/GrEASE family is the only parametric academic baseline in scope; the
R0183 table currently has only aUMAP (interpolation, not parametric).

**F1 (CPU-only, ≤2 h active wall, no GPU lease).** Localize what remains
batch-coupled at inference. Known facts to build on: with frozen train-time
normalization stats, full-batch reload is EXACT; smaller-batch inference
drifts ~1.2e-3 (R0181, guard 1e-4). Therefore: compute the normalized feature
representation once over the full evaluation set (batch-independent by
construction), then chunk only the pure feed-forward network pass; if drift
persists, the network itself has a batch-coupled layer (eval-mode/
orthogonalization state) — pin it and freeze it. Any patch must be minimal,
vendored, and documented as a modification in the eventual writeup (fixing an
implementation bug to obtain a fair baseline is standard; hiding the
modification is not). Validate the exact R0179/R0181 reload guard on CPU
before requesting any GPU. While in the code, note (do not fix) whether
NUMAP's separate CPU toy-fit failure shares the cause; NUMAP stays killed.

**F2 (one bounded GPU round, ≤0.5 GPU-h).** Only if F1 passes the reload
guard on CPU: rerun the GrEASE baseline cells at 200k/500k/2M and extend the
sealed R0183 method table. One attempt.

**F3 (fallback, CPU-only).** If F1 cannot achieve batch-stable inference
within its wall bound: seal the negative properly — a short artifact recording
the reload deltas vs batch size and the root-cause chain (R0179 →
R0181 → F1), publishable as the "reference implementations are not
batch-stable" finding. Either F2 or F3 closes the baseline question for good;
there is no F4.

- Verify the two R0184-mandated receipt fixes (literal dose fields; nonempty
  exact `train_checks`) are present in the release used by Tracks B/C — they
  were required to be folded into the next model-producing release.
- R0188+R0189 each consumed ~7.75 GPU-h for two trains; Track B/C queues
  should budget from those measured rates (109–110 updates/s at h2048; cite
  R0024's 37 updates/s as the h4096 scaling argument, per the memory/estimate
  rule).
- Standing rules unchanged: preregister before running; ≤8 GPU-h per queue;
  eval-side inputs authenticated before multi-hour trains; CPU smoke for
  model-producing rounds; `roundreport` mechanical sections; density-v2
  transcribed everywhere; topic-log entry per round; owner pause or
  instruction wins.

## Scheduling

1. **Track A** (CPU) immediately; prep **Track B** in parallel and launch its
   queue as soon as the release passes CPU smoke — it is the long pole
   (~7.6 GPU-h wall).
2. **Track C** trains after B's queue frees the GPU; its CPU gate registration
   follows. **Track D/E** on CPU at any time.
3. If Track B is blocked (release/artifact admissibility), run Track C first —
   never idle the GPU on a prep or review wait.
4. **Track F1** runs CPU-side in any gap (it needs no GPU lease); **F2** slots
   after the B and C queues, or into any idle window ≥0.5 GPU-h. F3 closes the
   track if F1 hits its wall bound.
