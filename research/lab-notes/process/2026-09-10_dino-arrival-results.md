# DINO source arrival: frozen transfer is strong; unseen movement has a tail

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-compare-v2.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-perq.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-independent-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-tail-check.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-result-review.md`.
**Models:** `gsv:/data/latent-basemap/sandbox/dino-arrival-t0/champion-bs16k/`; updates `gsv:/data/latent-basemap/sandbox/dino-arrival-t0/updates/`; fresh control `gsv:/data/latent-basemap/sandbox/dino-arrival-final/champion-bs16k/`.

## Decision

Training and four-model evaluation finished. Overall promotion FAIL: synthetic
B250 gain is .00861, below the preregistered .03. Real-content quality retention
and anchor-heldout movement pass. The frozen map already places synthetic
queries well, so this failed minimum-gain criterion does not imply the pipeline
needs more training to handle these sources.

Independent deployment check finds an additional limitation: on wholly unseen
real queries, anchored movement has a small mean but a substantial tail.
This was missing from the runner's first receipt. Reporting review is closed with the limitations below explicit; no new training launched in this review.

## Design and verified identities

Full DINOv2-1536, 2M real-source T0 plus 400K synthetic-source arrivals, final 2.4M.
This is actual row-count addition, unlike Card 004's fixed-size Chinese replacement.
All 2M old rows are retained. Pool-position draw IDs are unique; both draws exclude
the entire common-v2 reference/validation set. Native anchor targets exactly match
trained-T0 coordinates at the corresponding final-local row IDs. Active anchors
1.8M plus 200K anchor holdouts partition the old 2M rows. Those holdouts still
participate in graph training. The separate 6000 real validation queries do not.

T0 and fresh-final use the champion objective, device_int8 residency, seed 42,
rank-negative windows 500K and 600K respectively. Both updates start from the same
saved T0 hash 3797fe9819dcd808, with the same final graph and 140K attempted-step
budget; lambda .02 versus 0. The fresh control has 407,949 planned updates versus
T0's 338,332; different total training exposure is an explicit control limitation.
Actual successful optimizer steps/AMP skips are still requested for the manifest.

## Quality on the fixed common DINO reference

Recall is recovery of 15 original-D reference neighbors inside B nearest projected
reference points. Same fixed reference and excluded queries for every model.
Reference follows the original pool draw; it is not source-balanced. Means below
weight the three synthetic or five real query cohorts equally (1200 queries each).

| Model | Synthetic B250 | Synthetic B2000 | Real B250 | Real B2000 |
| --- | ---: | ---: | ---: | ---: |
| Frozen real-source T0 | .76598 | .88313 | .73863 | .85586 |
| Anchored update | .77459 | .88596 | .74290 | .85520 |
| Unanchored update | .76378 | .88339 | .73054 | .85254 |
| Fresh final | .78791 | .89348 | .74507 | .85736 |

Synthetic B250 anchored-minus-frozen is +.00861, paired query CI [.00515,.01201].
Anchored-minus-unanchored is +.01081 [.00722,.01427]; anchored-minus-fresh is
−.01331 [−.01894,−.00787]. At B2000 anchored-minus-unanchored is +.00257 with
CI [−.00076,.00581], so no universal quality superiority claim is justified.
Pointwise query-bootstrap intervals quantify query sampling, not seed variability.

Anchoring recovers 39.3% of the observed fresh B250 improvement (27.4% at B2000).
Fresh training itself improves synthetic B250 by only 2.19 points, below the
3-point minimum selected for this experiment. That is observed modest headroom
in this comparison, not a theoretical upper bound or reason to relax the gate.
Real-source anchored mean changes are +.00427/−.00066 at B250/B2000; worst source
loss at B2000 is −.0045, within the .01 guard. Unanchored fails old-quality retention.

The initial scorer incorrectly required EVERY synthetic source to improve .03,
where the preregistration requires the AGGREGATE, and reused the anchored CI
for the unanchored gate. Independent corrected aggregate checks still fail both
arms. Runner must version the correction and retain the original receipt.

## Movement: anchor holdouts and wholly unseen queries are different

Rotation/translation is fitted only on active old anchors. No scale adjustment.
Independent audit uses fixed full-T0 centroid-p90 radius 33.672814 (initial float32
metadata 33.6717 differs slightly; no practical effect on these conclusions).

| Model | Anchor-heldout mean | Anchor-heldout p99 | Unseen real mean | Unseen real p99 |
| --- | ---: | ---: | ---: | ---: |
| Anchored | .002917 | .009069 | .008000 | .194085 |
| Unanchored | .674600 | 1.591436 | .654631 | 1.550104 |
| Fresh final | .444378 | 2.675890 | .408840 | 2.629814 |

All values are fractions of the fixed radius. The anchor-heldout gate passes:
mean≤.01 and p99≤.05. That gate was specifically defined on points excluded
from the anchor loss, not points excluded from graph training. Do not claim
that it establishes deployment-wide movement guarantees.

Among 6000 wholly unseen real queries, 164 (2.73%) move more than 5% of the radius
under the anchored update; 108 (1.8%) exceed 10%. Unseen p95 is 1.27% but p99 is
19.4%. The tail spans all five source cohorts (35 laion, 23 coyo, 28 commoncatalog,
36 megalith, 42 cc12m above 5%). Anchors still reduce unseen mean movement by about
82× versus ordinary fine-tuning, while leaving this nontrivial tail.

Verification ruled out two simple artifacts: raw FP16-derived versus renormalized
inputs give essentially identical drift statistics; CPU checkpoint reload on 2000
training holdouts matches saved coordinates with p99 error below 5e-7 radius.
The observed gap between anchor holdouts and wholly unseen points warrants
further investigation; its mechanism is not yet established.

## Neighborhoods between source groups

Initial cross-group recall at B250: frozen .7781, anchored .7809, unanchored .7679,
fresh .7898 (per-query means over 3570 eligible synthetic queries, 35067 truth edges).
Pooled-edge values are .7817/.7828/.7703/.7918 respectively. The code counts
true neighbors OUTSIDE all three synthetic sources, including the diagnostic
source diffusion-aesthetic, rather than neighbors with any different individual
source label. Precise relabeling and per-query cross-group arrays/paired intervals
were requested. These values are not interchangeable with the Chinese
cross-language instrument. Natural pool-weighted query aggregates are also
pending in the runner's corrected report.

## Cost and practical next work

Measured fit times: T0 4035.27s (67.3min), fresh 4862.03s (81.0min),
anchored 2406.4s (40.1min), unanchored 2298.6s (38.3min): 3.778 training GPUh,
excluding graph/build/load/projection/scoring overhead. All recorded fit times
are within their stage limits. Freshness checks and a false promotion gate
establish a completed evaluation, not a successful scientific promotion.

For a practical demo, frozen projection is already useful on the held-out
synthetic queries; it needs no update training and preserves the existing mapping.
The anchored update offers modest quality improvement and much greater stability
than ordinary fine-tuning or fresh training, but the unseen tail should be shown
rather than hidden behind the excellent anchor-holdout average.

Finish CPU reporting and inspect tail examples/checkpoint availability first.
A targeted candidate to cost is old-content replay outside the graph-training
set, with T0 predictions as a consistency target and an independent evaluation
holdout. It asks whether stability extends beyond graph members; increasing the
same training-anchor weight or repeating seeds does not directly test that gap.
Do not use sealed queries as replay targets or declare the candidate effective
without testing. No additional GPU experiment is authorized by this review.

## Delayed runner narrative: corrections of record

The later-delivered 10:38 runner report called the gain gate "unreachable" and
fresh training a "ceiling." Neither follows from this experiment: fresh is one
comparator, and the observed aggregate frozen-to-fresh B250 gap is .021926,
not the approximately .026 quoted from selected source values. Strong frozen
transfer also does not formally establish absence of distribution shift or
synthetic density sinks; that would require the relevant geometry/forensics.
The positive .008611 anchored gain is below the predeclared practical minimum,
not evidence of zero adaptation. The report's prose radius 17.9 is incorrect
for DINO; the actual fixed radius is approximately 33.67. Runner is consolidating
these corrections with the already-requested unseen-tail reporting, without a
second experiment or duplicate scoring pass.

## Review closeout — corrected executable gate and bounded claims

The corrected v2 receipt preserves the overall FAIL. Codex also found and fixed
the original bug still present in the production scorer: the runner's v2
postprocessor alone had been corrected. Both scripts now share an aggregate
arrival gate with each arm's own paired interval, using unrounded thresholds.
The postprocessor computes the overall conjunction instead of hardcoding false.
Five regression checks cover aggregate-versus-per-source logic, arm-specific
uncertainty, rounding, non-finite values and unexpected cohort imbalance.
Both actual saved arms still fail; no model projection or GPU work was repeated.
Validation: `gsv:/data/latent-basemap/sandbox/overseer-codex/card005-gate-regression.json`.
The shared gate's deterministic bootstrap gives anchored CI [.00526,.01206];
the earlier audit interval [.00515,.01201] uses different bootstrap draws.
This small Monte Carlo difference does not change the decision; v1/v2 are preserved.

Removed the remaining unsupported "unreachable" claim from the runner report's
opening. Cross-group figures are point estimates: cross-group per-query
hits/denominators were not persisted, and total-recall arrays cannot reconstruct
their paired intervals. Exact successful optimizer counts also remain unreconciled:
338,332/407,949 are scheduled attempts, with 155 AMP skips reported for T0.
These limitations do not overturn the measured wall time or the quality verdict.

Natural pool-weighted query reception, restricted to the eight main source
cohorts, is B250/B2000: frozen .7583/.8714, anchored .7628/.8725,
unanchored .7517/.8699, fresh .7684/.8771. These weights describe this pool;
they neither rebalance the reference set nor establish performance on another corpus.

Next work is CPU diagnosis and costing: inspect frozen/anchored thumbnail pairs
for unseen drift outliers and a matched stable sample, then cost real-content
teacher replay outside the training graph. Extra replay rows must exclude the
entire seal. Endpoint-only update checkpoints preclude a retrospective early-stop
curve. A new bounded training card requires a concrete recipe and resource estimate;
unused card budget does not select an arm automatically.
