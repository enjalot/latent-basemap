# GPU priorities for the next 12–24 hours

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/multilingual-audit.md`, `gsv:/data/latent-basemap/sandbox/exp-e1-ladder.json`, `gsv:/data/latent-basemap/sandbox/fullcorpus-dino-12m-pca768-3d/manifest.json`

Review at approximately 00:23–00:32 UTC September 10 (September 9 evening US
Eastern). Proposed allocation, not a launch card or new spending authorization.

## Current position

No GPU training is active (0%, 5 MiB). The handoff's CPU audit completed; the
overseer had not processed it into another decision. Watchdog delivery later
stalled because the bridge mistook dim suggested prompts for user drafts.
Existing completed scope is DINO
12M 3D plus 103,816,750-row projection, all 30M Jina embeddings, and two 2M
Jina multilingual heads. The visualization agent reports the separate public
MONET CLIP Space published, including search and thumbnail fixes. That is a
4M-trained CLIP artifact, not the latest DINO head.

The multilingual source scripts remain untracked and need a reviewed commit
before publication. The audit's proposed scientific wording corrections are
accepted below. No new training was launched by this review.

## Evidence and corrections

Re-read both saved per-query arrays and confirmed cohort identity. The balanced
arm takes English from 50% to 18.27% of its 2M draw. At B=250 it gains 0.0228
on the 20 non-English cohorts and loses 0.0231 averaged over the three English
registers (worst English loss 0.029). It fails the preregistered 0.01 EN guard.
Chinese/Japanese gains are 0.0773/0.0704. A useful tradeoff is possible even when
the overall average stays flat.

The +0.0168 aggregate is **cohort-balanced**, not a natural-corpus aggregate
or strictly a language-balanced average: English has three cohorts, each other
language one. Weighting query cohorts to the corpus's 50% English gives about
−0.0001 at B=250 and +0.0001 at B=2000. The reference remains balanced under
both weightings; this is not a new evaluation against a natural-mixture reference.
Individual query-bootstrap intervals are not seed uncertainty, and the reported
significant-cohort counts are not multiplicity controlled.

This is a fixed-size mixture comparison, not a Jina scale test. DINO's separate
fixed-B result is 0.8712/0.8734/0.8745 for 2M/6M/12M; it gives weak reason to
spend more on the same DINO ladder, but does not predict a Jina scale law.
The latest DINO 3D scores are promising; fixed-reference, common-query comparison
is still needed, and the 12M 2D/3D recipes differ in endpoint reuse.

## Recommended sequence

| Work | Planning budget | Decision / stopping point |
| --- | --- | --- |
| Project existing Jina 2M proportional head over all 30M rows; prepare browseable comparison | 0.5 GPU-h cap; viewer build is separate CPU/engineering time | Establish the actual text-demo bottleneck before increasing training size. Benchmark a shard, stream all rows, verify IDs and counts. |
| One 2M draw with **40% English** (800K EN, 60K per other language) | 1–1.5 GPU-h | Find useful non-English gains without >0.01 English loss on the fixed evaluator. Keep recipe/seed/reference unchanged. Report all EN registers as well as their mean. |
| One Jina 2M **3D twin**, using the existing proportional draw/graph | 1–1.5 GPU-h | Test whether another coordinate improves tight-budget placement without harmful cohort regressions. Score the same reference/queries at both budgets; no own-budget promotion rule. |
| One 6M Jina head, conditional on the small-model review | 3–4 GPU-h provisional | Compare against the selected 2M recipe on the common evaluator and concrete browsing failures. Do not automatically fund both mixture arms (6–7h). |
| Deliberate missing-language arrival pilot | 4–6 GPU-h exploratory cap, second window | Compare frozen projection, an anchored update, and a fresh model after adding a language withheld from initial training. Measure new-language gain, old-query neighborhood loss and tail movement in a fixed frame. |

Two existing 2M runs took **3,353/3,354 seconds of training** (~56 minutes)
each, plus ~2.6 minutes kNN and ~1 minute graph processing. Audit reports ~16.6
GB VRAM. These support the 1–1.5h small-arm budget. The 6M figures extrapolate
training/graph costs and require a memory preflight; they are not measurements.

Why 40% EN instead of the runner's ~28% sqrt_block suggestion: linear
interpolation between the measured endpoints would put mean EN loss near
0.0073 and worst-register loss near 0.0091 at 40%, plausibly inside the 0.01
guard. At 28%, the expected mean loss would be ~0.016. This is an arm-selection
heuristic, not a predicted result or a guarantee of monotonicity.

Projection should take minutes, but the audit's exact ~130-second estimate is
an extrapolation from a different DINO path. Jina's 30M×768 fp16 inputs require
reading ~46 GB; coordinates are only 240 MB in 2D / 360 MB in 3D. Measure
shard throughput and separate GPU projection from indexing/text serving.

In the first 12-hour window, allocate roughly **6–8 GPU hours**, including the
conditional 6M head, and retain the rest for failures or a result-driven follow-up.
Run a bounded CPU common-reference DINO 2D/3D comparison alongside preparation;
its existing nearest-neighbor scorer accepts arbitrary coordinate dimension.
Do not rerun DINO training just to enable that evaluation.

For the second window, the missing-language pilot has more pipeline upside
than another blind size increase: it asks when a frozen map needs an update
and what that update costs. Prior four-step MiniLM growth had low average
movement but failed the final code-gain gate, so stability alone is insufficient.
Use disjoint held-out new-language queries and old-map points not used as
anchors. The initial model must really exclude the arrival language; the
existing all-language Jina heads cannot serve as that control.
Landmarked updates are established in [Parametric UMAP's documentation](https://umap-learn.readthedocs.io/en/latest/transform_landmarked_pumap.html);
the experiment's value is a practical controlled multilingual result, not a
claim to have invented anchored retraining. Port/evaluator readiness may
dominate elapsed time; 4–6h is a cap, not a completion promise.

## Resources and operations

One heavy GPU job at a time, common flock and live coordination states, ≤30 GB
total VRAM. Host currently has ~114 GiB available, but swap is nearly full;
watch new swap activity and anonymous RSS rather than clearing caches or
assuming swap occupancy means current pressure. Available disk: ~919 GB on
/data, ~317 GB on /data2. Stream projections and stage new artifacts on /data.

Fixed notification defects during this review: delivered event paths now
refer to their retained location; repeated watchdog delivery deferral now emits
one durable overseer alert rather than silently repeating forever. Wrapped
busy markers are recognized. The root delivery fault was mistaking dim Claude
suggestions for real drafts: checking both the input cursor and text styling
now distinguishes them. Focused tests covered dim suggestions, typed/mixed
drafts and wrapped busy markers; both live Claude prompts passed while busy
Codex deferred. Actual drafts still block delivery; sessions must remain alive.
Issued CPU-only card 002 for a bounded common-instrument DINO 2D/3D comparison.
