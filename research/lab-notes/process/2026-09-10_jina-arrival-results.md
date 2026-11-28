# Chinese arrival: anchoring preserves the frame, but misses one quality guard

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-compare.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-prereg.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-movement-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-result-review.md`; models/manifests `gsv:/data/latent-basemap/sandbox/jina-ladder-2m-s0/updates/`.

## Decision

Card 004 training finished. The anchored update passes new-language reception
and independently corrected anchor-heldout movement gates, but FAILS overall
promotion because Vietnamese B2000 recall loses .0163, exceeding the .01 guard.
Preserve that result; do not lower the threshold retrospectively. Corrected V2 movement and per-query receipts, final wording and the bounded
orchestrator failure-handling repair have been reviewed. Card 004 is closed;
see the final closeout below for validation limits. No further GPU arm is authorized.

The useful operational result is that a map can learn substantially better
placement for an arriving language while keeping its old frame nearly fixed.
This is one controlled distribution-change update, not proof of repeated growth
or universal stability. The training draw stays 2M: 50K Chinese rows replace
50K other-language rows, rather than increasing row count.

## Quality on the common multilingual evaluation

Recall measures recovery of the 15 high-dimensional reference neighbors within
the nearest B map points, using the same balanced reference and held-out queries.
Old-content aggregates below weight the 22 non-Chinese cohorts equally; English
has three register cohorts. They are not natural-corpus-weighted averages.

| Model | Chinese B250 | Chinese B2000 | Old B250 change vs S0 | Old B2000 change vs S0 |
| --- | ---: | ---: | ---: | ---: |
| Frozen S0 | .1728 | .4442 | — | — |
| Anchored update | .3291 | .7427 | +.0092 | −.0023 |
| Unanchored update | .3201 | .7549 | −.0122 | −.0189 |
| Existing fresh-final | .3198 | .7711 | — | — |

Anchored Chinese B250 gain is +.1563, paired query-bootstrap 95% CI
[.1423,.1708]. Unanchored gain is +.1473 [.1334,.1617]. Anchored B250 is
numerically close to fresh training; no significance claim for that comparison.
At B2000 anchored recovers roughly 91% of the frozen-to-fresh Chinese gap,
but remains .0284 below fresh. Ratios use rounded reported means.
The worst old B2000 cohort is Vietnamese (.7272→.7109); aggregate retention
alone would hide this failure. Unanchored fine-tuning fails both quality and
movement guards. Query resampling does not quantify training-seed uncertainty.

## Independent movement audit

Both updates share the same saved S0 initialization hash. We independently
verified every global-ID join and exact native-scale target: 1.95M old rows,
1.755M active anchor candidates and 195K excluded from anchor loss. All these
rows still participate in graph training; anchor holdouts are not wholly unseen
examples. Both arms are compared on the same 195K rows.

| Movement / fixed S0 radius | Anchored | Unanchored |
| --- | ---: | ---: |
| Anchor-heldout mean | .007496 | .316870 |
| Anchor-heldout p95 | .013735 | .575462 |
| Anchor-heldout p99 | .042136 | .912738 |
| Preregistered mean≤.01 and p99≤.05 | Pass | Fail |

Anchoring reduces mean movement on these held-out-from-anchor rows by about 42×
in this comparison. Rotation/translation are fitted without scale adjustment.
Fitting alignment on active anchors alone gives essentially the same heldout
result. Raw anchored movement is similarly small (.007518 mean), so this is
not stability created by a large alignment correction.

The original scorer gated all retained rows rather than anchor holdouts and
used F.churn's retained-subset radius 17.4525 while reporting full-S0 radius 17.4758.
The anchor metadata used a median-centered radius 17.8960 instead. The independent
audit uses the canonical full-S0 centroid-centered p90 radius 17.4758486581 and
explicit heldout metrics; the movement verdict survives these corrections.
Original receipts remain historical evidence; runner must version the corrected
comparison and persist per-query arrays, which the original scorer omitted.

Lambda .02 was fixed before updates, but its transfer from MiniLM should be
described as a heuristic. Equal UMAP kernel parameters and native-coordinate
loading do not prove equal radii or equal relative anchor-loss gradients.

## Cost and next decision

Recorded fit time: S0 3357.8s (56.0min), anchored 2233.9s (37.2min),
unanchored 2119.2s (35.3min): total 2.142 GPU training hours. Preparation,
projection, loading and scoring are separate; this is not total occupied time.
Updates took 1.209 training hours, above the earlier .85h estimate, but within
the card's allocation. GPU was idle at review. Card 003's requested 3D twin and
both 30M projections were already delivered; its conditional 6M was skipped.

First finish CPU diagnostics: Vietnamese paired uncertainty, per-query arrays,
cross-language neighbor recovery, and movement on wholly unseen old seal queries.
These clarify whether the remaining problem is a localized neighborhood change
or a broader deployment concern without spending more training time.

If another GPU allocation is later considered, prioritize a shorter anchored
update or an earlier saved checkpoint to test whether Chinese reception saturates
before the Vietnamese regression. Keep the failed gate and label any outcome-
informed selection exploratory. Increasing lambda blindly is weakly motivated:
coordinate stability already passes. A repeated arrival chain would then test
cumulative drift, once a useful per-update operating point is identified.
Neither proposal is a launch instruction or seed-replication campaign.

## Completed CPU reporting: claim audit

**Additional assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-compare-v2.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-perq.npz`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-claim-audit.json`.

The saved per-query arrays cover all four heads and both budgets on the same
27,600 query IDs; finite values and ID correspondence independently checked.
Vietnamese B2000 anchored-minus-frozen CI is [−.0208,−.0116], entirely beyond
the −.01 point guard. Anchored still does better than unanchored on Vietnamese:
+.0122 [.0071,.0172]. This strengthens the case for retaining the failed gate.

The runner's "beats unanchored on every axis" claim is incorrect. Independent
paired query bootstrap on the saved arrays gives these Chinese contrasts:

| Anchored minus comparator | Mean | Query-bootstrap 95% CI |
| --- | ---: | --- |
| Unanchored, B250 | +.00900 | [.00083,.01728] |
| Unanchored, B2000 | −.01222 | [−.02022,−.00472] |
| Fresh-final, B250 | +.00933 | [−.00095,.02000] |
| Fresh-final, B2000 | −.02833 | [−.03767,−.01878] |

Thus 106% of the fresh B250 gap is a point estimate; superiority over fresh
training is not established. Anchors have a clear frame/old-retention benefit
in this paired experiment, with a Chinese broad-neighborhood quality tradeoff.
These exploratory pointwise intervals use 4,000 query resamples, not seed
replication or a multiple-comparison guarantee.

Cross-language B250 recovery .3745→.3050 is a 6.95-point decline (18.6% relative),
not merely a "slight dip." This score is the mean per-query fraction of true
non-Chinese neighbors recovered, conditional on having at least one such
neighbor: 394 of 1,200 Chinese queries, containing 2,218 of 18,000 truth edges.
It does not describe all Chinese queries or establish cross-language performance
relative to unanchored/fresh models without scoring those controls.

The initial orchestrator patch remains incomplete: it logs stage failures and
continues, so stale valid artifacts can still produce a DONE report after a
failed rerun. Runner was directed to exit immediately on stage errors and
validate current-run provenance and complete finite metrics, with CPU-only
mock failure checks. This does not invalidate the current saved model results.

## Independent four-model cross-language check

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-crosslang-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-crosslang-perq.npz`; audit script `gsv:/data/latent-basemap/sandbox/overseer-codex/audit_card004_crosslang.py`.

CPU-only reprojection on the same 394 eligible Chinese queries gives:

| Model | Query-macro cross-language recall, B250 | Pooled truth-edge recall |
| --- | ---: | ---: |
| Frozen S0 | .37450 | .47115 |
| Anchored | .30502 | .44094 |
| Unanchored | .28258 | .41794 |
| Fresh-final | .27077 | .42110 |

Paired query-macro differences for anchored: versus frozen −.06948,
95% CI [−.09754,−.04051]; versus unanchored +.02244 [.00496,.04060];
versus fresh +.03425 [.00803,.05964]. All use the same conditional 394-query
support, with 4,000 paired query resamples. Pooled edge recall weights queries
with more cross-language true neighbors more heavily and gives different
values; do not mix these estimands.

The cross-language decline is present in all three models trained on Chinese,
including fresh training. Anchoring mitigates it in this comparison. This
suggests a local-versus-cross-language neighborhood tradeoff worth investigating;
it does not establish its cause or show that all further updates must worsen it.
More total Chinese recall and a stable old frame do not alone establish that
cross-language browsing improved.

For the owner's practical pipeline goal, a useful next diagnostic is whether
Chinese reception saturates before cross-language recovery or Vietnamese quality
falls, using saved checkpoints if available. If not, a future explicitly budgeted
shorter-update arm could create that trajectory. Inspect cross-language graph
edge coverage before proposing changes to edge sampling. A second seed can
check repeatability, but is not the only evidence-warranted next experiment and
is not the current priority. No new GPU run authorized.

## Final closeout

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-closeout.md`; validator `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/validate_card004_done.py`; checks `gsv:/data/latent-basemap/sandbox/test_card004_failclosed.sh`.

Card 004 is complete and reviewed; promotion remains FAIL. The final runner
report incorporates the budget-specific quality tradeoff and all-four-model
cross-language evidence. No additional GPU run is authorized.

Independent rerun: 7/7 validator cases pass, and shell syntax is valid. Source
inspection confirms immediate exit on either update failure or comparison
failure, before DONE. The checks exercise stale/missing artifacts, non-finite
metrics, missing gate, and valid true/false gates; a failed promotion remains
an honest completed experiment. They are validator tests, not an end-to-end
failed-training test. Validation uses required block presence and numeric
finiteness, not a full typed schema; freshness is mtime-based. Current saved
four-model metrics were independently verified in the scientific audit above.
