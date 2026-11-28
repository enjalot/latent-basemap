# Shape-floor rescore and PCA-reference pilot closeout

**Machine:** GSV. **Assets:** [code, receipts, paired diagnostics and article changes](2026-09-13_card022-metrics-and-card052/); live [measurement article](http://gsv.local:5194/explorations-measuring-quality).

## Delayed022 readiness report

The September12 08:55runner readiness event arrived after022 had already
completed training and a342-check independent score audit. The bank contract,
calibration ownership and scorer questions were resolved during its original
admission; no new runner task or022GPU allocation is needed. Original event
and historical failed gate are preserved.

## Additional058 diagnostics on022

Applied unchanged058metrics to the original parent, matched ordinary
continuation, and shape-floor continuation. Same exposed1800query panel,
1799eligible references/query; exact ID/source joins to048. Three2Dheads,
not a controlled2D/3D comparison. Saved coordinates were checked against18
predetermined fresh CPUforward spots/head using the established tolerance.
No model refitting or new quality threshold.

The original targeted shape change was clear: excessive thinness58.46%→50.44%,
a13.72%relative reduction, below its25%target. B250was nearly unchanged, but
Continuity and sparseB2000guards already blocked promotion.

The new diagnostics explain another cost:

| Measure | Ordinary continuation | Shape floor | Difference and descriptive95%CI |
| --- | ---: | ---: | --- |
| Inverse-K R_NX AUC | .266689 | .260558 | −.006131 [−.008518,−.003611] |
| Trustworthiness K15 | .837262 | .827536 | −.009726 [−.013783,−.005783] |
| Continuity K15 | .851378 | .844676 | −.006702 [−.010137,−.003402] |

The rescore reproduces the original Continuity15 numbers. Trustworthiness
point estimates decrease at all six declared scales, with conditional paired
intervals below zero; these exploratory intervals are not a family-wise
confirmation claim. No exact distance ties occurred on this small panel.
Thinness improvement did not preserve the same neighborhood relationships.

CPUscoring12.50seconds; independent198-check audit11.10seconds. The audit
uses independently sorted rank intervals and all-K histograms with direct
partial-tie corrections, reproducing every per-query metric, source mean,
curve and paired interval. Full per-query data remain at
`gsv:/data/latent-basemap/sandbox/overseer-codex/card058-card022/per-query.npz`.
The archived paired-metrics file excludes the duplicated1536Dencoder array;
its reconstruction source and both hashes are recorded. No historical gate
changes or fresh-query claim. The live metric figure includes a300K2Dshape
experiment option, with matched2Dcontrols and no misleading3Dcontrol overlay.

## Card052: neither PCA-reference continuation promotes

All three matched60Kcontinuations from the same300K3Dparent completed and
validated. The repaired initial device-canary attempt remains preserved and
charged. GPU-stage occupancy3359.37seconds, below4500seconds; CPUscoring and
its1941-check independent audit completed separately.

| Metric | Ordinary continuation | Weak PCA reference | Strong PCA reference |
| --- | ---: | ---: | ---: |
| Disjoint-pair distance Spearman | .164931 | .154529 | .095767 |
| B250 | .733522 | .729248 | .725151 |
| Continuity | .878363 | .874547 | .858656 |
| Linearly reconstructed encoder variance | 1.7012% | 2.0108% | 2.2870% |

Neither treatment meets the required+.03pair-distance correlation gain.
Weak−ordinary correlation interval[−.049354,+.025843]includes zero; strong−ordinary
interval[−.134112,−.003954]is negative. These are paired97.5%intervals over900
disjoint node pairs, accounting for the two primary candidate contrasts but
conditional on the fixed panel, model and seed. Weak also fails sparse
aggregateB250; strong fails multiple recall, sparse and continuity guards.
No candidate selected and no threshold relaxed.

The increase in reconstructed variance is a different property from preserving
pairwise distance ordering. Stronger PCApull makes the former improve while
the latter worsens. It does not establish failure of all global regularization,
PCAuses, or the literature's original nonparametric methods. Do not expand this
coefficient sweep based only on the improved reconstruction score.

## Current execution

053started its GPUchain at00:44:21UTC, approximately10seconds after052completed.
Its20device correctness checks pass. Measured full4Mthroughput admission
subsequently passed all timing/memory checks, estimating2229.99seconds for
three complete arms plus reserve; production began at00:50:42UTC.054remains next. The extended deadline remainsSeptember13 23:50:55UTC.
057CPUrepair preparation continues independently; no057GPUrelease yet.
