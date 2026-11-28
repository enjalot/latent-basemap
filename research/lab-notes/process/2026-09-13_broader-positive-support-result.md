# Broader positive support: Card088 closeout

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card088-scoring/`; `gsv:/data/latent-basemap/sandbox/card088-exposure-train/`; [audited report and receipts](2026-09-13_broader-positive-support-result/).


**Audited result, September 13, 2026.** Splitting positive-pair exposure equally between the original 15 neighbors and 45 additional nearest eligible neighbors did not establish the registered multiscale neighborhood improvement. Mixture minus the matched original15 control had inverse-k R_NX AUC difference **−0.0007985**, paired 95% interval **[−0.0026608, +0.0011599]**. Both primary requirements failed (gain at least +0.005 and positive interval); all 39 retention guards passed. No thresholds changed.

| Measure | Original15 control | Half original15 / half extra45 |
| --- | ---: | ---: |
| R_NX AUC | 0.291403 | 0.290605 |
| Equal-nine-source B250 recall | 0.774596 | 0.775350 |
| Equal-nine-source B2000 recall | 0.868700 | 0.870447 |
| Encoder/map radius Spearman | 0.642443 | 0.659358 |
| Continuity k15 | 0.873713 | 0.874358 |

There is a useful secondary scale signal: radius agreement rose **+0.016915**, paired interval **[+0.012662, +0.021373]**. B2000 rose +0.001747, with interval [+0.000354, +0.003164]. These descriptive secondary intervals were not adjusted for multiple comparisons and cannot rescue the failed primary. They suggest broader attraction can change local scale fidelity without establishing better multiscale neighborhood preservation in this pilot.

Both arms continued the same original023 half-scale 3D head for 60,000 successful updates at constant 1e-4 on the same 2M support. Both used weighted replacement sampling over the same 60-column endpoint arrays and common 30M logical draw epochs, binary labels, and the same negative recipe. Original15 endpoints were preserved; the extra45 search excluded those original endpoints and self before selecting nearest eligible points. Thus the treatment is not a substitution of a globally recomputed k60 graph. Integer weights were 6/0 versus 3/1. The actual successful extra45 fraction was 0.499950751, versus exactly zero in the control. There were 60,022 / 60,021 attempts and 22 / 21 AMP skips; no nonfinite loss or model-gradient skips. Earlier failed attempts and the observer repair remain preserved.

The original15 replacement control versus historical075 permutation finish had AUC difference −0.000088, interval [−0.001885, +0.001671]. This external comparison does not establish equivalence.

The independent numerical audit passed 1,959 checks: all 1,800 co-ranking AUCs and tie-aware trustworthiness/continuity, primary paired bootstrap, source/decile summaries, gates, direct full-250K distances for 18 queries per head at six budgets, and historical coordinate identity. It did not repeat training/neural inference or independently reproduce the secondary local confidence intervals.

This is a single-initialization continuation screen on 10,660 exposed development queries, 250K references and an 1,800-query geometry panel. It does not establish fresh-training or full-corpus superiority, semantic relevance, or a cause of visible bands. No public default is replaced.

Charged GPU occupancy was 4,444.791 seconds, including failed attempts, graph work and the separately recorded 50-second conservative startup reconciliation. The current authorized total cap was 5,400 seconds; the ledger's historical batch_cap_s field remains 4,800 and is not the amended release ceiling. CPU score/audit wall time was 195.789 seconds, recorded separately. Card089 is training the reciprocity comparison; Card090 is conditionally queued to test the existing negative-policy gain under two additional continuation seeds.

## 20:29 UTC — next admitted work

Card089 passed fresh device/history/constructor controls and both full-support preflights. Root independently verified receipt hashes, mtimes, actual 500/3500 update counts and settled accounting: 414.347 seconds prep plus 1288.453 / 1280.553 estimates = 2983.353 seconds of 3600. Each cumulative arm stays below 1600. Reciprocal arm is training, with a 20K checkpoint; this is execution evidence, not quality.

Card090 remains conditionally queued behind089, release c9433ee3 / runtime f91697b5. Runner read-only integration review passed16 checks, including all54 conjunctive seed gates, historical checkpoint bindings and one shared1800-second CPU deadline. Actual device/history/preflight admission remains required. No duplicate GPU launches or changes to frozen runtimes.

## 20:33 UTC — article updated and route verified

[Measurement article](http://gsv.local:5194/explorations-measuring-quality) now explains the failed primary and secondary scale finding, with the unadjusted secondary-interval caveat. Browser navigation and reload retain the exact article URL; no page errors. Existing182 claim checks and13-file content validation passed. Article commit496c577 in `gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/`. No public map default changed.

## 20:32 UTC — live checkpoint review and timestamp correction

Canonical CPU validation of the new089 reciprocal20K checkpoint passes:20,007attempts,20,000successful updates,7AMP skips, exact slot/tail arithmetic and full resume payload. Recorded successful reciprocal fraction0.4925283, consistent with the planned weighting exposure; no model forward or independent replay. This confirms mechanism execution, not quality. Watcher reports96%GPU utilization, bothleases owned and current progress;090 launch timer remains active. Delayed20:15start notice is already covered by the full admission review.

Timestamp correction: the preceding article-verification entry was labeled20:33 while written before20:31; its machine timestamp in card088-article-review.json is authoritative. No measurement or result changes.

## 20:33 UTC — final independent claims review accepted

Runner read-only closeout review19/19PASS; root verified every listed current provenance hash. No material discrepancy: primary fails,39 retention guards pass, secondary radius/B2000 intervals remain unadjusted and cannot rescue the primary. Actual attempted/successful exposure, two model identities, numerical audit linkage and all54 unique ledger transactions agree;50 seconds startup charged exactly once. No scoring, bootstrap, model-forward or checkpoint-validation rerun. The20:19CPU completion notice is now fully resolved by the existing closeout and this review.089 remains active and090 queued.
