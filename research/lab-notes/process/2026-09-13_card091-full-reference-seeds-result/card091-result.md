# Card091 — seed replication at full reference density

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card091-full/`; [measurement article](http://gsv.local:5194/explorations-measuring-quality).

All four fixed-parent Card090 heads were projected over 103,816,750 rows, irrespective of their development gates. Scoring and the independent 11,290-check audit passed. This descriptive experiment has no promotion gate and does not establish a full-density benefit from uniform-negative continuation.

## Primary full-reference result

Recall is the fraction of 15 encoder neighbors recovered among the nearest 250 map points. The 900 previously exposed queries are excluded from all reference tiers, leaving 103,815,850 full-reference points. Each seed contrast is paired within queries, source-balanced, with 2,000 source-stratified bootstrap samples and an unadjusted 95% interval.

| Continuation seed | Ranked B250 | Uniform B250 | Uniform minus ranked | Query CI95 |
| --- | ---: | ---: | ---: | --- |
| 43 | 0.082889 | 0.078370 | -0.004519 | [-0.010596, +0.001483] |
| 44 | 0.083111 | 0.079630 | -0.003481 | [-0.009481, +0.002741] |

Both point differences favor ranked at this budget, but both intervals include zero. This is neither a superiority nor an equivalence result. Their observed mean difference is −.004; averaging two seeds does not produce a training-population confidence interval. Historical Card078 seed42 remains separately labeled context.

## Reference density and inspection work

| Reference count | Ranked43 B250 | Uniform43 B250 | Ranked44 B250 | Uniform44 B250 |
| --- | ---: | ---: | ---: | ---: |
| 250000 | 0.761704 | 0.762741 | 0.760815 | 0.763185 |
| 1000000 | 0.636444 | 0.637111 | 0.636148 | 0.636444 |
| 4000000 | 0.415778 | 0.416519 | 0.420148 | 0.413852 |
| 16000000 | 0.222889 | 0.225704 | 0.223852 | 0.223630 |
| 103815850 | 0.082889 | 0.078370 | 0.083111 | 0.079630 |

At full density, increasing inspection to 0.1% of the corpus means 103,816 candidates. Recall is .849111/.850000 for ranked/uniform seed43 and .846000/.850815 for seed44. Both paired difference intervals still cross zero. An approximately 85% recovery rate at this much larger budget does not imply practical tight-neighbor browsing. Encoder truth is recomputed independently per reference tier, so density curves combine reference competition with changes in the target neighbors.

The small-panel Card090 AUC gains and the present tight-budget results answer different questions. The comparison covers two continuation seeds from one fixed trained parent, not independent initialization, fresh queries or a new corpus. Encoder truth remains the retained audited FP32 search, not a new exhaustive FP64 search. All-inactive output counts are 0/12/81/1 for ranked43/uniform43/ranked44/uniform44; those counts diagnose one mechanism and are not band-prevalence estimates.

## Execution and audit limits

The first measured projection admission failed before full outputs; a prospective correction aligned preflight with the production reader, retained six original timing locations and added six fixed locations. A separate unloaded-service pre-device stop was repaired without changing quality rules. Twelve fresh windows then admitted the entire four-head projection. All attempts, the phase profiler and controller overhead remain charged: cumulative GPU-stage occupancy 1,658.547597 seconds. This includes I/O/setup and is not GPU compute time. The final projection controller took 1,595.292409 seconds.

CPU scorer and auditor stages took 369.701499 and 63.223058 seconds within the original single 1,200-second CPU clock, which also covers preparation, input hashing and controller work. CPU accounting is separate from GPU-stage occupancy.

The independent audit checks all persisted summary arithmetic, per-source/tie/random/radius handling and both prescribed bootstrap streams. It recomputes exhaustive low-dimensional rankings for three predetermined queries per head at all five reference tiers, checks activation histograms/zero IDs, and compares original Card090 CPU FP64 forward coordinates at 25 fixed rows per head. It reuses the existing encoder-truth audit. It does not independently repeat all 900 low-dimensional rankings or every full-corpus neural forward.

No public map replacement follows. Root closeout is canonical; the immutable producer score retains its original audit-pending status string.
