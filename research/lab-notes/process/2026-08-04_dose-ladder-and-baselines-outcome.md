# Dose ladder and baselines campaign outcome

**Date:** 2026-08-04

**Campaign:** `basemap-100m/campaign-2026-08-03-dose-ladder-and-baselines.md`

**Machine:** GSV, one RTX 5090

**Rounds:** R0180–R0184

## Executive verdict

The campaign completed every unconditional track and the optional 8M midpoint.
The main result is negative but useful: increasing the prompted-English 8M
training horizon from 500,000 to 1,000,000 to 2,026,478 updates does not
qualify the map. At the midpoint and matched-dose endpoint, only one of six
matched-2M retention cells clears the registered `0.97×` floor; native density
and native k256 fidelity also remain below their absolute floors. More training
helps several metrics, but it is not a sufficient rescue.

This is **not yet a pure N-scaling verdict**. The accepted 2M reference contains
FineWeb only, while the 8M population mixes FineWeb, RedPajama, and Pile. R0180
validly closes the edge-exposure confound for the registered 8M mixture, but the
2M→8M contrast changes both N and corpus composition. The next scale campaign
should isolate N with a composition-controlled nested ladder before testing a
wider model.

The baseline tracks also closed cleanly: the one bounded GrEASE/NUMAP rescue
still failed pointwise reload stability and should stop; the accepted aUMAP
comparison table is now available; and the prompted/raw universality packet
shows a consistently negative TwoNN–FFR association without supporting a
causal prompt claim. Track W never activated because R0180 failed its quality
selector.

## Reviewed round ledger

| round | campaign track | reviewed outcome | GPU h | surviving release |
| --- | --- | --- | ---: | --- |
| R0180 | T1 matched-dose 8M | accepted negative; map did not qualify | 5.19759270 | none |
| R0181 | U1 bounded GrEASE retry | accepted terminal failure; reload guard `0.00118351 > 1e-4` | 0.05572054 | terminal branch for R0183 only |
| R0182 | V universality packet | accepted CPU synthesis | 0 | `jina-prompted-raw-universality-readout-v1` |
| R0183 | U2 projection baseline table | accepted CPU synthesis | 0 | `jina-heldout-projection-method-table-v1` |
| R0184 | T2 1M midpoint | accepted diagnostic readout; quality still negative | 2.55796863 | `jina-document-english-8m-prompted-dose-midpoint-readout-v1` |
| **total** |  |  | **7.81128187** |  |

Primary handoffs:

- `basemap-100m/result-0180-2026-08-03.md` and
  `basemap-100m/review-0180-2026-08-03.md`
- `basemap-100m/result-0181-2026-08-03.md` and
  `basemap-100m/review-0181-2026-08-03.md`
- `basemap-100m/result-0182-2026-08-03.md` and the accepted R0182 reviews
- `basemap-100m/result-0183-2026-08-03.md` and
  `basemap-100m/review-0183-2026-08-03.md`
- `basemap-100m/result-0184-2026-08-04.md` and
  `basemap-100m/review-0184-2026-08-04.md`

## The authenticated 8M dose curve

Consumed dose uses exactly 409 positive rows per successful update and
`603,086,368` directed graph edges. The producer can run one prefetch batch
ahead; the scientific dose below counts consumed rows, not unused prefetched
draws.

### Native 8M panel

| endpoint | updates | draws/edge | density-v2 | FFR | k256 fidelity | k1024 fidelity | projection FFR | recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0171 | 500,000 | 0.3390890772 | 0.0900 | 0.6078 | 0.9220839 | 0.9271 | 0.5297 | 0.00245 |
| R0184 | 1,000,000 | 0.6781781544 | 0.1191 | 0.6237 | 0.9129919 | 0.9470 | 0.5600 | 0.00240 |
| R0180 | 2,026,478 | 1.3743131100 | 0.0853 | 0.6296 | 0.9202172 | 0.9480 | 0.5431 | 0.00220 |

Absolute floors are density `0.1913436`, FFR `0.5945037`, k256 fidelity
`0.9547219`, and k1024 fidelity `0.8637974`. FFR and k1024 pass at all three
endpoints; density and k256 fail at all three. Density and projection FFR peak
at the midpoint rather than improving monotonically.

### Fixed matched-2M panel

| endpoint | updates | draws/edge | density-v2 | FFR | k256 fidelity | k1024 fidelity | projection FFR | recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0171 | 500,000 | 0.3390890772 | 0.2010 | 0.5312 | 0.9533 | 0.7424 | 0.4760 | 0.00830 |
| R0184 | 1,000,000 | 0.6781781544 | 0.2140 | 0.5507 | 0.9621 | 0.7669 | 0.5133 | 0.00975 |
| R0180 | 2,026,478 | 1.3743131100 | 0.2093 | 0.5560 | 0.9660 | 0.7932 | 0.5235 | 0.00955 |

FFR, k256, k1024, and projection FFR improve with the longer horizon, but only
k256 clears `0.97×` of its seed-42 reference at 1M and 2.026M. Density and
recall peak at 1M, and five of six retention cells still fail at the longest
horizon. The defensible conclusion is that edge-exposure shortage was real but
was not the main cause of the 8M quality loss.

## Two estimand caveats

### 1. Population composition changes with N

R0113's 2M accepted family retains `1,993,761` representatives from the first
2M FineWeb rows. The R0165 8M frozen-prefix mapping is strictly ordered over
these canonical source ranges:

| corpus | canonical range in the 8M source | retained rows | share |
| --- | --- | ---: | ---: |
| FineWeb | `[0, 2,890,362)` | 2,876,432 | 36.1705% |
| RedPajama | `[2,890,362, 5,727,340)` | 2,810,627 | 35.3430% |
| Pile | `[5,727,340, 8,000,000)` | 2,265,360 | 28.4864% |
| **total** |  | **7,952,419** | **100%** |

Thus R0180 answers whether the current mixed-English 8M construction qualifies
at matched dose. It does not identify whether the loss came from N, the added
corpora, their interaction, or a mixture-sensitive graph/metric effect. The
campaign's original phrase "honest N-scaling negative" is too strong and is
withdrawn in favor of "matched-dose 8M mixed-population negative."

### 2. Each horizon stretches the cosine schedule

R0171, R0184, and R0180 each use `cosine-v3-positive-budget`, but each anneals
from the same peak to approximately zero over its own 500k, 1M, or 2.026M
horizon. The 500k state inside the 1M run is therefore not the R0171 endpoint;
its learning rate is still about half the peak. The curve measures a practical
**training-budget plus matched cosine-schedule** treatment, not successive
checkpoints along one fixed optimizer trajectory.

That does not invalidate the preregistered curve, but publication language
must retain the distinction. A future pure trajectory experiment should train
once at the longest frozen horizon and evaluate preregistered intermediate
checkpoints, or freeze one longest-horizon schedule across separately stopped
cells.

## Baseline and universality outcomes

- R0181 used its one allowed attempt and failed the smaller-batch checkpoint
  reload guard despite exact full-batch reload. Do not iterate further on this
  GrEASE dependency in the current program.
- R0183's accepted table reports corrected-parametric versus aUMAP FFR/R@10:
  `0.42020/0.04984` vs `0.32341/0.04063` at 200k, and
  `0.57850/0.01314` vs `0.53973/0.03168` at 2M. At 500k only aUMAP is measured
  (`0.40676/0.03620`). These are descriptive, not a method-winner test.
- R0182 reports negative TwoNN–FFR association for every included prompted and
  raw map. Pooled rho is `-0.58672` prompted and `-0.44407` raw. The direction
  is substrate-consistent, but the difference is not causal because the map
  families are not matched.

## Recommended next campaign

### P0: composition-controlled nested size ladder

Use the already embedded R0165 population; no re-embedding is needed. Within
each corpus, rank retained canonical rows by one frozen content/ID hash, select
nested quarter and half strata, then emit selected rows in the existing
canonical order so the full endpoint remains byte-identical to R0180:

| rung | FineWeb | RedPajama | Pile | total |
| --- | ---: | ---: | ---: | ---: |
| quarter | 719,108 | 702,656 | 566,340 | 1,988,104 |
| half | 1,438,216 | 1,405,313 | 1,132,680 | 3,976,209 |
| full | 2,876,432 | 2,810,627 | 2,265,360 | 7,952,419 |

Freeze h2048, seed 42, prompt/precision/sampler/graph semantics, and target
`1.3743131` consumed positive draws per directed edge. Build new quarter/half
graphs and derive each successful-update horizon from its sealed edge count;
reuse R0180 as the full endpoint. Use one fixed, disjoint per-corpus query pack
and one common mixed evaluation core across all rungs so composition does not
silently re-enter through evaluation. Expected new GPU work is roughly
4–4.5 hours for two graphs, two trains, and panels at the measured
`109–110 updates/s`; calibrate the issued bound from exact graph edge counts.

This ladder simultaneously provides a near-fixed-N mixed control against the
FineWeb-only 2M family and a principled near-doubling scale trajectory. Reserve
seed 43 for a boundary or discordant outcome rather than running it by default.

### P1: capacity only after the controlled ladder

Do not jump reflexively to h4096. R0024's 30M MiniLM width diagnostic found
h2048 FFR `0.4664` versus h4096 `0.4673`, with worse h4096 k1024 purity and
roughly 37 updates/s; the h4096 train took 13,505 seconds. That review was
partial and the substrate differs, so it cannot settle Jina capacity, but it
makes a costly width-first rescue low priority. If the composition-controlled
ladder still shows a clear size-linked loss, preregister one targeted h4096
sibling at the smallest rung where deterioration appears, not a full width
ladder.

### P1: two small receipt correctness fixes

Fold these into the next model-producing release; do not create governance-only
rounds for them:

1. Persist literal `requested_positive_draws_per_edge`,
   `consumed_positive_draws`, and `consumed_positive_draws_per_edge` fields in
   the immutable train receipt. R0184's accepted review reconstructs the
   correct `0.6781781544098838` value, but the receipt itself does not contain
   the explicit requested/consumed dose fields required by its round.
2. Make evaluation require a nonempty exact set of `train_checks`. The current
   inherited check uses `all(...values())`, so an empty dictionary would pass
   vacuously. R0184 is unaffected because it has five named true checks.

## Campaign boundary

No further experiment is authorized by this completed campaign. The GPU is
idle because all eligible branches are exhausted, not because a result or
review is waiting. A new owner-issued campaign should decide whether to run the
composition-controlled ladder above.
