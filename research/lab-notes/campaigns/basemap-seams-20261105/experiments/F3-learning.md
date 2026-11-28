# F3: operator advantage depends on decoder allocation

Complete two-source interpretation, 2026-11-06T02:48:08.640727+00:00.

**Widening the MLP closes much of the earlier operator lead on both sources. A narrow-decoder operator advantage remains.** The mixer-by-width interaction is negative at both reference populations on both sources. This supports decoder allocation as part of the explanation, while preserving an operator parameter-efficiency question. The wide comparisons do not establish equivalence, and the experiment does not reject either family.

[Registration](../registrations/F3-v1.json) · [Complete profile and original screens](/data2/latent-basemap-research/seams-20261105/factorial/complete-summary/result.json) · [Figure](../figures/f3-mixer-decoder-factorial.png) · [SVG](../figures/f3-mixer-decoder-factorial.svg).

## What we tested

The predecessor matched total head parameters by giving the O6 operator a wider decoder than the M256 MLP. F3 fills the missing mixer × decoder-width cells (128 and 765), using the same frozen 650,874-update trunk, 2M training support, 3D output and complete 59,626-update head horizon. Four fits are inherited and four are new. All eight cells and matched 2M/4M analyses are complete. Same width does not mean same parameters, computation or optimization behavior. This is a head-allocation experiment, not an end-to-end capacity sweep or a 2D test.

The primary population is the previously exposed 4,096 development query families. All profiles retain those queries, the three exposed fitted panels (512 each), and 1,024 calibration queries. Protected confirmation and sealed reserves remain closed. Intervals below use 65,536 paired family draws: pointwise 95% intervals conditional on these fits and supports, without training-seed or simultaneous-coverage guarantees. The 2M support claim refers to trunk/head training: MONET inherits a separately fitted 6M PCA, with an 8M known PCA/trunk-support union. Upstream encoder exposure is unknown. The fitted_B/C panels are unseen by this A-trained trunk/head despite their legacy panel names.

## What changed

B15 is the fraction of the 15 source neighbors recovered within the first 15 map candidates. Differences are percentage points; bracketed values are paired 95% intervals.

| Source | References | O6 − M256, width 128 | O6 − M256, width 765 | Wide − narrow M256 | Wide − narrow O6 | Mixer × width |
| --- | --- | --- | --- | --- | --- | --- |
| openalex | 2M | +0.4020 [+0.2523, +0.5534] | -0.0065 [-0.1579, +0.1432] | +0.3743 [+0.2246, +0.5241] | -0.0342 [-0.1839, +0.1172] | -0.4085 [-0.6217, -0.1953] |
| openalex | 4M | +0.1937 [+0.0732, +0.3141] | +0.0114 [-0.1204, +0.1449] | +0.2132 [+0.0911, +0.3353] | +0.0309 [-0.0944, +0.1562] | -0.1823 [-0.3564, -0.0081] |
| monet | 2M | +0.6055 [+0.3825, +0.8301] | +0.2441 [+0.0098, +0.4801] | +0.7503 [+0.5127, +0.9880] | +0.3890 [+0.1497, +0.6283] | -0.3613 [-0.6901, -0.0326] |
| monet | 4M | +0.5420 [+0.3499, +0.7357] | +0.0732 [-0.1302, +0.2751] | +0.6836 [+0.4883, +0.8789] | +0.2148 [+0.0081, +0.4183] | -0.4687 [-0.7520, -0.1904] |

OpenAlex differs from MONET in one useful way: widening O6 has no resolved B15 effect, while widening M256 does. OpenAlex broad-budget effects are larger than its B15 effects: at 2M, widening M256 gains 2.4072 pp [2.0866, 2.7311] at B250 and 1.7415 pp [1.4632, 2.0215] at B2000. Narrow O6 exceeds narrow M256 by 1.9368 pp [1.6162, 2.2575] at B250; the wide same-width B250 comparison is unresolved. This is consistent with the allocation result beyond the single tight budget.

## Absolute utility and tails

All cells lose fixed-budget recovery as references grow from 2M to 4M. The target sets also change, so these density contrasts do not isolate competition as the fixed-target D1 comparison does. The 1% budget doubles from 20,000 to 40,000 candidates. Coverage is 1 for these global profiles; poor recovery cannot be attributed to a serving eligibility restriction.

| Source | Cell | References | B15 % | B250 % | B2000 % | 1% recall % | Zero B15 % | Inverse 90% median / p95 | Source excess |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| openalex | M256-w128 | 2M | 2.077 | 19.067 | 51.759 | 74.495 | 77.881 | 51,094 / 898,753 | 0.2100 |
| openalex | M256-w128 | 4M | 1.388 | 13.003 | 42.876 | 76.276 | 84.546 | 63,628 / 1,753,496 | 0.2302 |
| openalex | M256-w765 | 2M | 2.451 | 21.475 | 53.501 | 74.852 | 75.073 | 41,968 / 1,040,633 | 0.2045 |
| openalex | M256-w765 | 4M | 1.602 | 15.034 | 45.488 | 76.683 | 82.300 | 55,287 / 2,057,054 | 0.2236 |
| openalex | O6-w128 | 2M | 2.479 | 21.004 | 53.094 | 74.473 | 74.585 | 46,656 / 909,385 | 0.2063 |
| openalex | O6-w128 | 4M | 1.582 | 14.854 | 44.854 | 76.198 | 82.568 | 60,568 / 1,756,619 | 0.2262 |
| openalex | O6-w765 | 2M | 2.445 | 21.379 | 53.584 | 75.146 | 75.220 | 42,054 / 959,055 | 0.2035 |
| openalex | O6-w765 | 4M | 1.613 | 15.133 | 45.382 | 76.908 | 83.130 | 53,939 / 1,852,549 | 0.2237 |
| monet | M256-w128 | 2M | 6.312 | 45.838 | 79.894 | 89.637 | 53.687 | 1,114 / 663,344 | 0.1943 |
| monet | M256-w128 | 4M | 4.006 | 33.862 | 73.451 | 89.823 | 63.940 | 1,958 / 1,331,828 | 0.2079 |
| monet | M256-w765 | 2M | 7.062 | 47.907 | 80.317 | 89.759 | 50.537 | 1,070 / 719,996 | 0.1873 |
| monet | M256-w765 | 4M | 4.689 | 36.214 | 74.098 | 89.940 | 60.425 | 1,841 / 1,393,249 | 0.2010 |
| monet | O6-w128 | 2M | 6.917 | 48.092 | 80.207 | 89.722 | 50.708 | 1,034 / 689,852 | 0.1864 |
| monet | O6-w128 | 4M | 4.548 | 36.183 | 74.315 | 89.919 | 61.377 | 1,804 / 1,330,297 | 0.1997 |
| monet | O6-w765 | 2M | 7.306 | 48.314 | 80.355 | 89.784 | 49.756 | 1,040 / 723,721 | 0.1838 |
| monet | O6-w765 | 4M | 4.762 | 36.530 | 74.536 | 90.007 | 60.498 | 1,773 / 1,348,612 | 0.1967 |

Inverse 90% is the candidate budget needed to recover at least 90% of source-neighbor mass. Source excess is in canonical cosine-distance units. The full artifact retains all six budgets, all five role panels, inverse-target distributions, undefined/unreachable fractions and density contrasts. Wider M256 improves averages while its inverse-90 p95 is descriptively worse on both sources at both populations. That tail observation has no paired tail-effect interval and is not a demonstrated harm claim. Absolute tight recovery and high zero-recovery fractions remain substantial limitations.

## Original decision screens, kept separate

The registered 2M benefit screen requires O6 − M256 B15 at least +0.5 pp with a positive lower bound. The utility guard separately requires B250/B2000 lower bounds above −1 pp and a zero-B15 upper bound below +1 pp. No new gates are applied to width effects, interactions or 4M results.

| Source | Width | Benefit screen | Utility guard | Unmet components |
| --- | --- | --- | --- | --- |
| monet | w128 | True | True | None |
| monet | w765 | False | True | B15_point_at_least_half_pp |
| openalex | w128 | False | True | B15_point_at_least_half_pp |
| openalex | w765 | False | False | B15_lower_above_zero, B15_point_at_least_half_pp, zero_B15_upper_below_plus_one_pp |

Only MONET at width 128 passes the registered benefit screen. OpenAlex width 128 has a resolved positive effect smaller than the point-effect requirement. OpenAlex width 765 fails the zero-recovery preservation guard because its interval is wide: +0.1465 pp [−1.2695, +1.5625]. This is unproven preservation, not demonstrated harm greater than the margin. A failed registered benefit screen does not erase a mechanism finding or reject an architecture family. Promotion is not assessed.

## Capacity, computation and inherited work

| Cell | Trainable head parameters |
| --- | --- |
| M256-w128 | 1,076,563 |
| M256-w765 | 1,466,407 |
| O6-w128 | 686,675 |
| O6-w765 | 1,076,519 |

Wide M256 spends about 36% more head parameters than wide O6. Thus the allocation explanation leaves a parameter-efficiency tradeoff open. The saved final-stage training times range from about 18–32 ms/update for M256 and 37–45 ms/update for O6 across these runs; MONET wide M256’s final stage has only 81 updates after a native continuation, so that number is not a matched speed benchmark. Device timing, stage length and system load differ. The complete fit records retain phase timing and update counts.

The new single-head 4M projection times are 3.82 s (OpenAlex M256 wide), 4.21 s (OpenAlex O6 narrow), 6.16 s (MONET M256 wide), and 6.21 s (MONET O6 narrow), using canonical 4,096-padded batches with the shared trunk and CPU output transfer. These bulk timings are not batch-one latency. The inherited projection timed L0/O6/M256 together and cannot supply an individual-head speed comparison.

At complete-summary creation the settled new F3 tasks cost 2.2535 GPU-stage h and 2.9693 CPU-core h. Later summary/review work is charged separately in the live ledger. Inherited diagonal production is recorded separately, not zero or charged again. The MONET wide MLP’s 81-update native continuation completes the original horizon; the interrupted receipt and its cost remain visible.

## Interpretation and next discriminator

**Implementation validity:** all registered horizons and analyses complete; inherited/new identities and continuations are bound. **Mechanism:** a decoder-allocation interaction is resolved on both sources, with a remaining narrow-width operator advantage. Same-width parameter and optimization differences prevent a pure operator-mechanism claim. **Application utility:** broad retrieval can improve, but tight recovery, zero-recovery and inverse tails limit the tested global 3D maps. Semantic overview usefulness is not measured here. **Promotion:** exploratory only; no confirmation, seed robustness or whole-corpus guarantee.

The next useful question is whether persistent local detail depends on chart specialization or can be retained by one shared function. F4 tests that with matched sampled training events, 2D/3D and local/global evaluation. It does not establish genuine sharing across learned scales. A future operator investment should compare a small compute/parameter frontier rather than repeat only the predecessor’s unequal-width diagonal. No unchanged tuning sweep is warranted by this result.
