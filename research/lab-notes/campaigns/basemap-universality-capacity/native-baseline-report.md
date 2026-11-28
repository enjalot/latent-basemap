# What does the nonparametric baseline cost to reuse?

Updated 2026-10-29T13:03:21.378863+00:00. [Campaign](README.md) · [Question report](report.md) · [Register](register.md) · [Resources](operations.md)

The two pinned UMAP layouts use the same A1M source support and qualified graph as the neural comparisons. Fitted query members keep fitted coordinates; unseen queries and clean1M references use a declared frozen 15-neighbor insertion recipe. Source search, source vectors, index state, layout, insertion and cold reconstruction are separate costs. The registered RAM-file execution revision serializes the complete index under an additional4GiB RAM reservation, measures its bytes and hash, and checks neighbor/similarity reload parity before closing it. Its serialization/reload timings measure RAM I/O, not disk or cold-service latency. A persisted warm service is not claimed.

| Space | Dev B15 % | Dev B250 % | Dev B2000 % | Source |
|---|---:|---:|---:|---|
| monet | 7.487 | 46.149 | 74.730 | [monet-A1M-s42-clean1M.json](/data2/latent-basemap-research/universality-capacity-20261028/native-scores/monet-A1M-s42-clean1M.json) (gsv) |
| openalex | 2.137 | 16.717 | 45.627 | [openalex-A1M-s42-clean1M.json](/data2/latent-basemap-research/universality-capacity-20261028/native-scores/openalex-A1M-s42-clean1M.json) (gsv) |

| Space | Layout fit / complete preparation (s) | Full search stage (s) | Index build (s) | Serialized index incl. vectors (GiB) | Reference insertion (s) | Evidence |
|---|---:|---:|---:|---:|---:|---|
| monet | 277.5 / 470.7 | 421.7 | 10.5 | 3.099 | 89.3 | [fit.json](/data/latent-basemap/sandbox/universality-capacity-20261028/native/monet-A1000000-s42/fit.json) (gsv); [search.json](/data2/latent-basemap-research/universality-capacity-20261028/data/monet/native-insertion-v1/search.json) (gsv); [projection.json](/data2/latent-basemap-research/universality-capacity-20261028/data/monet/native-insertion-v1/projection.json) (gsv) |
| openalex | 252.7 / 306.4 | 263.8 | 13.3 | 3.099 | 117.6 | [fit.json](/data/latent-basemap/sandbox/universality-capacity-20261028/native/openalex-A1000000-s42/fit.json) (gsv); [search.json](/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/native-insertion-v1/search.json) (gsv); [projection.json](/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/native-insertion-v1/projection.json) (gsv) |

The pinned local UMAP0.6.0 implementation uses Adam (learning rate1.0), a rank-local negative-selection policy and adaptive negative-force scaling with128 audit samples. The explicit scale is None, so the source-defined prior is(range/n)^0.75 and adaptation runs during the first half of optimization. Graph-neighbor exclusion is disabled. This is the exact bound implementation, not a claim about classic uniform-negative UMAP. [Verified constructor defaults and all-six-fit source identity](/data2/latent-basemap-research/universality-capacity-20261028/reports/native-layout-pinned-defaults-v1.json) (gsv).

Times above are wall times. Layout fitting and insertion run on CPU; the source-search stage reserves GPU and includes canonical source preparation and exact search witnesses. Measured CPU-core and GPU-stage charges are separate in the resource ledger. The full serialized index already includes source vectors: do not add their bytes again. Retained source-neighbor arrays and layout are additional artifacts. The native 200-epoch fit and neural successful-update schedule are different workloads. Their sampler ranges also differ: the native layout uses an absolute 100,000-record negative-selection range (10% of A1M), while the A1M neural fit uses 250,000 (25%). Thus this compares the declared reusable recipes; it does not isolate architecture under a matched optimization or sampling policy. All roles, conditional intervals, six budgets, zero fractions, tails, distance severity and inverse requirements are retained in the profile artifacts.

A reusable-path comparison separates free-coordinate fit quality from inductive placement. A poor insertion result does not show that the fitted layout itself lacks useful neighborhoods. Source-search recall and insertion controls must pass before interpreting utility.

## Paired recipe utility

These exploratory intervals compare each complete native recipe with the corresponding A1M neural map at its full650874-update horizon. The same clean1M reference truth and4096 development queries are paired. Conditional family intervals do not estimate fit/draw variability; work and sampler differences prevent a pure architecture interpretation. All other roles, six budgets, zero rates, inverse requirements, severity and map-neighbor agreement remain in the source.

| Space / neural width | Native minus neural B15 (pp) [95% CI] | B250 (pp) [95% CI] | B2000 (pp) [95% CI] |
|---|---|---|---|
| [monet / 1024](/data2/latent-basemap-research/universality-capacity-20261028/contrasts/native-minus-neural-monet-w1024-v1.json) | -1.270 [-1.678, -0.838] | -11.496 [-12.336, -10.610] | -7.542 [-8.273, -6.787] |
| [monet / 2048](/data2/latent-basemap-research/universality-capacity-20261028/contrasts/native-minus-neural-monet-w2048-v1.json) | -2.428 [-2.845, -1.999] | -13.836 [-14.720, -12.983] | -7.508 [-8.285, -6.748] |
| [openalex / 1024](/data2/latent-basemap-research/universality-capacity-20261028/contrasts/native-minus-neural-openalex-w1024-v1.json) | -0.119 [-0.330, +0.094] | -7.896 [-8.550, -7.261] | -11.844 [-12.632, -11.053] |
| [openalex / 2048](/data2/latent-basemap-research/universality-capacity-20261028/contrasts/native-minus-neural-openalex-w2048-v1.json) | -0.675 [-0.903, -0.444] | -9.785 [-10.479, -9.121] | -11.813 [-12.554, -11.067] |

## OpenAlex search reload failure

The first OpenAlex RAM-index search execution failed exact calibration neighbor/similarity parity after reload, before a usable search result or insertion. Its accuracy gate had passed; the failed attempt remains charged. The original bit-exact gate is unchanged. [Failed execution](/data2/latent-basemap-research/universality-capacity-20261028/jobs/15d-native-search-openalex-ram-v2/receipt.json) (gsv).

A separately registered bounded diagnostic rebuilds one index, records repeated calls on original and restored state, compares full serialized bytes and recomputes changed-query candidate unions in FP64. It uses only the original256 calibration queries. It cannot recover the retired failed-index bytes or certify future determinism. It does not itself authorize insertion. [Diagnostic registration](/data2/latent-basemap-research/universality-capacity-20261028/registrations/U1-native-reload-diagnostic-v1.json) (gsv).

Full serialization after reload is byte-identical: **True**. Original/restored bytes: 3,328,001,713/3,328,001,713. Across recorded searches, **2/256 queries** change a selected neighbor or reported similarity relative to the first original call. Candidate variation that leaves selected outputs unchanged is reported separately.

| Search versus first original | Changed selected-neighbor rows | Changed similarity rows | Changed sorted-candidate rows | Maximum ordered similarity difference |
|---|---:|---:|---:|---:|
| original_0 | 0 | 0 | 0 | 0 |
| original_1 | 1 | 1 | 22 | 0.00244832 |
| original_2 | 0 | 0 | 20 | 0 |
| original_3 | 0 | 0 | 22 | 0 |
| original_4 | 0 | 0 | 24 | 0 |
| original_after_reload | 1 | 1 | 26 | 0.00244832 |
| restored_0 | 0 | 0 | 22 | 0 |
| restored_1 | 1 | 1 | 23 | 0.00244832 |
| restored_2 | 2 | 2 | 28 | 0.003693879 |
| restored_3 | 0 | 0 | 27 | 0 |
| restored_4 | 1 | 1 | 18 | 0.00244832 |

Identical serialized bytes would support intact index state even if search outputs vary; unstable calls on the same index would locate the issue before serialization. Neither observation silently relaxes the failed parity gate. The retained FP64 candidate witnesses distinguish candidate misses from near-tied or arithmetic-sensitive ordering. [Complete diagnostic and arrays](/data2/latent-basemap-research/universality-capacity-20261028/reports/native-reload-diagnostic-openalex-v1.json) (gsv).
