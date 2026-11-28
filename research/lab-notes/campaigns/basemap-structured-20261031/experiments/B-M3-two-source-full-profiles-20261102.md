# M3: full-reference geometry differs by source and inspection budget

**2026-11-02 08:02 EST. All 24 original profiles complete; paired intervals, remaining application measurements and full independent completion review are pending.**

The six trained candidates are fixed 768D-to-3D coordinate functions: six-step operator O6, two-block attention A2 and residual MLP M256 on OpenAlex and MONET. All reached 59,626 successful updates on the original 1M support. The comparison also retains inherited F0 as context, with 4M support and a longer training horizon. Its lead cannot identify an architecture effect.

Each source has four maps × primary 4,096 development queries against clean 1M references, fitted 512 queries against training 1M, and unseen 512 queries against training 1M. The latter are the first 512 development rows and are not an independent replication. Original ordered-FP64 source distances, full fractional ties and family/self exclusions remain unchanged. All 45 metrics, nine quantiles and 27 fixed cohorts are retained in the bound summaries; [the CSV](../figures/m3-full-profile-summaries-20261102.csv) copies the all-query summaries for all 24 profiles without rescoring.

## OpenAlex: primary development population

Recall and zero-recovery entries are percentages. Inverse budgets count inspected references needed for 50% source-neighbor recovery. These are descriptive point estimates; intervals are still being computed.

| Map | B15 | B100 | B250 | B1000 | B2000 | B10000 | Zero B15 | Median inverse50% | p95 inverse50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O6 | 3.337% | 15.124% | 27.023% | 49.224% | 58.535% | 73.081% | 67.871% | 1,032 | 111,575 |
| A2 | 3.353% | 14.961% | 26.763% | 48.760% | 58.314% | 72.760% | 68.311% | 1,103 | 100,830 |
| M256 | 3.330% | 14.803% | 26.418% | 48.115% | 57.695% | 72.829% | 68.164% | 1,138 | 117,070 |
| F0 (4M context) | 4.757% | 20.148% | 33.643% | 54.728% | 62.424% | 74.492% | 60.059% | 672 | 92,830 |

## MONET: primary development population

Recall and zero-recovery entries are percentages. Inverse budgets count inspected references needed for 50% source-neighbor recovery. These are descriptive point estimates; intervals are still being computed.

| Map | B15 | B100 | B250 | B1000 | B2000 | B10000 | Zero B15 | Median inverse50% | p95 inverse50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O6 | 9.604% | 37.158% | 56.258% | 77.842% | 83.114% | 88.156% | 41.846% | 195 | 67,184 |
| A2 | 9.409% | 35.900% | 54.456% | 76.411% | 82.215% | 88.091% | 43.213% | 214 | 69,111 |
| M256 | 8.639% | 33.854% | 52.383% | 76.175% | 82.493% | 88.516% | 45.361% | 237 | 54,403 |
| F0 (4M context) | 12.054% | 44.033% | 63.594% | 82.046% | 85.858% | 89.998% | 33.862% | 138 | 28,670 |

On OpenAlex, B15 is nearly tied among the three fresh candidates: O6 minus M256 is +0.00651 percentage points and O6 minus A2 is −0.01628 points. O6 has higher point recovery at the five larger budgets than both controls. Its median inverse50% budget is lower than both, while its p95 and mean inverse budget are worse than A2. These observations do not yet establish paired differences or a benefit gate.

On MONET, O6 minus M256 is +0.96517 B15 percentage points; O6 minus A2 is +0.19531 points. O6 has fewer zero-recovery queries than both controls and a smaller median inverse50% budget. M256 instead has higher B10000 recovery and a smaller mean/p95 inverse50% budget. The larger typical-query gain does not imply a better difficult-query tail. F0 leads all six recall means on both sources, subject to its greater fitting information and training work.

## Fitted and unseen queries against the same training reference population

These are two separate 512-query panels, not paired samples or causal estimates of overfitting. Values are descriptive recall percentages; all other saved metrics and cohorts remain available.

| Source | Map | Fitted B15 | Unseen B15 | Fitted B250 | Unseen B250 | Fitted B2000 | Unseen B2000 |
|---|---|---:|---:|---:|---:|---:|---:|
| openalex | O6 | 3.984% | 3.490% | 30.143% | 27.122% | 63.763% | 58.099% |
| openalex | A2 | 3.945% | 3.359% | 30.391% | 27.760% | 63.411% | 59.922% |
| openalex | M256 | 3.190% | 3.555% | 28.789% | 27.695% | 64.440% | 59.583% |
| openalex | F0 (context) | 5.286% | 5.013% | 37.812% | 34.206% | 68.333% | 63.932% |
| monet | O6 | 10.547% | 9.427% | 59.167% | 55.677% | 85.156% | 84.714% |
| monet | A2 | 10.260% | 9.062% | 57.096% | 53.346% | 84.714% | 82.630% |
| monet | M256 | 9.062% | 8.828% | 56.198% | 52.878% | 86.159% | 83.711% |
| monet | F0 (context) | 12.396% | 11.576% | 66.784% | 63.516% | 88.177% | 87.565% |

## What changed, what remains uncertain, and the next discriminator

The useful result so far is a source- and budget-dependent operating profile. Active internal dynamics and complete positive-graph exposure coexist with almost no tight-budget separation on OpenAlex and a larger operator–MLP separation on MONET. They do not by themselves explain the difference. Changes in trained forcing, final state, decoder and realized architecture-conditioned events remain intertwined; shared initialization and policy do not mean identical realized events.

Implementation validity has separate passed fit/exposure/mechanism/GPU-serving/auxiliary evidence. These new profiles have authenticated completed producer receipts and unchanged scientific definitions; their full independent result review is underway. Mechanism evidence does not identify why one source benefits more. Application utility still needs the original 65,536 shared-family resamples per source, actual CPU placement, full-boundary search/payload and collision evidence. Promotion is unassessed. No protected confirmation or sealed reserve was opened.

The next observation is already admitted: paired pointwise 95% intervals for each original O6–control contrast, all 45 means and nine quantiles. M3 has no simultaneous or multiplicity-adjusted 95% guarantee. The +0.5-point B15 gate, broad-budget and zero-tail gates remain fixed. Neither a narrow gate failure nor a confidence interval spanning zero rejects the architecture family. Quantiles of paired query differences and differences between marginal quantiles must remain separately labeled.

The two full-profile tasks used **3,879.399080 CPU seconds** and zero GPU time, already charged in their existing receipts. This excludes source-truth construction, fits, uncertainty, other application consumers and publication; they retain their own charges. No new numerical run was performed for this report.

[Bound 24-profile completion record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-all-twenty-four-full-profiles-complete-v1.json) · [OpenAlex producer](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m3/openalex/profiles-v1/result.json) · [MONET producer](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m3/monet/profiles-v1/result.json) · [Original scientific registration](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/openalex-monet-m3-r2-scientific-proposal-v1.json) · [Completed-component review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/m3-completed-results-interim-scientific-review-v1.md) · [Mechanism and auxiliary findings](B-M3-mechanism-and-auxiliary-20261102.md).
