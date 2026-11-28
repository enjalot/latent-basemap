# M3: both operator fits complete; controls and evaluation continue

**2026-11-02 04:02 EST.** The two original O6 fits have reached all 59,626 successful updates, retaining the 50,000 and final products. This completes the operator training stages, not the six-arm scientific comparison. OpenAlex A2 is now fitting while MONET source-only truth construction continues on CPU. [Exact receipts, exports and observations](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-both-operator-fits-and-first-truth-v1.json).

| O6 fit | Successful / attempted updates | AMP skips | GPU-stage seconds | CPU-core seconds |
| --- | --- | --- | --- | --- |
| openalex | 59,626 / 59,645 | 19 | 2836.304 | 2833.099 |
| monet | 59,626 / 59,646 | 20 | 2917.561 | 2915.071 |

Both retain the original 650,874-update learning-rate schedule and refreshes at 0, 29,813 and 59,626 successful updates. Failed attempts remain in the event and cost records. Full accepted-row and graph-weight exposure checks are queued; these training receipts do not establish their thresholds. Measured worker peak RSS is about 3.65 GiB per fit, below the existing 6 GiB host reservation. Torch allocator peaks remain distinct from total device occupancy.

The frozen 4M-trained neural incumbents F0 were then projected over both complete 1M reference populations and the original calibration, development and fitted query panels. All eight composition checks per source and exact saved-model reload checks passed. The next attention-control fit started after this short GPU task while the CPU lane remained active. F0 is contextual evidence with greater training support, not a matched 1M architecture control.

| Frozen F0 measurement | OpenAlex | MONET |
| --- | --- | --- |
| Canonical clean1M placement | 1.491 s | 1.315 s |
| Parent launch to first checked stored-source/PCA output | 1.393 s | 2.413 s |

These are individual observations with uncontrolled OS caches, not latency distributions. The complete F0 task cost 20.092 GPU-stage seconds and 19.336 CPU seconds. Original final singleton distributions, CPU/CUDA reference checks and index/payload consumers remain queued.

The first full original source-truth task completed all 8,192 MONET calibration queries against clean1M in 3267.167 CPU seconds. It preserves the registered ordered-FP64 source arithmetic, complete ties and family exclusions. Other source-truth panels remain required. The repaired synthetic consumer fixture also passes its collapsed fractional-recall, identity, empirical-cut, empty-cohort and nonfinite-tail checks, costing 1.998885 CPU seconds. Its earlier missing-argument failure remains charged; neither attempt is an architecture outcome.

What changed is execution and evaluation readiness. Mechanism and comparative utility remain unanswered until A2 and M256 finish on both sources and the original full profiles, exposure, uncertainty and application checks are complete. Those matched controls will distinguish the tested operator package from alternative mixers with the same allowed source information. Promotion remains unassessed. No endpoint, gate, allocation or stop changed.
