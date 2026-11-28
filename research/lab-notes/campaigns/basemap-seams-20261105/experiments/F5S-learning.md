# Does more native support improve unseen placement?

**Complete, independently reviewed and adopted.** Increasing native support from 262,144 to 2M points improves tight-neighborhood recovery on both sources, with a substantial serving cost and mixed broad-budget effects. This improves a native lookup teacher; it does not repair the separate student approximation problem or establish a universal mapper.

We retained the same 65,536-point overview, sixteen windows, routing and existing embeddings. Each new chart completed 200 epochs using its full source-neighbor graph and full-leaf negative pool. Query-like insertion excludes the request's stable ID, including for training members. All 4,096 development queries lie outside the 2M native A support. There are 16 logical quality profiles: eight new and eight frozen corrected F5R controls, at 2M/4M references and owned/global visibility. The fixed old-native / added-A / outside-A groups prevent changing-subset comparisons.

| Source | References | Global B15, old → new | Difference, percentage points [95% CI] | New zero-B15 fraction |
|---|---:|---:|---:|---:|
| OpenAlex | 2M | 5.031% → 8.997% | +3.966 [3.630, 4.310] | 47.02% |
| OpenAlex | 4M | 3.626% → 7.181% | +3.555 [3.252, 3.870] | 54.05% |
| MONET | 2M | 10.895% → 14.604% | +3.709 [3.299, 4.116] | 28.59% |
| MONET | 4M | 7.905% → 11.164% | +3.258 [2.891, 3.631] | 36.94% |

B15 measures source-neighbor mass recovered with fifteen map-neighbor candidates. All eight support contrasts across source, density and visibility have positive pointwise intervals. Coverage is exactly unchanged: owned coverage remains about 66–68% on OpenAlex and 77–78% on MONET; global coverage is 100%. Global and owned tight gains are essentially identical. This is better recovery within the fixed partition, not newly available cross-window relationships.

At B2000, global differences are +2.248 and +4.163 pp on OpenAlex at 2M/4M, and −0.317 and +1.043 pp on MONET. The MONET 2M interval crosses zero; the other three are positive. At the 1% budget, OpenAlex 2M and both MONET effects are negative, while OpenAlex 4M remains unresolved. Larger support therefore does not dominate at every budget. Growth from 2M to 4M references still reduces fixed-budget recovery, even with the richer teacher. That comparison changes current targets and competitors together; it is not a pure competition intervention.

Severe tails remain. The new global p95 cost for 90% source mass is about 1.321M/2.601M candidates on OpenAlex and 1.279M/2.470M on MONET. Those p95 values improve in all four cells, while the corresponding medians worsen in all four. These are descriptive marginal quantiles, without paired tail intervals. Owned unreachable fractions remain unchanged. All five inverse thresholds, source excess, conditional denominators, zeros and role-specific summaries remain in the source profiles.

Refitting creates a new map version. Mean development displacement is 0.1337 overview RMS on OpenAlex and 0.0925 on MONET; mean overview displacement also rises slightly. Coordinates then remain fixed during the matched density evaluations. Preserving a finished map as references arrive differs from preserving coordinates through a support refit. The original tiny path brackets do not cross native windows, so their zero gaps did not establish continuity. [F5P](F5P-learning.md) separately relocates actual native boundaries.

Serving is a material tradeoff. Resident lookup payload rises from 1.011 GB to 6.370 GB. Measured batch-one medians rise from 2.25/2.47 ms to 125.76/108.13 ms, and constructors from 3.80/4.06 s to 27.81/22.16 s, for OpenAlex/MONET. Batch-256 requests take 154.1/160.5 ms. These are 24 empirical timings per batch on exposed calibration inputs, not production workload intervals. The inherited nearest-neighbor implementation pads requests to 256 rows, so these costs are implementation-specific; padding's causal contribution has not been isolated. Embedding/PCA costs, cold-process startup and semantic navigation utility are outside this serving measurement.

Validity is supported by complete registered outputs, fixed identities and serving checks. Mechanism evidence supports a support-and-refit effect at fixed eligibility, but support also changes graphs, negative pools, event realization, work and frames. Application utility is a tight-detail versus cost/broad-recovery tradeoff. Promotion remains unassessed. These paired intervals concern fixed fits and exposed families, not seeds, datasets in general or intrinsic dimensional capacity.

The next discriminating observation is whether the support benefit persists in 2D and changes the 2D/3D gap. [F5V's prospective comparison](../registrations/F5V-proposal-v1.json) freezes all existing controls and completes that factorial. Separately, [F5G](F5G-learning.md) measures student error against neighborhood spacing. Better native teachers and faithful compact placement remain different investments.

All 24 producer receipts completed, costing **2,549.578 CPU seconds and 568.235 GPU-stage seconds**. Metadata and reviews are separately charged once; reused dependencies are attributed without charging them twice. The registration's inherited OpenAlex “trunk/heads” phrase is stale: this actual recipe uses the native overview and native support, with no neural trunk. Registration bytes remain preserved.

[Registration](../registrations/F5S-v1.json) · [independent review v2](../reviews/F5S-scientific-claims-review-v2.md) · [manager adoption and source bindings](../reviews/F5S-manager-scientific-adoption-v1.json) · [2M figure](../figures/f5s-native-support-quality-2000000.png) · [4M figure](../figures/f5s-native-support-quality-4000000.png) · [complete artifacts](/data2/latent-basemap-research/seams-20261105/teacher-support/complete/result.json)

Later cost qualification: [F5V](F5V-learning.md) observed substantially lower2D/2Msupport request times with the same lookup payload. Those independent process timings do not isolate dimension or establish an intrinsic native-support latency. Full-layout FP64 conversion and data-dependent insertion are among the unprofiled components; retain the original3D observations within their measured scope.
