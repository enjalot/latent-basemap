# Compression at a million references

All five frozen int8 retrieval endpoints meet the prespecified0.5 percentage-point B15/B250 noninferiority allowance on **4,096 exposed MONET queries against1M heldout references**. Reference codes use75% fewer bytes thanFP32. Shared96D codes retain a measurable retrieval cost relative to independently trained96D codes.

[Registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/code-reference-scale-v1.json) · [Report and all per-endpoint profiles](/data2/latent-basemap-research/basemap-design-space-20261027/reports/code-reference-scale-v1.json) · [Artifact/role audit](/data2/latent-basemap-research/basemap-design-space-20261027/reports/followup-audit-precision-v2.json) · [Exact arithmetic qualification and forecast](/data2/latent-basemap-research/basemap-design-space-20261027/reports/wide-code-rank-qualification-v1.json).

## What changed?

The small screen used256 queries and16,384 references. This follow-up uses the complete exposed4096-query role and1M reference role, with verified inherited original1536D source truth. PCA16/32/96 and independent/nested96D encoders, normalization, final checkpoints and training-only quantization scales stay frozen. No refitting or new calibration occurred. FP32 queries are scored against eitherFP32 references or int8 references decodedFP32 without renormalization.

The larger role changes both reference population and query panel. Headline means across the two studies are not a paired causal effect. A separately registered profile diagnostic holds the original256 queries fixed, retaining each reference population’s own truth and actual budgets. Neither panel is independent confirmation.

## Retrieval, tails and bytes

Full-referenceFP32 means:

| Representation | B15 | B250 | B2000 | Zero B15 | int8 bytes/reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA16 |16.787%|53.675%|76.341%|27.637%|16|
| PCA32 |30.355%|75.073%|89.741%|9.204%|32|
| PCA96 |51.479%|93.250%|97.852%|1.123%|96|
| Independent96 |51.383%|93.014%|98.245%|1.172%|96|
| Nested96 |47.002%|90.604%|97.386%|2.002%|96|
| Native2 display |10.117%|62.007%|85.601%|40.601%|Not a retrieval code|

The table compares distinct retrieval/display representations; code recovery is not display quality. Complete six-budget profiles, actual clipping, inverse-budget tails, unconditional recovery, full eligibility coverage, source excess, density cohorts, radius agreement, coordinate collisions and quantization turnover are linked in the report.

All ten primary precision tests pass with99.5% family intervals. The largest point loss is PCA96 B15: **−0.0895 pp [−0.1790, approximately0]**, within the0.5 pp allowance. Independent96 B15 changes+0.0114 pp [−0.0732,0.0928]; nested96 changes−0.0146 pp [−0.0928,0.0651]. Passing the allowance permits small losses; it does not mean every ranking is identical.

At1M references,16/32/96D int8 payloads are16/32/96 million bytes, plus64/128/384 bytes of shared scales. TheirFP32 payloads are64/128/384 million bytes. Stable IDs, models, decoders and headers are accounted separately. The campaign retains both precisions for comparison;75% is a representation saving, not a claim that experiment storage fell75%.

The completed source-byte audit classifies the singleFP32 collision at each endpoint as an identical stored source-vector pair. Int8PCA16 adds exactly one distinct-source collapse; other int8 endpoints add none. [Collision and fixed-query population profiles](/data2/latent-basemap-research/basemap-design-space-20261027/reports/code-reference-profile-v1.json).

Independent96 minusPCA96 B15 is−0.096 pp [−0.701,0.498], unresolved at95%; B2000 gains0.394 pp [0.052,0.739]. Learned fitting used2M rows versus65,536 forPCA, with different objectives, so this is a practical frontier comparison rather than an isolated architecture effect.

## Shared capacity still has a cost

Nested minus independent96D B15 is **−4.382 pp [−4.842,−3.914]**, with a99% paired family interval. B250 loses2.410 pp [−2.778,−2.052]; B2000 loses0.859 pp [−1.087,−0.641]. Every fixed budget retains a loss. Mean top15 source-distance excess is0.03859 for nested96 versus0.02961 for independent96; PCA96 is0.02970.

The earlier65.13% model-size and47.42% optimizer-time savings refer to packaging/training all three widths together. They must not be applied to a single96D retrieval encoder. This follow-up strengthens the observed shared-prefix quality cost, conditional on the existing one-seed fits. It does not reject progressive codes as a family.

## Numerical and cost evidence

An exhaustive orderedFP64 ranker passed36 scalar cases spanning16/32/96D, self exclusion, complete ties, collisions, nextafter and extreme finite scales. Every production endpoint also passed six full-reference scalar witnesses. The inherited source truth retains its originalCUDAFP32 arithmetic and independent witnesses. All reference identities remain eligible.

Measured rank time ranges from70 to368 seconds per endpoint, with multiple CPU evaluations running concurrently. The synthetic safety forecast understated contention for some endpoints; every job completed inside its600-second bound. These are evaluation times, not ANN query latency, browser cost or serving benchmarks. Projection, scoring and failed audit attempts are separately charged in job receipts. No cloud resources were used.

Validity is supported by frozen identities/calibration and numerical witnesses. Mechanism evidence separates precision from model quality at a larger reference population. Utility is a conditional retrieval/byte frontier. Promotion and independent confirmation are not assessed. ANN cost, unseen corpora, useful display decoding and the full103M reference population remain open; the next discriminating display experiment should hold the code fixed while varying decoder capacity.
