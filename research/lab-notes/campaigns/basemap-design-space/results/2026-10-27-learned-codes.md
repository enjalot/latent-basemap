# Learned MONET codes: a cost frontier with a display failure

The fixed four-arm comparison is complete. Sharing all three widths reduces total model parameters by **65.13%** and measured optimizer time by **47.42%** compared with fitting all three independent models, but gives worse96D retrieval. Smaller-width quality differences remain unresolved. Int8 retrieval remains within the registered0.5 pp allowance at all six code endpoints. None of these results establishes useful display decoding.

[Registration](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/code-learning-screen-v1.json) · [Machine report, intervals and all profiles](/data2/latent-basemap-research/basemap-design-space-20261027/reports/code-learning-screen-v1.json) · [Qualification](/data2/latent-basemap-research/basemap-design-space-20261027/reports/code-learning-qualification-v2.json).

## What we tested

Independent16/32/96 and shared nested16/32/96 encoders use the same existing2M MONET full-DINO rows, source-kNN pairs, uniform pairs, native2 display targets and16,384 alternating retrieval/display updates. The original1536D storedFP16 source is decoded and normalized inFP32. Every model has a separate width→128→2 nonlinear display decoder. The nested loss averages the three endpoint losses. Each arm passes exact numeric optimizer/model checkpoint replay before fitting.

All outcomes below use the same256 exposed development queries and16,384 held-out references as the PCA screen, with original-space exact top15 truth, complete ties and global eligibility. One training seed; paired uncertainty resamples saved identity families. No confirmation panel is used. PCA was fitted on65,536 rows, so its comparison with these2M-supported learners does not isolate architecture.

## Retrieval and display are different outcomes

Final FP32 endpoint means, in percent:

| Endpoint | Code B15 | Code B250 | Code B2000 | Display B15 | Code zero recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent16 |26.54|67.99|91.59|3.93|14.45|
| Nested16 |26.64|66.72|89.71|4.22|14.06|
| Independent32 |40.99|81.51|95.16|4.22|4.69|
| Nested32 |40.08|79.61|94.71|3.88|3.91|
| Independent96 |59.58|92.16|98.15|4.66|0.00|
| Nested96 |55.65|91.28|97.79|4.30|0.39|

The retained native2 display has44.51% B15. Independent96’s display loses39.84 pp [−42.66,−37.14] against it, using a descriptive95% paired interval. Native-frame movement, source-radius correlation, all six budgets, tails and turnover remain in each score report. This decoder gives weak local fidelity despite recovering some coarse coordinate variation; a richer code is not itself a better display.

Nested minus independent96 retrieval is **−3.932 pp [−5.838,−2.187]**, using the registered99.5833% interval. The16D and32D B15 intervals cross both zero and the useful margin, so those comparisons remain unresolved. The useful B15 margin is excluded for96D retrieval and32D/96D display within this recipe. A failed useful-gain gate is not evidence that sharing as a family fails.

Independent96 versus prior PCA96 retrieval is−1.64 pp [−3.93,+0.63] at B15 and−2.01 pp [−3.65,−0.36] at B250, descriptive95% intervals. This does not support replacing PCA with this learned objective.

## Precision and cost

All six int8 code endpoints satisfy the prespecified B15/B250 noninferiority allowance using99.7917% intervals for the24 precision comparisons. Code payload falls from64/128/384 bytes per row inFP32 to16/32/96 bytes inint8, plus4 bytes per channel for the training-calibrated scale. Query codes remainFP32. Clipping is measured, and no query outcomes choose the scales. Some decoded-display precision comparisons remain unresolved under the adjusted allowance; retrieval robustness does not imply display robustness.

The three independent models total2,454,294 parameters; the nested model has855,782. Fitting takes50.50 optimizer seconds in aggregate for the independents and26.55 for the nested model. This comparison packages all three widths: it is not the saving for a user who needs only one endpoint. Total job-stage, preparation, projection, scoring and failed-qualification charges are recorded separately in receipts. Nested training evaluates three endpoint losses per event, while each independent evaluates one; model/work tradeoffs are explicit rather than called parameter-matched causality.

Persisted code, encoder, decoder, shared ID and optional2D cache bytes are separate. No ANN index, network transfer or browser rendering was measured.

## What changed, and what would distinguish the remaining explanations?

The initial PCA precision finding survives in learned codes. Sharing supplies a measured model/work-versus96D-quality tradeoff, while the nonlinear display recipe remains inadequate. The current data do not distinguish insufficient decoder capacity, optimization interference between retrieval/display, and information lost by the code. A bounded frozen-code readout comparison could vary only decoder capacity and measure fitted versus unseen coordinate error and map recall. That is a new prospective experiment, not permission for an unchanged tuning sweep.

Validity is established for the bound data, arithmetic, restart and evaluation path. The sharing tradeoff is mechanism evidence within one fixed objective. Utility is conditional on the exposed subpanel and the endpoint required. Incumbent promotion and independent confirmation are not assessed.
