# P1: what does reconstruction error track?

**2026-11-02 02:07 EST. Original joint diagnostic complete and independently reviewed; whole D1 closeout remains open.**

We tested whether each query's hard selected-window reconstruction error E is associated with source-neighbor coverage C and retrieval within that window. Both the control and error-feedback arms retain the original half/final router and head checkpoints, original/compiled coordinate graphs and all four depths. The complete roster is 48 profiles × eight relations on each of the unseen and fitted panels: **768 correlations and 3,072 error-quartile records**. The [independent review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p1r3-joint-mechanism-scientific-review-v1.json) authenticates the same-query E, route and profile bindings and the original shared 32,768 family draws. It closes READY-03/04 and fitted descriptive obligation DESC-01; clean descriptive analysis remains running.

The clearest pattern is in the originally designated final compiled depth-4 product. Higher error accompanies lower coverage and broad-budget recovery. Its association with B15 is weak. This distinction matters: error can describe whether a window contains useful neighbors without describing their tight ordering inside that window.

| Panel | Arm | Error vs coverage r [95%] | Error vs B15 r [95%] | Error vs B10000 r [95%] |
|---|---|---|---|---|
| Unseen, 2,048 | Control | -0.547 [-0.576, -0.517] | -0.022 [-0.068, 0.022] | -0.520 [-0.551, -0.488] |
| Unseen, 2,048 | Error feedback | -0.552 [-0.583, -0.521] | -0.052 [-0.098, -0.006] | -0.521 [-0.553, -0.488] |
| Fitted, 512 | Control | -0.545 [-0.606, -0.480] | 0.011 [-0.058, 0.082] | -0.545 [-0.604, -0.482] |
| Fitted, 512 | Error feedback | -0.529 [-0.590, -0.463] | -0.024 [-0.096, 0.053] | -0.528 [-0.586, -0.465] |

![Final depth-4 error associations](../figures/p1r3-joint-20261102.png)

Intervals above are **pointwise descriptive 95%**, conditional on these fitted models and exposed query populations. The weak negative B15 association for the unseen feedback arm has an interval excluding zero; it must not be described as absent. No adjusted significance or seed/support uncertainty claim follows. Every original profile is retained in the [768-relation CSV](../figures/p1r3-all-768-correlations-20261102.csv), with exact source paths/hashes; the source JSONs retain all quartiles, undefined cases and resample counts. All reported original relations were defined in this review.

This updates the mechanism explanation, not the primary decision. The [primary result](B-P1-R3-primary-interim-20261102.md) found an error ratio of 0.99944, with adjusted interval [0.99156, 1.00719], excluding the registered 10% error reduction. The feedback recipe therefore did not meaningfully move its intended surrogate. Its depth-4 coverage and B15 effects remain unresolved at the registered margins. Coverage caps recovery, so the stronger broad-budget associations do not independently identify within-window placement quality. Correlation does not establish causation or validate E as a training surrogate.

**What remains unanswered:** whether a changed, prospectively registered training recipe can reduce E, whether that reduction changes eligibility or within-window placement, and whether the effect holds across supports or datasets. The present P1 study is OpenAlex-only; its fitted panel is an additional diagnostic population, not independent dataset replication. A useful distinguishing observation would be a reproducible reduction in E accompanied by separate measurements of coverage and tight recall under fixed eligibility. Better coverage alone would point toward a remaining placement limitation; unchanged E would leave the training intervention itself unresolved. This is a proposed experiment, not admitted work or a new gate.

**Validity, mechanism, utility and promotion:** the original joint computation passes scoped review; the association above is supported; application benefit from feedback is not established; promotion is unassessed. Completion of the remaining clean descriptive analysis and final D1 synthesis/review is still required.

Reproducible artifacts: [clean joint result](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p1/r3/error-retrieval-clean-v1/result.json), [fitted joint result](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p1/r3/error-retrieval-fitted-v1/result.json), [figure/CSV receipt](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/jobs/p1r3-joint-figure-v1/receipt.json), [figure source](/home/enjalot/code/latent-basemap/experiments/structured_basemap_20261031/owner_p1r3_joint_figure_v1.py), and [review JSON](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p1r3-joint-mechanism-scientific-review-v1.json). The two joint jobs used 1,337.620097 measured CPU seconds; review used 0.271971660 seconds, charged once. Figure work has its own measured receipt. These observations do not require retraining.
