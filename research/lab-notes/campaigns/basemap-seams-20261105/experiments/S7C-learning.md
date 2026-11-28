# S7C: stronger contraction incentive, without an opposite-direction split

At the frozen parent maps, the cross-owner mixture favors infinitesimal common contraction more strongly than the matched owned mixture in every one of the 512 aggregate pack cells. Both mixtures already favor contraction, however. The proposed OWN-expansion/CROSS-contraction explanation is absent at this aggregate level. A finite contraction exposes a different tradeoff: multiplying all coordinates by 0.75 lowers mean CROSS-mixture loss while raising mean OWN-mixture and original-base losses in all eight source/dimension/pack-role cells.

This identifies a particular output-scale response of the retained objective. It does not establish that global contraction caused S7’s retrieval loss: one positive common scale preserves exact-real Euclidean ranks when eligibility is unchanged.

## What was tested and changed

The [registered diagnostic](../registrations/S7C-v1.json) used the four original F4 width-1281 parents: OpenAlex/MONET × 2D/3D, each after 16,384 updates. It reused the exact S7B 64 training packs and 64 independently drawn evaluation packs for each source, shared across dimensions. These are samples from the existing 2M training population, not unseen-query or quality evaluation data.

Each native forward retained all 36,864 ordered point occurrences. A pack has 16 owners, with 256 original-base events and 64 added events per owner. Each event retains its original positive weight and five negatives. OWN and CROSS added events share the anchor and all negatives; their positive endpoint and original weight differ. Owner means are weighted equally, rather than by owner population or edge count.

Native FP32 coordinates were captured once. The diagnostic then lifted those coordinates, weights and frozen owner radii to FP64 and evaluated the predeclared common scales {0.5, 0.75, 1, 4/3, 2}. The radius denominators stayed fixed. There was no model update, optimizer step, new event draw, query, reference rank or coefficient selection. Native FP32 component-loss reconciliation is separate from this FP64 mathematical analysis.

## Question 1: do OWN and CROSS prefer opposite scale directions?

No at the equal-owner pack aggregate. Let g = dL/dlog(s) at s=1; positive g means a sufficiently small contraction lowers that loss. OWN_MIX and CROSS_MIX have positive g in all 64 packs in each of the eight cells, and CROSS_MIX − OWN_MIX is positive in every pack. The means are:

| Source | Dim. | Packs | BASE g | OWN mix g | CROSS mix g | CROSS − OWN g |
|---|---:|---|---:|---:|---:|---:|
| OpenAlex | 2 | train | 0.017333 | 0.066116 | 0.097257 | 0.031142 |
| OpenAlex | 2 | evaluation | 0.020062 | 0.067983 | 0.099452 | 0.031470 |
| OpenAlex | 3 | train | -0.003312 | 0.045292 | 0.082787 | 0.037494 |
| OpenAlex | 3 | evaluation | -0.001874 | 0.046109 | 0.083796 | 0.037687 |
| MONET | 2 | train | -0.003282 | 0.040604 | 0.094197 | 0.053593 |
| MONET | 2 | evaluation | -0.003127 | 0.040723 | 0.095189 | 0.054467 |
| MONET | 3 | train | 0.009975 | 0.049322 | 0.106266 | 0.056944 |
| MONET | 3 | evaluation | 0.009812 | 0.048907 | 0.106921 | 0.058015 |

The original BASE objective is different from OWN_MIX. Its mean g is negative for OpenAlex 3D and MONET 2D; BASE-expansion/CROSS-contraction occurs in 43/64 training and 39/64 evaluation packs for OpenAlex 3D, and 42/64 and 43/64 for MONET 2D. It also occurs in 4/64 and 1/64 MONET 3D packs. Therefore the result does not erase all base-versus-added scale tension.

Nor is the aggregate pattern uniform over owners. OpenAlex 2D owner 03 has a negative mean CROSS-minus-OWN derivative: −0.025858 on training packs and −0.024117 on evaluation packs. Both mixture derivatives remain positive for that owner on average; CROSS simply favors contraction less strongly there. Across all 8,192 owner/pack cells, 172 paired derivative differences are negative, all on OpenAlex. Individual owner packs can favor OWN expansion while CROSS favors contraction, even though no equal-owner aggregate pack does. The complete owner distributions remain in the bound summaries.

## Question 2: what accounts for the stronger CROSS scale response?

The shared-negative cancellation is an algebraic control, not a discovery. With the original shared negatives and fixed radii, OWN_ADDED and CROSS_ADDED have identical repulsion values and scale derivatives. The difference between the 80/20 mixtures is exactly 0.2 times their positive-attraction difference, up to FP64 summation roundoff.

What is empirical is its size and consistency on these frozen parents. CROSS’s positive endpoints are much farther apart in normalized output coordinates, while its mean positive weights are lower than OWN’s. Their joint weight/distance distribution yields a larger aggregate attraction derivative in every cell. This is a contrast between the actual positive-endpoint/weight/distance bundles, not an isolated ownership-bit effect or evidence that larger weights alone caused the behavior. BASE uses its original event and local-negative law; comparing BASE to either mixture also changes that event composition.

## Question 3: does a finite contraction help the same objectives?

At the predeclared scale 0.75, the mean CROSS-mixture loss falls while the OWN-mixture and BASE means rise in every cell. At 0.5, the BASE and both mixture means rise. ΔL below means L(s) − L(1), in the original objective units:

| Source | Dim. | Packs | BASE ΔL at .75 | OWN mix ΔL at .75 | CROSS mix ΔL at .75 | CROSS mix ΔL at .5 |
|---|---:|---|---:|---:|---:|---:|
| OpenAlex | 2 | train | 0.020316 | 0.003545 | -0.006695 | 0.073144 |
| OpenAlex | 2 | evaluation | 0.019520 | 0.002994 | -0.007348 | 0.071489 |
| OpenAlex | 3 | train | 0.027747 | 0.010724 | -0.001413 | 0.091759 |
| OpenAlex | 3 | evaluation | 0.027329 | 0.010478 | -0.001720 | 0.090935 |
| MONET | 2 | train | 0.017695 | 0.003516 | -0.013280 | 0.022744 |
| MONET | 2 | evaluation | 0.017598 | 0.003437 | -0.013615 | 0.021710 |
| MONET | 3 | train | 0.013172 | 0.000340 | -0.017417 | 0.009970 |
| MONET | 3 | evaluation | 0.013176 | 0.000425 | -0.017643 | 0.009221 |

This is consistent with the local derivatives: a positive derivative at 1 only predicts a sufficiently small contraction, not the entire move to 0.75. Among the five registered grid points, 0.75 has the lowest aggregate mean CROSS-mixture loss; 1 has the lowest BASE and OWN-mixture means. These grid facts do not locate an optimum or select a deployment scale.

Means do not describe every pack. OpenAlex 3D CROSS improves at 0.75 in 46/64 training and 52/64 evaluation packs; all other cells improve in 64/64. Some OWN packs also improve at 0.75, despite the positive mean change. At 0.5, one MONET 3D training pack still improves under CROSS. The isolated OWN_ADDED and CROSS_ADDED losses fall at both 0.75 and 0.5 in every aggregate pack, so saying that 0.5 raises “all objectives” would be incorrect.

## Question 4: what does this explain about S7 and S7B?

It gives a concrete fixed-output tradeoff: the same finite common contraction can improve the CROSS mixture while hurting the BASE and OWN-mixture means. That is stronger evidence than merely logging attraction/repulsion signs, but it remains a one-dimensional counterfactual on frozen parent outputs.

[S7](S7-learning.md) also measured contraction, increased scale-free distortion and worse tight retrieval under CROSS. [S7B](S7B-learning.md) measured an actual same-state AdamW base-objective cost. S7C does not connect those facts by causal mediation. It did not measure the common-scale component of an AdamW step, follow the trained trajectory, or show that this output direction is the step taken by the parameterized model. Uniform rescaling alone cannot degrade exact-real ranks. Nonuniform deformation, shared-parameter interactions, event sampling, finite-step curvature and optimizer history remain possible contributors.

The result does not favor an automatic scale change, coefficient sweep, or family rejection. If another narrowly scoped mechanism observation is worth its cost, the most direct unresolved distinction is the native BASE loss change on the **same training pack** after the already specified S7B restored step, paired with its saved independent-pack change. A worsening training-pack loss despite a favorable first-order dot product would implicate finite-step effects; improvement on that pack with worsening on independent packs would support sample-transfer sensitivity. Neither outcome would identify a unique cause or explain long-horizon retrieval by itself. This is a proposal only and must not consume F5’s completion reserve.

## Certainty, utility and adoption limits

The complete saved scalar arrays were inspected: 512 forward-pack cells, all 16 owners and all five scales. All 72 summary blocks reproduce exactly from the retained scalars, including the registered inverse-empirical-CDF summaries. No nonfinite loss/derivative values occur. All 1,536 native FP32 component losses exactly reproduce the bound S7B parent records. The maximum FP64-minus-native discrepancy is 1.5182e−7 on OpenAlex and 2.4118e−7 on MONET; this is disclosed arithmetic sensitivity, not new training arithmetic. No model inference was rerun by the reviewer. The executed source snapshots bind this audit; the manager subsequently appended a separate figure function without changing the probe or summary bodies.

S7C is an adaptive mechanism diagnostic prompted by S7/S7B. Its frozen roster prevents selection within this diagnostic; it is not independent confirmation of a previously unexposed scientific hypothesis.

Pack ranges and quantiles are empirical descriptions of the 64 frozen draws, not confidence intervals, seed replication or population-level uncertainty. Equal-owner aggregation is not a uniform mean over 2M rows. The independent evaluation packs still come from the training law. MONET’s known source/PCA support union is 8M; inherited encoder exposure is unknown. No unseen placement, retrieval gain, continuity, convergence, dimensional impossibility or promotion claim follows.

The four completed probe/summary receipts total **40.032027 GPU-stage seconds and 39.871940 CPU seconds**, excluding prior preparation/reviews and a later figure. Those are already recorded producer costs, not new charges. The analyst’s actual CPU for this inspection/publication is charged separately once.

This page is an authored learning record based on an independent inspection of the producer’s results. The author also proposed S7C; this is **not an independent review of the author’s own prose**. Manager verification/adoption is separate. Exact inputs, owner exceptions, full fixed-grid tables and inspection limits are in [S7C-outcomes-analysis-v1.json](../reviews/S7C-outcomes-analysis-v1.json). [OpenAlex raw result](/data2/latent-basemap-research/seams-20261105/objective-scale/openalex-probe/result.json) and [MONET raw result](/data2/latent-basemap-research/seams-20261105/objective-scale/monet-probe/result.json) retain the complete evidence; their adjacent summary directories retain every owner and pack-role summary.

![Frozen-output loss response at the five registered scales](../figures/s7c-frozen-scale-response.png)

Manager adoption: the authored interpretation and its aggregate/owner limits were separately checked against the raw saved scalars. See [the manager claim review](../reviews/S7C-manager-claims-review-v1.json). This is independent review of the learning record; the manager implemented the numerical producer and does not claim an independent producer implementation.
