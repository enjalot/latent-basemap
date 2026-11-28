# How much seam error can chart translations remove?

The fixed taper reduced mean sampled jumps but worsened retrieval and introduced motion on some otherwise quiet paths. This follow-up asks whether chart positioning accounts for a useful part of that disagreement. It preserves every local chart's shape and scale, source neighbors, interpolation rule, window owner and 2D overview.

The scientific identity is `UC-B2-H10-frame-translations-v1`. [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-frame-translations-v1.json) · [Living report](frame-translations.md). Registration precedes qualification, correspondence construction and new outcomes. This is a bounded frame diagnostic; joint chart training and nonlinear transitions remain separate questions.

The experiment uses the existing 65,536-point native 2D overview and its sixteen overview-window charts in both datasets. The previous training-only rotations and scales stay fixed. Each new map version adds one constant 2D translation per chart. Translations preserve internal Euclidean geometry in real arithmetic. The release stores FP32 coordinates, so actual rounding, rank ties, covariance and within-window motion are measured rather than assumed identical.

For every pair of overview leaves sharing a positive-length boundary, take the 128 training points from each side nearest that boundary segment. Ties use stable source IDs. These are reserved training records; development or calibration outcomes do not select them. Each point is independently inserted into both existing charts with the original source15 anchors and self exclusion. This supplies a same-record correspondence without refitting the charts or adding visible overlap membership.

For edge `e=(i,j)`, let `d[e,p]` be the two aligned coordinates' difference. Fit chart translations `t[i]` by minimizing:

```text
mean_edges mean_points ||d[e,p] + t[i] - t[j]||² / root_RMS²
    + lambda * mean_charts ||t[i]||² / root_RMS²
```

Two fixed arms have different purposes:

- `free`: lambda=0, with zero mean translation to fix the global origin. This is the best achievable training correspondence error within the globally consistent translation family.
- `guarded`: lambda=1, penalizing movement from the original overview frame. This supplies one fixed positioning tradeoff, without tuning a strength on evaluation results.

Both are solved as small quadratic systems. The average within-edge variance of `d` is an even looser lower bound that allows a different offset for every edge. The gap between this bound and the consistent fit exposes incompatible edge offsets around cycles. The variance itself exposes mismatch that a constant offset cannot remove. Neither quantity bounds rotations, scale changes, nonlinear warps, different charts, or held-out behavior.

Evaluation retains four separate questions:

1. **Correspondence:** on the same 4,096 exposed development queries, does the fit help when a point is placed in its owner and the chart across its nearest overview boundary? The original sibling-chart comparison remains a second fixed view. These alternative placements are diagnostic extrapolations; they do not grant visible membership in another window.
2. **Motion:** do maximum sampled jumps improve on the original 64 training-endpoint paths, including their full distribution and all paths that never cross a boundary? Constant translations preserve within-chart motion apart from measured rounding. These synthetic, 65-sample paths are neither new confirmation nor a continuous-camera guarantee.
3. **Quality:** what happens to six-budget recovery, zeros, inverse-budget tails, source excess, coverage, candidate payload, collisions and boundary/window cohorts? Score both owner-window candidates and all candidates in the explicit shared overview frame. The former checks retained detail and arithmetic; the latter detects inter-chart crowding. Keep 65,536 and 262,144 references, including fixed 65,536 targets under the larger competition.
4. **Cost and persistence:** measure complete existing-embedding/PCA, overview lookup, routing, local lookup, interpolation and fixed-offset costs, including cold startup and requests of 1/32/256/1,024 points. Preserve order, singleton, mixed-batch, duplicate and reload checks. New translations define a new version; later arrivals do not move existing points.

Mean effects receive paired family intervals conditional on these fixed fits and exposed queries. Tail quantiles remain descriptive. Shape checks and source-mass accounting precede interpretation. The existing exploratory quality margins remain unchanged; a mean seam reduction alone is not a utility decision or a promotion result.

The new roster is forecast before admission. Training correspondence lookup, alternate-chart evaluation and complete performance each have a 600-second GPU-stage bound per dataset; coordinate assembly and analysis are independent CPU stages. Ranking uses the earlier 300/600-second all-candidate and 600/2,400-second owner-window bounds, with unchanged four-times calibration cost gates. A missing score does not discard completed comparisons: analysis waits for all scoring attempts to terminate, selects only by artifact availability, and explicitly lists unresolved comparisons. There is no automatic retry, roster trimming, parameter sweep or cost escalation.

New retained storage is capped at 0.15 GiB. Qualification and all descendants wait for both active capacity-study fits to be archived, so this work cannot overlap their large checkpoint scratch. The original 36-hour clock, 24 GPU-stage-hour/240 CPU-core-hour ceilings, physical disk floors and closeout reserve remain unchanged. No protected confirmation role is opened.
