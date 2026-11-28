# S2B: does agreement hide directional loss of detail?

**In these fixed 3D runs, anchored agreement has a smaller minor-direction variance than unanchored agreement on both sources.** Total chart spread can increase while the smallest covariance eigenvalue falls. Agreement alone does not show the same widespread 3D compression. This narrows one plausible explanation for the placement/detail tradeoff; it does not establish why retrieval changes.

We tested all saved C/O/OC/OCA maps and inherited L1 controls, in native local and common hard/blended coordinates, on both sources and the fixed 2M/4M reference prefixes. Each source has 56 map/prefix records, 16 original-owner groups per record and 100 registered contrasts. These are descriptive complete-population moments, not independent-reference confidence intervals. No fit, projection or ranking was repeated. The diagnostic was registered adaptively after MONET geometry and initial 3D/2M quality became visible, then independently reviewed before its new outcomes.

## What changed

For **anchored agreement versus agreement (OCA/OC)** in the common hard map, the following ratios compare each owner's covariance with the same owner's control. Medians weight the 16 owners equally. Counts are descriptive signs, not significance tests or independent replicates.

| Source | Output | References | Median smallest-eigenvalue ratio | Median total-variance ratio | Owners with lower smallest eigenvalue |
| --- | --- | ---: | ---: | ---: | ---: |
| OpenAlex | 2D | 2M | 1.055 | 1.137 | 4/16 |
| OpenAlex | 2D | 4M | 1.054 | 1.137 | 4/16 |
| OpenAlex | 3D | 2M | .834 | 1.099 | 14/16 |
| OpenAlex | 3D | 4M | .833 | 1.099 | 14/16 |
| MONET | 2D | 2M | 1.122 | 1.069 | 5/16 |
| MONET | 2D | 4M | 1.122 | 1.069 | 5/16 |
| MONET | 3D | 2M | .808 | 1.105 | 13/16 |
| MONET | 3D | 4M | .807 | 1.105 | 13/16 |

At 3D/2M, the owners with a reduced smallest eigenvalue contain 93.30% of OpenAlex and 90.24% of MONET references. In 13 OpenAlex owners and 10 MONET owners, that reduction occurs while total variance increases. This is the specific combination the earlier radius check could not detect. The common blended map shows the same qualitative anchoring pattern: median minor-variance ratios .815 and .801, with reductions in 15/16 and 12/16 owners. Native-local, full per-owner and 4M records remain linked below. The nested-prefix agreement is descriptive stability within these fixed maps, not an independent replication.

The affine diagnostic points in the same direction, with a more limited interpretation. For the 3D hard maps at 2M, the reference-count-weighted mean **per-owner residual variance fraction** changes from .2203 to .1614 on OpenAlex and .2759 to .2056 on MONET under anchoring. At 4M, the corresponding changes remain about −.0587 and −.0703. Each affine relation is fitted and assessed on the same owner/reference population. A lower residual means better predictability by that owner's affine transform of the overview; it does not mean the coordinates returned to the original overview or predict future points reliably.

The smallest-eigenvalue direction is not necessarily the overview-normal z direction. A separate registered statistic also changes: reference-count-weighted within-owner centered z variance in the common hard 3D map falls from 1.3810 to 1.0342 on OpenAlex and 3.7326 to 2.1951 on MONET at2M. These are within-source common-coordinate units, not values to compare across sources. This supports considering a normal-penalty ablation without identifying the principal minor direction with z.

Agreement alone, OC/O, is different. Its 3D hard-map median smallest-eigenvalue ratios at 2M are 1.009 on OpenAlex and 1.006 on MONET; only 7/16 and 6/16 owners decrease. Thus widespread 3D minor-axis compression is not supported as a generic explanation for agreement's effects. There are still owner-specific changes, and MONET 2D agreement reduces the smallest eigenvalue in 11/16 owners while its median total variance increases. OpenAlex 2D shows that reduction in only 5/16 hard-map owners. A single collapse narrative would miss these differences.

## What we learned and what remains open

**Implementation validity:** both complete 56-record/100-contrast rosters finished using the registered centered FP64 moments and fixed ownership groups. Raw covariance matrices, eigenvalues, reference counts and affine residuals are retained. The [independent result-claims review](../reviews/S2B-scientific-claims-review-v1.md) passed within this descriptive scope; it does not establish overall S2 utility or authorize another fit.

**Mechanism evidence:** total radius is insufficient to characterize retained detail. The current 3D anchor, which pulls toward a 2D overview plane, is associated with broad minor-direction compression and stronger per-owner affine predictability even as total spread grows. Raw eigenvalues distinguish this from a participation-dimension drop caused only by growth of the dominant direction.

**Application utility:** unresolved by covariance. Anisotropy can reflect useful source structure, and whole-owner spectra can conceal local folding or collapsed subclusters. The diagnostic does not establish preserved neighborhoods or causally attribute any recovery loss. Quality, tails, overview placement and actual crossing behavior must be interpreted together.

**Promotion readiness:** no new gate or promotion decision. These are exposed, adaptive, fixed-fit results with no independent-seed or confirmation claim. Native-local z is a chart coordinate; only common 3D z is normal to the fixed overview plane.

The next distinguishing intervention, **if the completed quality/crossing comparison warrants its cost**, would preserve the current training work and compare the existing full 3D anchor with an anchor acting only in the overview plane. Coefficient handling must be frozen prospectively: removing the normal component also reduces total regularization, even when the coefficient stays unchanged. If useful neighborhoods recover while placement and seams remain acceptable, that would support removing this penalty component as a useful intervention; it would not uniquely distinguish direction from weaker regularization. A matched-strength control would be needed for that stronger claim. If quality does not recover, ordering, optimization and other geometry remain plausible. This is a proposed follow-up, not an admitted fit or a replacement for R2/F3 or the population-growth question.

The two numerical workers took 9.11 and 9.32 seconds within their processes; full charge-once CPU receipts include startup and wrapper overhead. The registration forecast was approximately 516 CPU seconds under a 1,200-second ceiling. No GPU was used.

[Registration](../registrations/S2B-v1.json) · [Prospective scientific review](../reviews/S2B-registration-review-v1.md) · [Implementation](../runtime/detail_geometry.py) · [OpenAlex full moments](/data2/latent-basemap-research/seams-20261105/detail-geometry/openalex-second-moments/result.json) · [MONET full moments](/data2/latent-basemap-research/seams-20261105/detail-geometry/monet-second-moments/result.json) · [Descriptive contrasts and weighting](/data2/latent-basemap-research/seams-20261105/detail-geometry/descriptive-summary-v1.json).
