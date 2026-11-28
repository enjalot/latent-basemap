# Does explicit child identity improve useful shared compression?

**All 32 tasks and independent outcome review are complete; manager interpretation is adopted.** Child conditioning improves fine-level source detail and teacher-neighbor retention on both sources, while reproducing fine-window seams and losing broad global recovery. It is a useful, conditional tradeoff; faithful dense-map compression remains unresolved.

The parent-only shared model conditions on coarse versus fine level but gives its fine function no child-window identity. F5P found that it largely removes the fine teacher's child-only boundary jumps, while F5G showed large approximation errors at neighborhood scale. F5T tests whether supplying the available child identity restores useful piecewise detail, rather than judging it by lower coordinate loss alone.

The experiment retains the shared core width, original initialization, target chain, data roles and complete 32,768 sampled training events. It keeps the coarse token and original fine token, appending three exact initial copies of the fine token. Existing owner routing selects among those four fine tokens. This adds 384 parameters, including separate optimizer states, to a 1,862,320-parameter model; active matrix shapes are unchanged. Child information and conditional capacity jointly change. No ground-truth label is supplied at inference.

The complete comparison contains 48 logical profiles: sixteen new and thirty-two frozen parent-only/teacher controls. Both sources, both levels, owned/global visibility and 2M/4M reference populations are retained. Seventy-two paired quality contrasts accompany coordinate fidelity, teacher-neighbor retention, neighborhood-scale error, native-boundary responses and loaded-request serving. Intermediate exports support resumption; all scientific outputs use the full horizon.

The principal fine/global source-quality changes are percentage points relative to the parent-only shared model. Intervals are paired 95% pointwise intervals on the same 4,096 exposed development families, conditional on these fits.

| Source | References | B15 change | B2000 change | 1%-budget change |
|---|---:|---:|---:|---:|
| OpenAlex | 2M | +0.482 [0.360, 0.605] | +5.470 [4.919, 6.048] | −5.690 [−6.208, −5.173] |
| OpenAlex | 4M | +0.324 [0.223, 0.428] | +7.152 [6.598, 7.725] | −6.034 [−6.561, −5.508] |
| MONET | 2M | +0.630 [0.410, 0.848] | +4.541 [3.893, 5.168] | −4.386 [−4.889, −3.892] |
| MONET | 4M | +0.452 [0.275, 0.632] | +5.951 [5.249, 6.633] | −4.868 [−5.371, −4.365] |

The broad loss is specific to global visibility. Fine owned 1% recovery improves on all four source/density cells, by +0.710/+0.723 points OpenAlex and +0.410/+0.339 MONET, all intervals positive. Coverage is unchanged. These observations distinguish improved within-window recovery from global competition, but global-minus-owned differences alone do not identify which foreign targets were recovered or lost. Coarse effects are smaller: OpenAlex B2000 improves at both densities, MONET's 4M B2000 improvement is resolved while its 2M change is not; most coarse tight comparisons remain unresolved. Conditioning changes the shared optimizer trajectory, so coarse effects are possible despite only splitting fine tokens.

Absolute quality remains weak. At 4M, fine/global B15 is 0.918% OpenAlex and 2.271% MONET; zero recovery affects 89.18% and 77.73% of development queries. B2000 is 29.05%/52.83%. To recover 90% of target neighbor mass, median candidate requirements are 496,424/95,949 and p95 requirements 2,470,247/2,483,474. The global inverse90 medians worsen relative to the parent-only model at both densities on both sources; p95 changes are mixed. In owned views, inverse90 remains unreachable for roughly86–87% of OpenAlex and55% of MONET queries, unchanged by tokens. These are descriptive population summaries, not tail confidence intervals. Density growth still reduces tight recovery even though the mapping is fixed.

Fine coordinate-error means fall from 0.317 to 0.130 OpenAlex and 0.222 to 0.098 MONET, in the registered normalized units, with paired intervals excluding zero. Fine/global teacher-neighbor retention also improves: at 2M it rises from 0.658% to 1.699% OpenAlex and 1.895% to 2.889% MONET; at 4M it reaches only 0.960%/1.709%. This is more informative than coordinate loss alone, but still falls far short of faithfully retaining the teacher's neighborhoods.

Neighborhood-scale errors improve while remaining large. At fine/global 4M, median query error is about 10.02 teacher-neighbor radii OpenAlex and 36.83 MONET; median relative pair error is 13.43/48.24 radii. Zero-radius and undefined extended-real contrasts remain in the full records. These ratios are descriptive precision measures, not validated monotone optimization targets or a causal partition of retrieval errors.

The intervention restores finite child-only jumps. At the final selected native-boundary pairs, fine jump medians change from effectively zero to 0.05618 OpenAlex and 0.03764 MONET overview RMS, compared with teacher medians 0.07106/0.04517. Maximum endpoint-error medians fall to 0.01624/0.01729; parent-boundary jump medians remain around 0.575/0.601. This demonstrates a mechanism tradeoff between reproducing a piecewise teacher and suppressing its finite gaps. These selected nonzero source separations do not measure natural seam frequency or prove mathematical continuity/discontinuity.

Loaded canonical single-point medians are about 14.0–14.5 ms OpenAlex and 10.6–10.9 ms MONET; batch-64 costs are about 0.223–0.230/0.166–0.167 ms per point. Those are shared-host observations, not a controlled speedup against an earlier process. Model bytes remain distinct from the native root/routing lookup, constructor dependency union and research-process RSS. Upstream embedding/PCA and process-inclusive startup are excluded. No deployable compact universal package is established.

Validity: both complete horizons, all registered outputs and paired consumers finished. Mechanism: child information restores part of the piecewise target and improves fidelity. Utility: fine tight/intermediate recovery improves, with global broad-budget and seam costs; absolute density/tail limitations remain. Promotion: unassessed. Routing, native root lookup and separate parent cores remain inherited. This does not learn a hierarchy, prove arbitrary intermediate zoom, or demonstrate sharing across parents. The shared-versus-independent child-token interaction and 2D student transfer remain untested.

The next useful observation should explain the global-versus-owned tradeoff or establish a stronger useful fine teacher. More unchanged coordinate fitting is not automatically justified by this result.

Producer cost: **2,000.604 CPU seconds and 146.070 GPU-stage seconds**, plus separately charged preparation/admission/review. Forecasts and ceilings were bounds, not spending targets. Frozen controls are inherited evidence, not replication.

[Registration](../registrations/F5T-v1.json) · [prospective review](../reviews/F5T-scientific-source-cost-review-v1.md) · [admission](../reviews/F5T-full-admission-v1.json) · [saved scalar evidence](../reviews/F5T-manager-scalar-evidence-v1.json) · [2M global quality figure](../figures/f5t-child-conditioning-global-2000000.png) · [4M owned figure](../figures/f5t-child-conditioning-owned-4000000.png) · [boundary figure](../figures/f5t-child-native-boundaries.png) · [complete artifacts](/data2/latent-basemap-research/seams-20261105/child-conditioned/complete/result.json)

[Independent complete review](../reviews/F5T-complete-scientific-review-v1.md) · [manager adoption](../reviews/F5T-manager-scientific-adoption-v1.json).
