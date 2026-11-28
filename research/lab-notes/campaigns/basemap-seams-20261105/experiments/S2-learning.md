# S2: learned overlap, agreement and overview anchoring

The question is whether geometric overlap and agreement between local heads reduce seams while retaining neighborhood detail and the overview. All four controls are retained on both sources in2D/3D: Ccontinues the original owner-only fuzzy training; Oexpands training membership at the geometric seam; OCadds alternating agreement; OCAadds the overview anchor. Each receives4096additional successfulupdates/window after the inherited16384. The frozen trunk, headsizes, initialL1weights andcalibration-fitted similarity gauges are shared.

The full 16-fit path was admitted at a measured 2.246 GPU-stage-hour forecast within the three-hour allocation. All 16 full horizons and both-source geometry are now complete. Both sources' matched2M/4M quality intervals and actualS3 path outcomes are complete. [Independent complete both-source claims review](../reviews/S2-complete-quality-claims-review-v1.md) passed within the stated exploratory scope. The dated sections below retain how the interpretation changed. Cost and checkpoint completion are not scientific results.

Agreement andanchor weights were set once from initialtraining-only gradientnorms, without developmentquality tuning. No coefficient clamp was hit. Some chart memberships have no training seam points (OpenAlexchart3, MONETchart5); their zero penalty gradients reflect missing exposure. S4 quantifies how that rule misses source-neighbor relationships more generally. The global nonzero gradient RMS should not be read as universal constraint coverage.

C/O/OC/OCA compare additionaltraining, expandedpositive/negative exposure, agreement andanchoring. These are separate local heads withalternating stop-gradient targets. They do not establish genuine shared learning across multiple scales, an optimized jointobjective optimum, or learnedtrunk effects. The actualall-positive-chart blend is a separate servedmap; lower disagreement could still compressdetail or move the overview.

S2tests savedlocal,hard-global andblended-global coordinates againstmatched2M/4M references, alongsidezero-recovery/tails,within-chart radius,overview displacement andcost. S3tests actualrouting crossings andnative inputquantization. S4tests exposure opportunity andtailassociations. The complete profiles show mixed application utility: compatibility improves, while tight retrieval benefits are not established and some costs are resolved. Promotion remains unassessed.

[Registration](../registrations/S2-v1.json) · [Scientific review](../reviews/S2-registration-review-v1.json) · [Measured full-horizon admission](/data2/latent-basemap-research/seams-20261105/reports/S2-horizon-selection.json).

## First learned geometry: MONET, November 5

All four interventions completed4096additional updates for every one of16heads in both dimensions. On the441fixed development seam-band queries, mean alternative-head discrepancy in overview-RMS units is:

| Output | Continued owner training C | Overlap O | Agreement OC | Anchored agreement OCA |
| --- | ---: | ---: | ---: | ---: |
| 2D | .33603 | .32219 | .09805 | .10745 |
| 3D | .39500 | .39299 | .16050 | .12569 |

Agreement reduces discrepancy relative to overlap alone by69.57% in2D and59.16% in3D. The paired mean differences are−.22414[−.24035,−.20843] and−.23249[−.24852,−.21673], using8192family bootstrap replicates. These are conditional pointwise95% intervals, not seed robustness or simultaneous inference. Overlap alone has a small2D effect (−.01384[−.01934,−.00835]) and no resolved3D effect (−.00201[−.00568,.00165]); both relative effects are below10%, a descriptive comparison here. The registered primary mechanism/quality screens apply to3D OC−O and OCA−OC. These O−C results do not reject overlap as a family.

Better compatibility changes placement. For hard routing, agreement adds .06368[.04983,.07775]2D and .05904[.04189,.07697]3D overview displacement in the same seam-band population. Anchoring removes .14057[.12720,.15395]2D and .15740[.13946,.17589]3D relative to unanchored agreement. Its seam effect differs by dimension:2D discrepancy rises .00940[.00406,.01467], while3D discrepancy falls .03481[.02687,.04306].

On all4096development queries, hard-map mean overview displacement changes .12232→.18602→.13192 for2D O→OC→OCA and .14521→.21586→.15753 for3D. Mean pair-distance distortion similarly changes .11623→.16053→.11795 and .11900→.17963→.12274. The anchored map therefore recovers much of the overview placement in this recipe, although not necessarily the original local ordering.

Fixed-owner centered radii do not show uniform loss of group-scale spread: at2M the hard-map OC/inherited ratios span1.019–1.649 in2D and .961–1.709 in3D; OCA spans1.034–3.068 and1.046–2.426. Those ranges also show uneven expansion. They cannot rule out collapsed subclusters, anisotropy or lost ordering, and cannot establish detail preservation. Exact local and global recovery, zero-recovery tails and cross-owner recovery are the discriminating outcomes still needed. Actual crossings and precision steps remain S3 questions.

**What we learned:** shared agreement can strongly change compatibility, with a measurable overview-placement tradeoff that anchoring partly repairs. **What remains unanswered:** whether the change preserves or improves useful neighborhoods, whether OpenAlex behaves similarly, and whether actual boundary motion is acceptable. A lower agreement loss alone answers none of those application questions. No promotion decision is made.

Sources: [2D geometry](/data2/latent-basemap-research/seams-20261105/joint/monet-d2-geometry/result.json), [3D geometry](/data2/latent-basemap-research/seams-20261105/joint/monet-d3-geometry/result.json).

## First complete MONET 3D/2M recovery comparison

All point estimates below use the same 4,096 exposed development families and clean2M reference population. Full paired intervals,4M behavior,2D controls andOpenAlex are still pending.

| Intervention | Hard B15 (%) | Hard B250 (%) | Hard B2000 (%) | Hard1% (%) | Native local B15 (%) | Hard zero-B15 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 11.362 | 60.700 | 83.949 | 90.259 | 11.362 | 37.842 |
| O | 11.255 | 60.190 | 83.789 | 90.231 | 11.255 | 38.696 |
| OC | 11.190 | 59.953 | 83.703 | 90.270 | 11.195 | 38.550 |
| OCA | 10.851 | 59.499 | 83.643 | 90.277 | 10.858 | 39.795 |

Agreement changes hard B15 by−0.065pp versus overlap; anchoring changes it by−0.339pp versus agreement. Neither meets the registered+0.5pp point-estimate component, even before the pending interval component. That is not a rejection of a seam technique: markedly smaller chart disagreement with acceptably retained detail could itself be useful, if the actual crossing and full quality/tail evidence supports it.

The extra-training control matters. Frozen alignedL1 B15 was10.531%, versus11.362% for C. Every continued arm is above that inherited point estimate, so attributing those gains to agreement would be incorrect. The global hard/local B15 differences remain very small here; native local quality already accounts for most of each result. The actual blend is a distinct map, with B15 values11.104%,11.011%,11.051% and10.741% for C/O/OC/OCA respectively. It has no demonstrated tight-budget advantage from these point estimates.

**Changed conclusion:** the first learned result is a compatibility/placement tradeoff, not a demonstrated retrieval breakthrough. **Uncertainty:** these are conditional single-fit point estimates with paired intervals and the other source still pending. **Next discriminator:** combine actual crossings, full quality preservation and S4B recovered relationship categories. Even a successful seam tradeoff would leave absolute tight ordering, tail reliability and population growth as independent investments.

## OpenAlex 2D: compatibility transfers, placement depends on population

On the 514 fixed development seam-band queries, discrepancy is .29698 for C, .30629 for O, .12831 for OC and .09461 for OCA. Agreement reduces discrepancy by 58.11% relative to overlap: the paired difference is −.17798 [−.19580, −.16090]. Anchoring reduces it a further .03370 [.02887, .03865]. Overlap alone increases discrepancy by .00931 [.00605, .01264]. These are descriptive 2D effects; the registered primary screens concern 3D. They neither promote nor reject overlap as a family.

The placement effect differs between the boundary population and the full development population. For hard routing, agreement **reduces** overview displacement at the seam band by .01529 [.00569, .02531], unlike the increase observed on MONET. Across all 4,096 OpenAlex development queries, however, mean overview displacement increases from .10131 for O to .14266 for OC. Anchoring brings it to .11790. Full-population pair-distance distortion similarly changes .09512 → .14597 → .10538. A claim that agreement either preserves or harms placement everywhere would conceal this distinction.

**Changed conclusion:** the compatibility mechanism appears on a second source, while its placement effects depend on the population evaluated. **Certainty:** conditional pointwise intervals use 8,192 paired family resamples; fits and development families are fixed and exposed. OpenAlex 3D, quality profiles and actual crossing behavior were pending at this interpretation. **Next discriminator:** determine whether the reduced disagreement buys smoother motion with useful neighborhoods, including the off-band population where the aggregate placement cost appears.

Source: [OpenAlex 2D geometry](/data2/latent-basemap-research/seams-20261105/joint/openalex-d2-geometry/result.json).

## OpenAlex 3D and the directional-variance diagnostic

The complete OpenAlex 3D geometry extends the compatibility result: C/O/OC/OCA seam discrepancies are .35262/.36402/.12611/.10281. Agreement reduces discrepancy 65.36% versus overlap, with paired difference −.23790 [−.25324, −.22282]. Anchoring reduces it a further 18.48%, difference −.02330 [−.02597, −.02060]. These pass the registered geometry components; quality and application decisions remain separate.

As in OpenAlex 2D, hard-map seam-band placement improves under agreement (displacement change −.02462 [−.03348, −.01575]), while mean displacement across all 4,096 development queries increases .13616 → .18591. Anchoring brings that mean to .14335. The actual blend also differs from hard routing: its seam-band displacement increases .01608 [.00835, .02384] under agreement. Serving rule and population must both be named.

The completed [S2B diagnostic](S2B-learning.md) shows why radius alone could not establish detail preservation: 3D anchoring reduces the smallest covariance eigenvalue in most owners on both sources despite increased total spread. Agreement alone does not show the same widespread 3D compression. That is a specific geometry signature, not a causal explanation of retrieval loss or an automatic reason to reject anchoring.

Source: [OpenAlex 3D geometry](/data2/latent-basemap-research/seams-20261105/joint/openalex-d3-geometry/result.json).

## Complete MONET quality intervals: a tradeoff with a specific anchoring cost

All 48 new MONET profiles are complete. The following contrasts use 65,536 shared paired resamples of the 4,096 exposed development families. Intervals are pointwise and conditional on these fixed fits; they are not independent-seed or confirmatory uncertainty. The full six-budget, coverage, conditional-quality, inverse-budget, zero-recovery and source-excess profiles remain in the linked artifacts.

| Contrast | References | Hard B15 change (pp), 95% interval | Hard zero-B15 change (pp), 95% interval |
| --- | ---: | ---: | ---: |
| Agreement OC − overlap O, 3D | 2M | −.065 [−.251, .122] | −.146 [−1.172, .879] |
| Agreement OC − overlap O, 3D | 4M | −.076 [−.247, .093] | −.073 [−1.147, 1.001] |
| Anchored OCA − agreement OC, 3D | 2M | −.339 [−.542, −.137] | +1.245 [.220, 2.271] |
| Anchored OCA − agreement OC, 3D | 4M | −.181 [−.356, −.003] | +1.514 [.415, 2.612] |

For the registered primary 3D/2M hard-map contrasts, both agreement and anchoring meet the geometry component, and neither meets the B15 benefit component. Agreement meets the separate B250/B2000 and zero-B15 margins. Anchoring meets the broad-budget margins but fails the zero-B15 margin. Native-local preservation relative to the matched parent also fails that zero-B15 margin for anchoring. This is a measured cost of this recipe, not rejection of overview anchoring as a direction. The matched local result means global competition alone cannot explain its B15 reduction.

Passing a margin does not mean no decline: hard B250 changes by −.238pp [−.439, −.039] for OC−O and −.454pp [−.684, −.226] for OCA−OC at2M. Likewise, OCA's zero-B15 interval supports an increase, but its lower bound is below +1pp; it does not establish that the true increase exceeds that margin. The registered requirement was an upper bound below +1pp, which this result does not meet. The overlap control O versus C also leaves its native-local zero-B15 retention margin unproven: +.854pp [−.439, 2.148], while its three recall margins and retention versus inherited L1 pass. This adds no advancement veto to the descriptive O−C contrast; it shows why the matched continued-training parent must remain visible.

The actual blend changes the tradeoff. In 3D, OC−O has no resolved B15 effect at either tier, but B2000 improves by .238pp [.116, .363] at2M and .316pp [.181, .452] at4M. The 1% budget improves by .184pp [.098, .277] and .171pp [.090, .257]. Those are useful budget-specific gains relative to the overlap blend. Against its own hard map, however, OC's blend loses B15/B250/B2000 with intervals excluding zero at both tiers. At2M those losses are −.138pp [−.234, −.047], −.747pp [−.933, −.571] and −.296pp [−.425, −.177]. Actual path motion remains the other side of that choice.

Severity also changes: hard-map diagnostic top15 source-cosine excess increases by .001345 [.000306, .002385] for OC−O and .001527 [.000436, .002603] for OCA−OC at3D/2M. These are cosine-distance units, not percentage points. This secondary diagnostic concerns the map's top15 candidates and its declared mixed CPU/CUDA source arithmetic; it is not an all-budget or promotion gate.

The 2D result differs. Hard-map agreement reduces B15 by .334pp [.124, .540] at2M and .234pp [.059, .410] at4M; the corresponding native-local losses are .267pp [.059, .472] and .189pp [.013, .366]. At2M, hard zero-B15 rises2.124pp [.684, 3.564]. Anchoring partly recovers tight quality in2D. These full dimension controls argue against exporting the 3D interpretation unchanged to2D.

Absolute reliability remains limited. MONET3D hard OC has B15 recovery11.190% at2M and7.832% at4M, with zero-B15 rates38.550% and47.925%. Its broad1% recovery stays about90.27%/90.46%, using a budget that grows with population. Useful broad browsing, useful tight neighborhoods and reliable new-point detail are therefore different claims. The population-growth follow-up remains relevant even if crossings improve.

**Changed conclusion:** 3D agreement is a candidate compatibility tradeoff with retained registered tight/broad margins at2M, while the full3Danchor has a resolved tight-quality and zero-recovery cost. S2B identifies a coincident directional compression signature, not its causal explanation. **Next discriminator:** S3 actual motion, S4B recovered categories and the other source's quality determine whether a plane-only anchor is a justified bounded intervention. No new fit or promotion decision follows automatically.

[All MONET quality intervals](/data2/latent-basemap-research/seams-20261105/joint/monet-uncertainty/result.json) · [Separate registered components](/data2/latent-basemap-research/seams-20261105/joint/monet-registered-components-v1.json).

## Complete OpenAlex quality: compatibility transfers; anchoring cost differs

All48 new OpenAlex profiles and65,536 paired-family bootstrap resamples are complete. The same4096 exposed development families, fixed fits, pointwise95% intervals and separate2M/4M targets apply. This is exploratory cross-source evidence, not confirmation or seed robustness.

| 3D hard-map contrast | References | B15 change (pp),95% interval | Zero-B15 change (pp),95% interval |
| --- | ---: | ---: | ---: |
| OC−O | 2M | +.003 [−.114,.120] | −.391 [−1.489,.708] |
| OC−O | 4M | +.015 [−.090,.119] | −.171 [−1.270,.928] |
| OCA−OC | 2M | −.007 [−.125,.114] | −.122 [−1.196,.952] |
| OCA−OC | 4M | −.021 [−.125,.083] | +.537 [−.537,1.611] |

Both primary3D/2M contrasts pass their geometry components, neither establishes aB15 benefit, and both meet the hard-map B250/B2000/zero-B15 margins. Native-local retention needs its own qualifier: OC−O passes the declared components, while OCA−OC leaves the zero-B15 margin unproven, with point0.000pp and interval[−1.074,1.074]. This is uncertainty about the margin, not demonstrated harm. O−C also leaves that native-local zero margin unproven: +.342pp[−1.074,1.758].

Agreement trades fixed-budget recovery for larger-budget recovery. Hard OC−O changesB250 by−.249pp[−.443,−.055] andB2000 by−.184pp[−.309,−.059] at2M, while1%N improves+.496pp[.326,.677]. The corresponding4M1%gain is+.420pp[.251,.599]. Native-local1% does not show those gains, so global reach and competition matter; S4B separates recovered target categories. No pure competitor attribution follows from global-minus-local recovery alone.

Blending again changes utility. The3D OC blend improvesB2000 over theO blend by+.661pp[.474,.851] at2M and+.749pp[.536,.964] at4M. But versus its own hard map it losesB15/B250/B2000 at both tiers. At2M the losses are−.151pp[−.218,−.088],−.711pp[−.902,−.531] and−.371pp[−.542,−.202]; zero-B15 increases1.001pp[.488,1.538]. Its1%gain over hard routing is+.257pp[.143,.376]. S3's much smaller sampled switch thus has a measurable neighborhood/budget tradeoff on both sources.

The2D result cannot inherit the3D conclusion. Hard OC−O losesB2000 by−1.252pp[−1.506,−1.003] at2M and−1.343pp[−1.641,−1.050] at4M; native-local changes are only−.101pp[−.293,.090] and−.072pp[−.311,.164]. The global decline therefore occurs without a comparably large native-local point decline, but finite frames, newly visible targets and competitors still require the exact decomposition. These are full descriptive2D controls, not new advancement gates.

Absolute tight recovery remains weak:3D hardOC B15 is3.717% at2M and2.533% at4M, with zero-B15 rates66.724% and74.463%. Its1% recovery is76.169% and77.799%, using a budget that doubles with population. That profile supports a budget-specific map discussion; it does not establish reliable universal tight neighborhoods.

**Changed conclusion:** the strong compatibility mechanism transfers across sources, and the blend's fixed-budget cost also transfers. The full3Danchor's resolved tight-quality cost onMONET does **not** transfer as a resolved OpenAlex B15 loss. Directional compression on both sources is therefore insufficient by itself to predict a common utility effect. A plane-only anchor remains a specific conditional mechanism/utility experiment; it is not an automatic repair or an answer to weak local detail. CompleteR2/F3 and population growth remain independent investigations.

[OpenAlex full intervals](/data2/latent-basemap-research/seams-20261105/joint/openalex-uncertainty/result.json) · [Separate registered components](/data2/latent-basemap-research/seams-20261105/joint/openalex-registered-components-v1.json) · [Actual crossings](S3-learning.md) · [Residual-tail contexts](S3B-learning.md).


![Compatibility and useful retrieval](../figures/s2-compatibility-quality.png)

![Compatibility and overview placement](../figures/s2-compatibility-overview.png)
