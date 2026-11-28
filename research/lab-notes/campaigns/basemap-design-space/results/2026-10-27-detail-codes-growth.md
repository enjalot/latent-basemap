# Detail, code precision and growth: first investigations

October 27, 2026. These are development investigations, not confirmation or promotion tests. The [register](../register.md) and immutable experiment contracts preserve the original hypotheses and gates.

## Does a bounded residual reveal useful detail?

We compared the retained OpenAlex parent with matched flat continuation and a frozen-parent residual, using the native objective on 1,983,615 allowed training rows. Both learned arms received the same positive/negative draws, rank orders and 32,768 successful updates, with a 16,384-update checkpoint. The residual preserves the overview exactly. This is one learned detail endpoint; it says nothing about sharing across two learned scales.

On the frozen 1,024-query development panel against all one million references, the residual did not achieve the registered 0.5 percentage point B15 gain. All four primary intervals exclude that useful margin. They do not exclude every smaller effect.

| Contrast | B15 change, percentage points | 98.75% paired family interval |
| --- | ---: | ---: |
| Residual 16,384 − parent | +0.072 | [−0.104, +0.241] |
| Residual 32,768 − parent | +0.026 | [−0.143, +0.195] |
| Residual 16,384 − flat 16,384 | −0.026 | [−0.365, +0.319] |
| Residual 32,768 − flat 32,768 | −0.072 | [−0.404, +0.260] |

The four intervals use the registered Bonferroni family coverage. They condition on one fit seed and this exposed query/reference population. Parent B15 is 2.637%, final flat continuation 2.734%, and final residual 2.663%. The low absolute baseline makes this a demanding global-detail problem; it does not diminish the need to report tails and broad budgets.

The residual's broad profile also stays close to the parent: B250 is 27.572% versus 27.695%, and B2000 is 61.530% for both. B15 zero recovery is 74.02% versus 75.00%. Native-frame reference movement has median 1.008 and 95th percentile 1.016 map units. Flat continuation moves much more unevenly, with median 2.326 and 95th percentile 5.061. The residual's nearly constant movement motivates a separately registered diagnostic of translation, deformation and output saturation. It does not yet identify an optimizer or capacity failure.

**Bounded diagnostic result.** The separately registered saved-artifact diagnostic confirms translation: it explains **99.98%** of final reference displacement energy. After subtracting only the reference mean displacement, RMS movement is 0.0143 map units, versus 1.0075 in the native frame. Flat continuation retains RMS deformation of 2.320. None of the 8,192 training or 8,192 validation probe rows saturates the residual output bound; maximum absolute tanh output is about 0.176. Thus output clipping is not the observed failure, and the small deformation is present on training as well as external records. Why the optimizer learned so little deformation remains unresolved. [Diagnostic contract and measurements](/data2/latent-basemap-research/basemap-design-space-20261027/reports/residual-translation-diagnostic-v1.json).

**What changed?** This unchanged native residual recipe is stopped within its tested exposure and useful-effect margin. A failed recipe does not reject residual maps or shared-scale architectures. The independent two-learned-scale question remains open, supported by useful local teacher targets. The next distinguishing observation is whether relationally supervised students can learn nontrivial deformations under the static, independent, shared and capacity controls.

**Decision axes:** validity passed the exact-overview, restart, matched-sampler and scalar-ranking controls; mechanism is a bounded residual versus flat continuation; utility excludes the registered gain in this screen; promotion was not assessed. Full six-budget, cohort, inverse-tail, density, collision, movement and turnover results are retained in the [P1 report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/p1-useful-detail-v1.json), linked score arrays and [evaluation contract](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/p1-evaluation-v1.json).

## Where do retrieval capacity and precision help?

We fitted PCA only on 65,536 existing MONET training rows, then evaluated nested 16-, 32- and 96-dimensional prefixes. The fixed population is 256 exposed queries against 16,384 held-out references; source truth uses the original stored 1,536-dimensional DINO representation. This is a reference subpanel, not the full one-million-reference benchmark. Quantization scales come only from training codes.

| Representation | B15 | B250 | B2000 | Reference coordinate bytes per row |
| --- | ---: | ---: | ---: | ---: |
| PCA16, FP32 | 25.34% | 65.94% | 88.02% | 64 |
| PCA16, int8 | 25.23% | 65.81% | 87.97% | 16 |
| PCA32, FP32 | 39.66% | 79.95% | 94.64% | 128 |
| PCA32, int8 | 39.77% | 80.03% | 94.58% | 32 |
| PCA96, FP32 | 61.22% | 94.17% | 98.59% | 384 |
| PCA96, int8 | 61.17% | 94.17% | 98.59% | 96 |
| Retained native 2D map | 44.51% | 73.88% | 85.08% | 8 |

Wider prefixes improve retrieval substantially here. The paired 95% descriptive intervals for int8 minus FP32 B15 are [−0.313, +0.104], [−0.104, +0.313] and [−0.182, +0.078] percentage points. The corresponding B250 lower bounds also exceed −0.5 pp. Thus all three widths satisfy the initial precision allowance on this panel while reducing coordinate payload by 75%. FP16 changes are smaller still. Scales, IDs, PCA basis and file overhead are counted separately; no ANN index or production latency was measured.

A separate affine display decoder was fitted from each code to the native 2D training coordinates. Its B15 is only 1.74%, 2.24% and 2.99% for widths 16, 32 and 96. For width 96, the gap to the native map is −41.51 pp [−44.43, −38.65]. This is a clear negative result for the small linear readout, not for nonlinear display learning. Retrieval compression and display approximation have different bottlenecks.

**What remains unanswered?** Learned independent versus nested codes, richer display decoders, full-reference scaling, seed variation and serving cost. Holding the retrieval objective and display objective fixed while changing sharing would distinguish a nested-code advantage from ordinary added capacity. [Complete report, identities, exact ties, zero/inverse tails, source excess, density, clipping, costs and artifacts](/data2/latent-basemap-research/basemap-design-space-20261027/reports/code-prefix-precision-v1.json).

## When can a growing map update selectively?

The first growth investigation measured source support before optimizing coordinates. The family-closed support contains 131,075 old and 131,076 incoming records. Sixteen prototypes are fitted only on old embeddings. The inherited 2M parent has already seen the incoming rows and therefore cannot serve as an old-only generalization baseline.

Uniform arrival batches touch all 16 hard charts even at 128 arrivals. Sorting the same incoming IDs by an old prototype gives one hard chart at 128/1,024 arrivals and two at 8,192, but soft top-two routing already touches 12 charts at 128 and all 16 at 1,024. This exposes a locality versus overlap tradeoff before learning.

At 8,192 arrivals, the two-hop affected old population is 22.08% under the uniform order and 11.91% under the chart-local order. When the complete new half arrives, one hop reaches 76.21% of old records and two hops reach 91.46%, regardless of ordering. Including boundary constraints then involves 98.76% and 99.80% of the full pilot graph's edges. This offers little selective-work saving for the full dispersed batch. For partial batches, the retained edge fraction uses the **full pilot graph as denominator**, not just currently available old-plus-arrival edges; it is not a measured optimizer speedup.

The induced pilot graph has 16,269 isolated records, and 31,342 old records are isolated in its old-only subgraph. That limitation must accompany any subsequent coordinate study. The next discrimination is an old-only baseline followed by identical arrivals under frozen insertion, global replay, hard anchors and fixed soft anchors, reporting old/new fidelity and native-frame movement separately. Current evidence concerns affected support and work opportunity, not coordinate quality. [Complete growth diagnostic](/data2/latent-basemap-research/basemap-design-space-20261027/reports/growth-affected-sets-v1.json).

## Can NUMAP inference be repaired cheaply?

A retained R0181 CPU model can be exported as explicit numeric state and reloaded without changing output. The export includes normalization, the spectral network's fixed orthogonal weights and the parametric encoder; the orthogonal weights are not part of its ordinary state dictionary. The 1,137,987-byte export omits the retained training object and optimizer. Rebinding missing globals repairs the legacy serialized functions without changing weights.

On 257 previously exposed queries, full versus chunked CPU inference differs by at most 7.15e−7, below the original 1e−4 allowance; fixed-packet reorder and numeric reload are exact. This resolves CPU engineering feasibility for this retained model. It does **not** explain the separate R0206 GPU batch failure or establish map fidelity. Expensive retraining remains deferred until a distinct useful comparison warrants it. [Probe, source identities and retained failure](/data2/latent-basemap-research/basemap-design-space-20261027/reports/numap-cpu-repair-probe-v2.json).
