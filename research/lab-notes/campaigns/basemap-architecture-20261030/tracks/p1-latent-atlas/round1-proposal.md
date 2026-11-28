# P1: A learned latent atlas with explicit chart identities

**Independent round 1 submission. 2026-10-30. Proposed, not admitted.** No other track drafts were read. No GPU work, corpus projection, source-neighbor rebuild, large checkpoint load, queue mutation or protected reserve access occurred. Supporting files: [mathematics](math.md), [primary sources and local evidence](sources.md), [tiny checks](tiny-checks.json), [sketch](tiny_checks.py).

**Recommendation:** test whether a learned 32D coarse geometry finds higher-coverage reusable windows than PCA32 or the existing 2D overview **at comparable loaded population**, then test whether a shared named-chart decoder improves source neighborhoods inside those exact windows. Keep a frozen global overview and return persistent `(chart, 2D/3D coordinate)` outputs. Do not blend independently trained chart coordinates into an alleged global metric.

The causal change is the decomposition of the problem: global source relations teach the internal geometry and routing; chart-specific source relations teach local display geometry. The serving contract is **A**, accompanied by an unchanged **F** overview. This is neither a token-attention architecture nor an increase from 16 to 64 old residual experts. The initial count stays 16. A new learned router, local negative populations, unconstrained chart-coordinate deformation and an explicit named-view contract change assumptions that the previous recipe did not test.

## 1. Why this is plausible, and why it may fail

The strongest motivation is not a manifold theorem. It is the measured separation between routing exclusion and local distortion. The 65,536-support source-tree atlas had only about 50–53% source15 coverage at 65,536 unseen references. Local geometry helped against its restricted-root control, while exclusion could erase the overall benefit. At 262,144 unseen references, the learned-overview partition increased 16-window coverage from 55.86% to 61.55% on OpenAlex and 54.32% to 73.89% on MONET, at modestly different payload. The root overview can already outperform a naive source tree at this routing task. Therefore the main baseline is a strong overview/PCA router, not the known weak source tree. [Current atlas evidence](../../../basemap-universality-capacity/batch2/hierarchy-atlas-report.md), [routing and seams](../../../basemap-universality-capacity/batch2/seam-report.md).

A 32D internal code may separate source neighborhoods that the 2D overview superposes. A chart can then spend its 2D area on fewer mutually competing regions. The code also gives the decoder features beyond what the root location retains. These mechanisms are distinct: routing can succeed while local geometry fails, or the code can be useful while learned routing adds nothing beyond PCA.

The strongest opposing explanation is that **ordinary PCA32 plus a frozen balanced partition and a small local projector will account for the entire gain**. Another is that filtering candidates alone will account for it. The proposed controls can falsify the learned-geometry and chart-geometry claims separately. Even successful routing cannot make a genuinely high-dimensional local neighborhood planar; the latest fitted-window t-SNE diagnostic strengthens that concern rather than resolving it.

## 2. What the model does at inference

Input is one canonical `float32[768]` embedding after the frozen OpenAlex or MONET/PCA preprocessing. No new semantic corpus or graph is introduced.

```python
place(x, chart=None, atlas_version=V):
    x = frozen_source_preprocessing(x)
    overview = frozen_parent_2d(x)
    z = encoder(x)                        # 32D minimal, 64D full
    logits = -sqdist(z, centers) / t + bias
    memberships = stable_top_s(logits)    # s=1 primary; s=2 separate policy
    c = stable_argmax(logits) if chart is None else chart
    if c not in memberships:
        return {"overview": overview, "chart": c, "eligible": False}
    y = frozen_frame[c](chart_decoder(z, c))
    return {"overview": overview, "chart": (V,c), "y": y,
            "eligible": True, "memberships": memberships}
```

The same function preplaces reference records. In named chart c, load only references whose frozen memberships include c, and rank at actual chart distances. Arbitrary query batches, insertion order and the currently loaded corpus do not enter the function. There is no source-support lookup, arrival optimization, dynamic expert capacity or ranking fusion. Hidden codes are not a serving retrieval representation and need not be stored per corpus record.

The explicit chart argument is important. An unseen point has a persistent location in each admitted chart; changing charts can change its position. A selected point carries its stable ID through a view change. This does not promise a seamless global surface. The overview remains exactly frozen, and chart versioning prevents a later retrain from silently redefining locations.

**Navigation limitation:** a latent chart need not occupy one contiguous, unambiguous rectangle in the 2D overview. Selecting a preplaced record can follow its stored chart pointer, and a catalog can expose named charts, but a bare viewport/pixel does not recover a discarded latent distinction. Training-derived overview footprints are descriptive metadata, not authoritative membership rules for unseen records. Report chart footprint overlap/fragmentation and the number of chart choices presented by a viewport. If the required interaction is one unique detail chart for every overview rectangle, this architecture has not yet supplied that contract; improving the overview or accepting multiple chart choices is additional work.

Mathematical pointwise independence is insufficient for exact machine-level parity. Qualify singleton, reversed/mixed batches, reload, old-point and duplicate-vector outputs. Export no training-time statistics that update at inference. If batched kernels break required byte parity, use a fixed-shape per-record reference kernel and charge its throughput cost.

## 3. Minimal architecture: approximately 0.70M new parameters

Use a new pointwise MLP, `768→512→512→32`, with SiLU on hidden layers and a linear final layer. It has **672,800 parameters**. Its task is source-relation geometry, not regression to the overview. A prototype router has `centers[16,32]`, `bias[16]`: 528 parameters. A shared decoder concatenates `z[32]` with `chart_embedding[16]` and uses `48→128→128→d`, with SiLU hidden layers. Sixteen chart embeddings add 256 parameters. All charts share the decoder weights, but their conditioned functions differ.

| New component | 2D parameters | 3D parameters |
|---|---:|---:|
| Encoder | 672,800 | 672,800 |
| Prototype router | 528 | 528 |
| Shared decoder | 23,042 | 23,171 |
| Chart embeddings | 256 | 256 |
| **New total** | **696,626** | **696,755** |

The 2D new weights occupy **2,786,504 bytes (2.66 MiB)** in FP32. With a retained 3,545,346-parameter small 2D overview, the two networks total **4,241,972 parameters; 16,967,888 bytes (16.18 MiB)**. Add tiny frozen temperature/frame/statistic buffers and the upstream preprocessing. MONET's existing 1536→768 FP32 PCA matrix alone is 4.5 MiB, plus its mean/metadata. Exact exported bytes, not these algebraic counts, govern serving accounting.

Approximate dense arithmetic for one new point and one chart is **1.39 MFLOPs** for the new path plus **7.08 MFLOPs** for the retained overview, excluding activations, normalization, preprocessing and memory movement. A second chart costs another approximately 0.046 MFLOPs after reusing z. Prototype routing is O(Km), decoder evaluation O(s P_decoder), and total placement is O(P_encoder+K m+s P_decoder), independent of corpus size. No sparse-kernel speedup is assumed at K=16.

For an FP32 Adam implementation, weights, gradients and two moments require approximately `16P` bytes: **11.15 MB** for all new minimal parameters, plus the frozen parent's 14.18 MB. Feature batches, activations, sampler state, graph and code caches are additional. A frozen-code decoder stage can discard the encoder's optimizer state. These are training-state arithmetic estimates, not peak VRAM measurements.

Minimal training is deliberately staged:

1. Train the code on all permitted support IDs using weighted original source positives and 16 uniform negatives, with the sampled ranking loss in `math.md`. A starting numerical recipe is Adam `1e-3`, `τ_z=1`, and `0.01` mean/variance regularization targeting code coordinate variance `1/m`. It is a candidate recipe to freeze after numerical calibration, not an optimized prescription.
2. Freeze the encoder. Cache its training codes, initialize 16 prototypes from separated training seeds, and train coassignment/soft balance/confidence. Starting weights are `λ_b=K²`, `λ_h=0.01`, `ε=1e-8`; calibrate t from the median nearest-prototype squared distance on a fixed training panel and freeze it. Hardening and payload validation are separate from minimizing this surrogate.
3. Freeze router, names and membership. Train one chart-conditioned decoder on retained within-chart original source edges with declared within-chart negatives. Start chart frames from root-coordinate regression, then remove that regression loss; do not constrain detail to a small parent residual. Use the same frozen kernel and positive/negative weighting across atlas controls.
4. Fit frame transforms on training IDs and freeze every artifact. Heldout references and queries then use only the exported functions.

Every code and chart fit cycles anchor IDs before repeating them, rather than relying on a tiny cached teacher roster. Count distinct positively supervised IDs, unique positive edges, chart memberships, cumulative pair events and per-chart exposure. If routing excludes all positive edges of an ID, do not count it as positively trained local geometry.

No local coordinate teacher is required. If direct relation fitting fails, a bounded training-only free-coordinate fit can diagnose attainability on one fixed window; it remains T/fitted evidence, not an unseen projector or an automatic target replacement.

```python
for anchor_ids in cycled_support_batches:
    positive_ids = sample_original_graph(anchor_ids)
    negative_ids = sample_declared_uniform_negatives(anchor_ids)
    update_encoder(L_code(anchor_ids, positive_ids, negative_ids))
freeze(encoder)
z_train = stream_encode_training_support()
fit_router(z_train, original_edges, coverage_balance_objective)
freeze(router)
memberships = top_s(router(z_train))
chart_edges, chart_mass = split_and_debias_original_edges(memberships)
for step in decoder_schedule:
    c = sample_chart_proportional_to(chart_mass)
    i, j = sample_chart_positive(chart_edges[c])
    n = sample_uniform_training_member(c)
    update_shared_decoder(local_relation_loss(i, j, n, c))
freeze(decoder, training_only_frame_transforms)
```

A production sampler vectorizes different c values in one step and keeps the same weighting; the pseudocode describes the estimand rather than prescribing one-chart minibatches. The conditional negative sampler and edge splitting operate on training data only.

## 4. Full architecture: 64D geometry, reusable 3D charts, late joint training

The more ambitious model uses the current small residual-bottleneck shape with SiLU: `768→1024→768`, two residual `768→768` blocks, `768→1024→64`. The code encoder has **3,608,896 parameters**. Keep **K=16**, avoiding an expert-count explanation.

The shared local decoder is `64→256→256→3`. Each chart stores two layers of FiLM scale/shift (1024 values) and one rank-4 adapter `U_c[256,4] V_c[4,256]` on the middle layer. Router centers/biases are `[16,64]`/`[16]`. Total new parameters are **3,742,291**: 3,608,896 encoder + 83,203 decoder + 16,384 FiLM + 32,768 adapters + 1,040 router. New FP32 payload is **14,969,164 bytes (14.28 MiB)**; including the small 2D overview gives **29,150,548 bytes (27.80 MiB)** before preprocessing and small buffers. One-chart new-path arithmetic is approximately 7.38 MFLOPs, or 14.46 MFLOPs including the overview.

The corresponding FP32 Adam parameter/gradient/moment payload is **59.88 MB** for the new model, before activations and the frozen overview. A 2M×64 FP32 staged code cache is **512 MB**, reconstructible and training-only. Full-code caching is not required during the joint phases.

This sharing is a statistical hypothesis: many windows may reuse nonlinear geometry features, with a small chart-specific deformation. A fully independent 16-decoder control uses about 1.33M decoder parameters versus about 0.132M here, while evaluating only one decoder per point. If the shared model underfits fitted local geometry, independent charts may be preferable despite their larger state.

**Hypernetworks are optional, not automatically economical.** A static 32→64→1024 FiLM generator plus 16×32 chart embeddings uses 69,184 parameters to produce only 16,384 independent coefficients. At this K, direct storage wins. A low-rank generator becomes interesting only with many related chart/scale descriptors; materialize generated weights once when freezing and include the compiled state. Dynamic per-query weight generation would add cost without helping the named-chart contract. This is a concrete reason not to add a hypernetwork to the first screen. [HyperNetworks](https://arxiv.org/pdf/1609.09106).

Compare staged training against **late joint training**: both share initial coarse training. In the joint half, alternate blocks of code/chart updates and coverage-router updates, preserving the global source-code objective. Recompute training memberships only at registered block boundaries and log reassignment. Geometry gradients do not directly reward the router for dropping hard examples. Finally freeze code/router and polish the decoder for the last 25% of the second half. This reduces moving-target exposure; it does not establish convergence. The staged control freezes the code/router throughout the same decoder-training half.

At release, both models satisfy A. The full design makes no claim that a 2D-root→3D-chart transition is an invertible frame change. Compare stable IDs, local neighborhoods, camera/frame displacement and chart-to-chart 3D alignment separately.

## 5. Hard charts versus partition-of-unity output

Hard chart names are the recommended initial contract. Top-two membership is an overlap/loading option, not an instruction to average coordinates. When a query switches charts, evaluate both positions and report displacement and neighbor turnover. A frozen low-margin policy may select the root, but fallback frequency, coverage, payload and lost local detail must all count.

PoU output is a possible **separate F branch** only if experts share one meaningful global target/gauge and are trained against full-eligible-population source relations. A smooth weighted average can otherwise collapse good but oppositely oriented charts. Even correctly aligned teachers can disagree in local distance ratios. Hard top-k softmax is not generally continuous at expert switches. The Jacobian and counterexamples are in [math.md](math.md).

An optional seam intervention would fit transition maps on shared training points and penalize disagreement only in actual overlaps. It must constrain scale/collapse and retain local fidelity; reducing discrepancy between two bad charts is not success. The original P4 agreement loss moved discrepancy by only 8.33%, so seam loss is not a prerequisite for this routing investigation and receives no automatic sweep. The staged affine-coordination literature supplies a diagnostic baseline, not a guarantee that all charts admit one global Euclidean metric. [Teh–Roweis](https://papers.nips.cc/paper/2180-automatic-alignment-of-local-representations.pdf), [Brand](https://papers.nips.cc/paper/2002/file/8929c70f8d710e412d38da624b21c3c8-Paper.pdf).

## 6. How this confronts the measured failures

| Existing evidence | Changed assumption | Still unresolved / falsifier |
|---|---|---|
| P4: 16 frozen source prototypes, about 410K trainable parameters, 8,192 updates, full eligibility; negligible recall gains and small deformation | Learn source-informed coarse geometry/router; permit named charts and local negative populations; train all allowed support IDs at meaningful exposure | If matched fixed-window geometry remains unchanged, the new local decoder failed. More charts would not answer that failure. |
| Round-2 local teachers improve local fitted neighborhoods but lose globally; coordinate students nearly attain error floors | No averaging of context coordinates; explicit named output and direct source relations | A named chart can still have a poor unseen projector, or harmful outside competition within its own window. |
| Native atlas: local geometry gains coexist with roughly 50% coverage ceilings | Router explicitly targets edge retention, with strong overview/PCA controls | If higher coverage costs disproportionate payload, there is no routing gain at the intended operating point. |
| Native atlas insertion requires 192 MiB support and exhaustive lookup; measured singleton request medians about 106/171 ms | New placement uses only neural/code/router weights and preprocessing | Decoder approximation may be worse; FLOPs are not measured latency. Include cold load and root/PCA costs. |
| Width improves some MONET quality but last ReLU creates an exact collision group | New code uses SiLU and a linear output; track code and chart collisions/effective rank | This avoids one activation mechanism, not output crowding, all collapse, or the inherited root's defects. |
| MONET native 3D improves clean1M B15 by 3.237 pp at full work | Full local design permits 3D; compare its contract separately | At the snapshot, dense clean MONET B250 is 5.833%→9.681% at 69,722,800 references, still poor tight resolution; OpenAlex paired native-3D result is not yet in the report. Do not generalize across them. |
| First-batch medium MONET 2D B250: 62.819% at clean1M→6.725% at clean69.7M | Explicitly measure density growth inside frozen atlas windows | Fixed K makes each window grow with population. Routing does not solve arbitrary density. These medium numbers are distinct from the later small-body 2D/3D density comparison. |
| October 30 fitted-window t-SNE uses 32D much better than 2D; tested UMAP barely uses added dimension | Test hidden-code usefulness independently of local 2D/3D utility | The diagnostic is bounded/transductive OpenAlex evidence. It is neither a neural transfer result nor a 2D impossibility theorem. |

Inherited encoder/PCA exposure remains present. “Unseen” means excluded from basemap fitting under the frozen family roles, not unseen by the upstream encoder or historical MONET PCA. All reused parent training support counts as training information even if its cost is inherited.

## 7. Proposed two-hour initial experiment card

**Question:** at fixed 16-chart identity budget and comparable payload, does source-trained 32D geometry improve unseen window coverage, and does local coordinate learning add benefit beyond filtering?

Use **OpenAlex first**, because its existing overview-window coverage leaves more unresolved exclusion and the newest crowding diagnostic is in that space. Use a registered A1M support/graph, the A1M small frozen overview, existing family-disjoint development queries and the same clean1M reference truth. Reuse only artifacts whose exact population/graph roles match. A 262,144-reference checkpoint is permitted for mechanism/cost but cannot replace the clean1M result. Confirmation remains sealed.

**Routing controls:** (R0) the retained overview's balanced spatial tree; (R1) graph-trained prototypes on fixed root2 coordinates; (R2) the same prototype family on training-only PCA32; (R3) the same family on the learned32 code. R1–R3 have K=16, the same coassignment/balance training schedule and top-s policy. R0 is a no-new-training strong structural baseline. Plot full mean/p95/p99 payload and C rather than hiding imbalance behind nominal K. A graph-trained 768D prototype router is a useful cheap auxiliary if the calibration budget permits; it would test whether compression itself is needed.

**Geometry controls:** for R2/R3 use the **same frozen learned32 feature code** and decoder shape, separately trained for each router. This isolates membership/target differences from a changed decoder input. A third chart head uses **PCA32 features under the identical R2 memberships**, testing whether learned features add anything after routing. Score the root coordinates inside each exact window first; then its local coordinates. Add a flat learned32→2D decoder with full eligibility and the same declared direct source objective; use the same decoder shape with a constant chart embedding. These are four decoder fits total. The retained root with all references remains the incumbent. R0/R1 need no chart fit to act as routing/unchanged-coordinate controls.

Each trainable stage has registered checkpoints at 40,960 and 81,920 successful updates, 1,024 positive anchors per step (83,886,080 anchor events per full stage), with complete support cycling. Prototype training uses cached codes; it is not counted as new unique source records. A code checkpoint needs all 1M IDs positively exposed, and every chart fit reports its actual surviving unique IDs/edges. Initial root-coordinate initialization, routing and feature passes are charged. Equal events do not mean equal floating-point work, so retain both equal-work checkpoints and measured cost.

| Stage | GPU-stage-hour planning cap |
|---|---:|
| Qualification and cost pilot | 0.15 |
| Code pretraining and cached-code router fits | 0.45 |
| Three chart decoders plus flat decoder | 0.60 |
| Projection and direct source-truth profiles | 0.50 |
| One diagnostic/failure allowance | 0.30 |
| **Total initial cap** | **2.00** |

These are **forecasts**, not measurements. The historical full small-body 650,874-update fit took about 67 minutes, while the new minimal encoder has about one fifth the parameters. That supports a bounded pilot, not a promised speed. Admit the complete registered roster only after measured throughput and exact-truth reuse establish it fits. If it does not, stop at a declared mechanism-only endpoint rather than quietly reducing supervision or labeling it a completed quality comparison.

Planning companion bounds: 16 CPU-core hours for future preparation/evaluation, 1 GiB new retained artifacts, selector-backed existing inputs, one reconstructible 128 MB FP32 code cache, no new full embedding copy. A 1M×768 FP32 source matrix would be 3.072 GB and is not free state; stream or reuse qualified storage. Source graph bytes depend on representation, approximately 120 MB for 15M target-ID/weight pairs before extra source IDs. CPU budget may require reuse of existing exact truth and streaming ranks; otherwise forecast again.

**Prospective mechanism threshold:** reduce excluded mass `(1−C)` by at least 10% relative to the prespecified R0/R1/R2 control frontier, while mean payload is within 5% and p95 within 10%. If no points meet the payload band, report a frontier/tradeoff, not a pass. Register all three candidate-minus-control contrasts with family adjustment; a useful learned-routing claim must beat every nondominated eligible control, not just the weakest. Hard coverage and unseen load, not soft routing loss, decide this claim.

This tests the **learned32 routing package**, not dimension in isolation: the inherited root had a different objective and training history. A matched `768→512→512→2` coarse encoder with the same code objective would isolate the hidden-width question more directly. It is the preferred use of the one bounded diagnostic allowance if learned32 helps but an objective/work explanation remains live; if its measured complete cost does not fit, dimension attribution stays unresolved. PCA32 tests whether learning the geometry is needed, while this learned2 comparison tests whether more coarse coordinates are needed.

**Local utility threshold:** local minus unchanged-root-at-identical-membership B15 at least +0.5 pp, with B250/B2000, tails and source-distance excess retained; proposed broad harm allowance is −0.5 pp on B250/B2000. Also compare the entire A pipeline against root-all. These are exploratory investigation margins to freeze prospectively, not deployment adequacy. A geometry gain that does not beat root-all can remain a scoped mechanism result.

## 8. Conditional four-hour deeper card

Spend up to **four additional GPU-stage hours**, not four per dataset, only if the first screen identifies a specific uncertainty worth resolving. Default question: **does late joint training improve the useful coverage/geometry frontier over staged training after support and capacity increase?** Use the full 64D/3D K=16 architecture, 2M support in each space where registered roles permit, and a staged/joint pair per space. Both arms share the first 161,551 coarse-training updates and receive 161,551 second-half updates; retain an equal-compute checkpoint because frozen-code decoder training is cheaper than joint training. Sharing a checkpoint saves cost but is not independent replication.

Forecast: up to 2.8 hours for complete training stages and cached router work, 0.7 projection/evaluation, 0.2 qualification, 0.3 failure/diagnostic allowance. Basis is the measured small-body stage scaled to the new approximately 3.74M-parameter active model: two shared coarse half-horizons plus four second-half branches, totaling 969,306 successful updates across the roster, with cheaper cached-code updates in staged branches and extra routing/decoder overhead in joint branches. Only a measured pilot can admit it. If a complete two-space pair does not fit, choose one space before quality outcomes and record the other as resource-limited. Retain a full 1M reference comparison and, if the separately forecast evaluation fits, a fixed-coordinate 4M tier with current versus original1M source targets. A full-catalog atlas claim is not promised.

An alternative deeper allocation may instead test shared versus independent decoders if the initial failure is fitted undercapacity, or one overlap/seam intervention if coverage and local detail work but transitions fail. **Choose one discrimination prospectively, not all three.** Joint training is not worth spending on if PCA routing explains the gain and shared charts already fit adequately.

This track requests **2 hours initially, up to 6 total if selected**, or at most 12.5% of the portfolio's 48 future GPU-stage hours. Eight two-hour screens consume 16 hours; only selected deeper studies should receive the remaining budget. The full architecture is an implementable option, not a request to run an exhaustive dimension/chart/seed/sampler grid. Companion deeper planning bounds: 24 CPU-core hours and 1.5 GiB retained, subject to the coordinator's aggregate caps and actual artifact reuse.

## 9. Required outputs, serving costs and decision limits

Use exact full-eligible source truth, complete source/map boundary ties and fixed identities. Retain B15/B250/B2000 and 0.01%/0.1%/1% of **full R**, actual clipped integer budgets, C, excluded mass, eligible-missed mass, conditional recovery including C=0, zero fractions, inverse-recovery budgets including unreachable values, source-distance excess and cohort tails. Keep fitted-query/fitted-reference, unseen-query/fitted-reference and unseen-query/unseen-reference panels distinct. Query-family intervals are conditional on these fixed fits; they do not estimate seed, partition or support-draw robustness.

Routing and geometry need separate boundary cohorts. Freeze common cohorts from the parent/source controls before candidate outcomes. Also report candidate-specific margin/load cohorts descriptively. Measure same-point cross-chart disagreement, parent→child displacement, neighbor turnover, shared-source-edge losses, per-chart collisions/occupancy and overlap-cycle residuals. Small-panel RNX/trustworthiness/continuity carry their actual panel size; there is no global RNX for concatenated unrelated chart coordinates.

Serve new points without source anchors. Time the complete preprocessing→overview→code→route→chart pipeline, cold and warm, singleton and batches 32/256/1024, including model load and transfers. Separately count map record loading/search/rendering. With top-two preplaced memberships, an illustrative FP32 cache is **40 MB/million for 2D charts** or **48 MB/million for 3D charts**: shared uint64 record IDs and 2D root coordinates, plus two chart posting entries each containing a uint32 row index and d floats. Extra membership tables/indexes/serialization add bytes. Chart postings replace the implicit fiction that “only two coordinates per record” describe atlas storage. No hidden-code corpus cache is required at serving.

At K=16, balanced top-one windows still contain roughly R/16 records; top-two memberships roughly double stored chart payload. At 100M this is millions of records per chart. A later hierarchy would require more named charts, training support per chart, state and transitions; the present study cannot certify that scaling by assertion.

Report four decisions: validity, mechanism, utility and promotion. Promotion is not assessed. Stop the unchanged recipe if both registered exposure checkpoints exclude the useful mechanism effect and adequate fitted exposure is verified. A loss reduction without source improvement is surrogate mismatch. Good fitted charts with poor unseen placement justify one bounded generalization diagnostic, not an expert-count sweep. A partial roster or insufficient learning horizon remains resource-limited/inconclusive.

## 10. Adversarial case and the next discriminating observation

The design could fail because the source graph has no balanced low-cut partition, because 32D training learns no useful coarse geometry beyond PCA, because hardening destroys soft coassignment, because support coverage is too sparse, because shared experts cannot represent unrelated local geometries, or because the local neighborhoods themselves require far more than three dimensions. The simplex construction in `math.md` makes the routing ceiling explicit. The folded-sheet toy establishes only that a hidden coordinate can sometimes improve routing; it does not show these corpora have that structure.

The cheapest observation that would explain away the proposal is **PCA32 matching learned32 coverage at the same payload, and unchanged root coordinates matching local-chart retrieval inside those windows**. Then a new neural atlas has added cost without a demonstrated mechanism. Conversely, learned32 coverage improvement plus a separate fixed-membership geometry gain would justify the deeper staged/joint comparison. A successful source-code retrieval diagnostic alone would not.

The 48-hour portfolio can remain inconclusive even after all proposed caps are spent: the models may still be improving, rare cohorts may lack support, full-density quality may remain unmeasured, and single-fit query intervals cannot show architecture robustness. The contribution of this track is a bounded causal test of a plausible route to reusable windows, with those limits preserved.
