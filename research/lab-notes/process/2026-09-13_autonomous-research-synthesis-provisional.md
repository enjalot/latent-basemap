# Autonomous basemap research — provisional synthesis

**Machine:** GSV. **As of:** 2026-09-13T22:51:34.739052+00:00. **Status:** research still active; this is not the final window report. The original mandate began September 12 at01:52:44 UTC; subsequent owner extensions govern work through September13 at23:50:55 UTC. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/`; [research articles](http://gsv.local:5194/explorations); [measurement article](http://gsv.local:5194/explorations-measuring-quality).

The clearest improvements are a milder local-scale kernel in3D and a different negative-sampling continuation policy at2M training support. Both survived new-query tests against a250K reference. Neither establishes that tight neighborhoods remain reliable across103.8M mapped points. The reference-density measurements are the strongest limit on a broad quality claim.

## What has held up, and where it stops

| Research branch | Evidence | Current limit |
| --- | --- | --- |
| Half-strength local scale in3D | Card023 development pass; Card031 fresh complementary-query confirmation passes. Radius correlation +.08192 and B250 recall +.00570 versus ordinary2M in that fresh test. | Same trained heads and250K reference. The4M development pass033 failed fresh sparse-recall guards037. |
| Uniform-negative continuation policy | Card075 development AUC +.01705; fresh queries077 +.01348, with positive paired intervals and all required guards. | Fresh-query confirmation uses one pair. Card090’s two added continuation seeds both improve overlap, but one misses the required .01 gain; the combined replication gate fails. The4M transfer076 fails parent-radius retention. The contrast includes sampler, negative base weight and RNG effects. |
| Source-aware bounded coordinate updates | Card051 fresh-image confirmation passes: arriving B250 +.00935 versus frozen, with old-coordinate displacement capped and retention guards met. | The cap is an explicit output policy; source metadata proxies arrival status. This is not a learned guarantee for arbitrary unseen points. |
| Full-reference browsing | Card078 projects the fixed heads over103.8M rows; Card087 measures actual returned-neighbor encoder distances. | At full density, tight-budget retrieval remains weak. Candidate improvements are not proof that the map replaces embedding-space retrieval. |

Fresh queries, new training seeds, larger training support and a larger reference corpus answer different questions. None can substitute for the others. A passing retention guard is a stated point-margin screen, not a statistical proof of equivalence. On Card075’s development panel, uniform also lowered radius correlation by .00563 versus ranked (secondary 95% interval [−.01107, −.00043]). Its .01 point-loss guard passed, but the interval includes losses beyond that margin. This is not a claim that the same radius loss was established on the fresh Card077 queries.

## What we learned about bands and moving points

We can identify and inspect candidate connectors programmatically, but several phenomena can look similar on screen.

- **Some thin connections have strong encoder-neighbor support.** A selected gym connector remained elongated across existing heads and had high coarse-budget recall. A band detector based on straight-probe support missed its sampled core. The extraction now distinguishes core bins from denser flanking groups and can abstain when a selected window contains no qualifying connector. These are deliberately selected examples, not a census or semantic-error rate.
- **Exact output collapse is a separate diagnosed mechanism.** Some points share the output bias when all final hidden activations are inactive. Targeted repairs can expose retained preactivation information. A new-query repair passed at250K reference, but Card066's full-reference gains were below its practical threshold. The mechanism was rare in the modern full-corpus heads: Card078 counted145,34 and15 exact inactive outputs among103.8M points for original, ranked and uniform heads. That does not count every narrow band or other form of compression.
- **Local clouds can be flattened without being exactly collapsed.** Across900 fixed queries and their exact encoder neighbors, mapped clouds were strongly concentrated along one direction. The paired12M-minus6M concentration intervals included zero on that panel. We therefore have not established that training size alone explains the owner's observation of fewer bands in the12M map. Existing heads also differ in recipes and training histories.
- **Crowding changes which points win a fixed inspection budget.** A point can have a reasonable local placement while many other corpus points compete for nearby map positions. This is distinct from coordinates moving under fine-tuning, and it must be measured with the actual reference population.

The derivative diagnosis adds a practical limit: on the six numerically admitted 3D heads, a local linear approximation had mean relative error about 0.075–0.093 at 1% of the observed encoder-neighbor displacement, rising to 1.13–1.27 at the full displacement. Small-step sensitivity is therefore insufficient to predict the whole move between actual neighbors. This diagnostic follows 15 query-to-neighbor directions; it is not the same statistic as the 16-point centered cloud above. The excluded 2D heads failed the unchanged coordinate-fidelity check, so this result must not be extended to them.

Fixed-output population experiments also showed why coordinate stability and neighborhood stability differ. In Card042, moving only Chinese outputs reduced Vietnamese B2000 recall by .01756 while Vietnamese query coordinates stayed fixed. Recovering true Chinese neighbors fell while non-Chinese truth recovery improved. This isolates an effect of relocating one population in the evaluated maps; it does not separately identify each moved neighbor versus all its competitors, or establish a semantic error.

Qualitative examples help interpret the images in a connector. They do not yet establish whether the original embedding space represents semantic indecision, or whether every visible bridge is a2D topology limitation. The selected gym example cautions against treating every connection as an error.

The literature covers relevant parts of this problem. The original [t-SNE paper, section 3.2](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf), explains crowding as a mismatch between the space available for moderately distant neighbors in different dimensions. That is a geometric reason to expect distortion, not a diagnosis of each connector in our maps. [Classes are not Clusters](https://arxiv.org/abs/2308.00278) shows why label separation cannot be assumed to represent the original geometry. [Necessary but not Sufficient](https://diglib.eg.org/items/ade3539c-d3a4-4cf9-857a-d64c26cf6ac6) constructs misleading visual patterns with competitive projection scores. Together these support our use of complementary metrics and fixed-identity visual inspection. They do not establish that the observed 12M-versus-smaller-head difference is caused by training size or semantic ambiguity.

## Why the measurement pass changed the research

The fixed250-point inspection budget and a budget proportional to corpus size give very different impressions. For the uniform2M head in Card078, B250 recall went from **.7633 at250K reference to .0803 at103.8M**. Inspecting0.1% of the full corpus recovered **.8487**, but that means inspecting about104,000 points. These are different user tasks. Encoder truth was recomputed separately at each reference tier, so the density curve combines increased map competition with changes in the target encoder-neighbor set.

Poor exact-ID recall also cannot simply be dismissed as a near-tie issue. At full density, Card087's uniform head returned direct map neighbors with a pooled encoder-distance ratio **1.6227** relative to the true neighbors. Encoder reranking the nearest250 map candidates reduced it to **1.2366**. Only **18.0%** of those reranked15 fell within a5% allowance beyond the query's true15th-neighbor distance. That allowance is descriptive, not a human semantic-equivalence threshold. Maps beat random candidates, but their local candidate coverage is still limited. Reranking requires embedding access. These are normalized encoder chord distances remeasured in FP64 against retained FP32-search truth, not a new exhaustive FP64 ranking.

We now report multiscale co-ranking overlap, fixed and fractional inspection budgets, trustworthiness/continuity, local-radius agreement, global distance correlation, source and sparse-region breakdowns, and coordinate movement where relevant. No one metric is a substitute for the task. The literature review and rescores did not retroactively relax historical pass/fail thresholds.

| Measurement | Question it answers | What it cannot establish |
| --- | --- | --- |
| Recall at a fixed inspection budget | How many of the true encoder neighbors can a user recover among this many nearby map points? | Performance at a larger reference population, or semantic correctness of the encoder neighbors. |
| Recall at a corpus fraction | How much recovery follows when inspection work grows with the corpus? | That the required inspection workload remains practical. |
| Multiscale co-ranking overlap | How much neighborhood ordering survives over the stated range of scales? | That every source or sparse region is preserved. |
| Trustworthiness and continuity | How severely false neighbors enter and true neighbors leave the map neighborhood. | Global geometry or stable coordinates after updates. |
| Radius agreement and fitted stress | How local scale or pairwise distances relate across spaces under the declared normalization. | Reliable tight neighborhoods; a random control can look better on fitted stress. |
| Paired query intervals and seed replication | Uncertainty on a fixed evaluation panel, and observed sensitivity to the tested continuation seeds. | Population-level training robustness from two seeds or correction for all adaptive experiment selection. |

## Useful negatives and tradeoffs

The negative results narrowed the hypotheses rather than proving entire method families ineffective:

- A covariance floor reduced excessively thin clouds by13.7%, but missed the25% primary requirement and lost continuity/sparse quality (022).
- Learned contrastive normalization improved recall but failed a continuity guard (024); the grouped InfoNCE recipe lost tight-budget recall despite improving continuity (034).
- A compact head projected about3.11× faster in the registered warm benchmark, but failed recall guards even with extra training (038). That speed excludes loading, normalization and disk I/O.
- PCA initialization, global auxiliary losses and compressed higher-dimensional readouts did not yield the required overall quality balance in the tested recipes. This does not establish an intrinsic dimension for the corpus.
- Directed positive-membership weighting had no established primary gain (086). Broader positive support likewise missed its primary (088), despite a secondary local-radius gain of+.016915. Its secondary intervals are unadjusted and do not rescue the decision.

## A separate text-pipeline finding

A multilingual tokenizer round-trip diagnostic showed that text formatting can substantially change some Chinese and Japanese embeddings. The baseline was stored text of unverified raw-document provenance; this does not measure damage relative to confirmed originals. We built a separate character-offset chunking utility to preserve text inside selected spans, with document/span provenance and atomic output. Existing corpora and production chunking were not replaced. Retrieval benefit still requires matched original-document re-embedding and a retrieval evaluation; removing spaces is not a general repair for lost text.

## Work still in flight

Card089 found no established benefit from favoring reciprocal encoder-neighbor pairs: AUC versus all-one weighting +.000301, paired95% interval[-.001361,+.001870]; versus the equal-count rank control -.000997, interval[-.002709,+.000732]. All three primary requirements fail,52 retention guards pass. Actual exposure and both60K endpoints validated;2,992 independent numerical checks passed. Both arms retained every edge. [Audited report](2026-09-13_card089-closeout-and091-preparation/card089-result.md).

Card090 completed all four fixed-parent continuations and passed its2,995-check independent numerical audit. Uniform-minus-ranked AUC improved by .00945 in seed43 (paired95% interval [.00725,.01162]) and .01170 in seed44 ([.00943,.01397]). All48 retention checks passed, but seed43 missed the required .01 gain: the rule requiring all27 conditions in both seeds therefore fails. This supports the effect’s direction in the two additional seeds without establishing the required magnitude in every seed. The observed mean/range is descriptive, not a training-population interval. It tests continuation randomness from one parent, not independent initialization or new-corpus generalization. [Audited report](2026-09-13_card090-seed-replication-result/card090-result.md).

The persistent watcher verifies actual GPU processes, both leases and log progress. CPU scoring and audit run separately with bounded resources. Failures, repairs and charged attempts remain recorded. Final accounting must distinguish settled occupancy from live reservations and from GPU compute utilization; the final window total is not yet known.

No public map default has been replaced. The remaining deliverable is the final synthesis after these outcomes and the extended window's settled accounting are reviewed.

## Evidence map

- [2M fresh scale confirmation](2026-09-12_card031-result.md) and [4M fresh sparse failure](2026-09-12_card037-result.md).
- [Negative-policy development and confirmation](2026-09-13_negative-policy-confirmation-and-full-corpus.md), [full-reference policy comparison](2026-09-13_full-reference-policy-and-weight-control.md), and [distance-aware quality](2026-09-13_distance-aware-map-quality.md).
- [Connector-core extraction](2026-09-12_band-axial-core.md), [fixed-query cloud geometry](2026-09-12_band-fullcloud-result.md), and [full-reference collapse repair](2026-09-13_card065-card066-closeout.md).
- [Source-aware stable-update confirmation](2026-09-12_card051-result.md), [text-format probe](2026-09-12_card045-result.md), and [preserved-character chunker](2026-09-12_card046-result.md).
- [Broader positive support closeout](2026-09-13_broader-positive-support-result.md) and [continuation-seed protocol and queue](2026-09-13_continuation-seed-replication.md).

The [source receipt](2026-09-13_autonomous-research-synthesis-provisional/source-receipt.json) records the reports read for this synthesis. Individual experiment reports retain the precise scope of each numerical audit and any subsequent corrections.

## Provisional accounting, snapshot20:39:08 UTC

Canonical charges36.2805hours include24.91minutes of open reservation. Excluding that reservation gives35.8652hours of settled recorded charges, with live time still to settle. Root reproduced the original snapshot byte hash from the unchanged ledger prefix and independently checked aggregate/per-card/reservation sums and transaction-ID uniqueness. Card055 entries labeled049 and Card062 entries labeled061 are reporting metadata discrepancies only; no debit changed. The authorized overlapping windows span45h58m11s, not48hours. These figures measure charged exclusive-stage occupancy, including setup and failed work, not GPU compute utilization. The [accounting synopsis](2026-09-13_autonomous-research-synthesis-provisional/extended-window-accounting-provisional-20260913T203908Z.md) retains the limits and per-card breakdown.

The feasibility review led to a prospective [Card091 CPU preparation protocol](2026-09-13_card089-closeout-and091-preparation/card091-full-reference-seeds.md): follow all four canonical090heads onto the same full-reference population regardless of090qualityPASS. Report the two seed contrasts separately, without query/seed pooling or a promotion gate. CPU implementations and corruption controls passed final source review; a durable conditional queue is installed. All four endpoints and device correctness checks passed. The first actual full-corpus time estimate exceeded both the card cap and joint deadline, so projection stopped before full outputs. A prospective correction made preflight use the production reader and retained the six original timing positions plus six fixed additions. A subsequent pre-device unloaded-service stop was preserved and repaired separately. All twelve fresh windows then passed, with an independently reproduced 1945.68-second estimate under unchanged limits. Full four-head projection is running; scoring and independent audit remain pending. This is not yet a full-corpus quality result.
