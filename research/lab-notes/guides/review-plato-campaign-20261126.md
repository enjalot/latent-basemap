# Review: Plato campaign plan (`plan-plato-campaign-20261126.md`)

Written 2026-11-26. Reviewed for three things: is the theory sound, is the execution correct, and does each GPU-hour buy learning. Checked against the literature notes `0313` to `0322` (not against the primary sources, most of which are days to weeks old) and against the files on `gsv`.

## Verdict

The plan has two experiments that are cheap, well-posed and directly useful (docking a second encoder onto a frozen map; how cross-encoder agreement changes with scale and room size), wrapped in a campaign three to five times larger than it needs to be. As written it would spend 36 GPU-hours. About 6 to 8 would buy most of what can be learned, if:

- P1 is run as a funnel (exact neighbor search first, map placement only for survivors) and loses four arms that are ill-defined or cannot fail;
- P2 gets the one control it is missing (the same encoder against itself with a different seed);
- P4 is taken out of this campaign;
- P5 is gated behind a one-hour test that needs no training.

There are also several places where a pass line cannot fail, a comparison is confounded, or an asset does not behave the way the plan assumes. They are listed below, most serious first within each section.

## What is right

- The guards carried over from local surgery: tables generated from files, settings files built by code, controls run first, hard stops.
- Reporting neighbor overlap across pool size and at proportional k, not only at fixed k and N = 1K.
- Judging docking by map-level neighbor scores, with two separate truths (the target encoder's neighbors and the arriving encoder's).
- Three owner gates.
- The asset inventory is accurate. Every path I checked exists with the stated shape, including `true-top.i32.npy` and `map/coords3d.f32.npy` under `hunt-monet`.

## P1. Docking

### Theory

1. **The scale arm tests nothing in cosine space.** Every embedding here is unit-normalised and every downstream step (centroid assignment, neighbor truth) uses cosine. After centring, rotating, scaling and adding the target mean, the vector has to be renormalised, and then a global scale only changes how much the target mean is mixed in. In *Plato's Key* scale mattered because the vector was patched into a residual stream where norm is read. `procrustes-lsq` against `procrustes-frob` should be dropped, or the plan must say where an unnormalised norm is consumed.

2. **Unequal dimensions are not a detail.** Three different situations are folded into "thin SVD":
   - arriving encoder narrower than the target (CLIP 512 into DINO PCA-768): the docked vectors live in a 512-d subspace of a space the target fills in all 768, so every docked row carries a systematic residual;
   - arriving encoder wider (Qwen3 1024, SigLIP 1152 into 768): the map is a projection and discards part of the arriving geometry, so the arriving encoder's own neighbors are not preserved;
   - equal width: a true rotation.
   The report needs to say which case each pair is, and the claim "a rotation preserves all pairwise cosines" holds only in the third.

3. **The 256-dimension knee is confounded.** Truncating one encoder to its top r components already costs neighbor quality with no second encoder involved. Without the single-encoder truncation curve (encoder A at rank r against A at full rank), the knee measures truncation plus docking and cannot be compared with the 74% figure. Add that curve; it is free.

4. **`relative-anchors` is not a docking method.** It puts both encoders in a third space of similarities to anchors. Vectors in that space cannot be placed on the frozen map's centroids, which live in encoder A's space. Either define a different task for it (build A's map in the relative space, which is a rebuild) or drop it.

5. **Chaining across unequal widths is arithmetic, not a finding.** A chain through a narrower middle encoder (SigLIP to CLIP to DINO) loses rank by construction. Six pairs times six chains is far more than the question needs. Keep two chains: one through a wider middle, one through a narrower.

6. **The most natural competitor is missing.** The map is produced by a network from embedding to position. The obvious alternative to "rotate B into A's space, then use A's placement" is "train a small network from B's embedding straight to A's map position on the anchor rows". That takes minutes and answers the practical question directly. A second alternative already exists in latent-scope: build B's own map and align the two maps with Procrustes in 3D. Without these two, a docking result has no reference point for "is this the cheapest way to keep coordinates stable".

7. **State the use case.** "A user with B embeddings queries A's world" and "we upgrade the map from A to B" are different. In the second, old rows stay where A put them and new rows arrive through B, so the test is a mixed population. The plan's two truths cover the first; the second is not set up.

### Execution

8. **`dock-plus-surgery`: one line cannot fail and the method may degenerate.** Surgery never moves existing rows or rooms (measured as 100% across four rounds), so "leaves at least 80% of A rooms unmoved" passes whatever happens. And surgery's novelty step keeps a new centroid when it beats the existing ones by a cosine margin of 0.033, tuned on native DINO rows. Docked rows carry a systematic residual, so most of them may count as novel and the "repair" becomes a rebuild. Before running it, compare the distribution of cosine to the nearest A centroid for docked and native rows. Replace the line with the share of docked rows that stay on existing centroids and the number of new rooms minted.

9. **What gets placed is not specified.** "Docked vectors are placed on A's frozen basemap" could mean 4,096 queries or the whole pool. With about 25 configurations, 8 directed pairs and 3 seeds this is the difference between minutes and the whole CPU budget.

10. **Seeds on anchor subsampling carry almost no variance** for a closed-form fit on 25K rows. Use one fit and a bootstrap over queries for intervals. Spend seeds where there is variance: e-means fits and maps.

11. **`wasserstein-procrustes` on 768 to 1,536 dimensions with 25K unpaired points** is known to be fragile without a good start, and a failure would not say much. The embedding-space method in the notes is vec2vec (`0315`), which is not in the plan. Move unpaired docking out of tranche A.

12. **Qwen3 truncation.** The stored Qwen3 embeddings use `max_seq` 512 with last-token pooling. Chunks are 500 tokens of a different tokenizer, so some will be truncated and pooled at the cut. P0 should count how many.

### Economics

Run P1 as a funnel:

- **Stage 1, seconds per configuration:** dock the 4,096 queries and search exactly in A's space on the GPU. No map. This separates docking error from map loss and ranks every arm, rank and anchor budget.
- **Stage 2:** map placement of queries for the best three arms and the controls.
- **Stage 3:** whole-pool docking, mixed-population scores, and surgery, for the single best arm, on 2M. The 19.3M run only if 2M passes.

That is about 1 to 1.5 GPU-hours and a few core-hours for the same decisions.

## P2. Scale horizon

### Theory

13. **The missing ceiling.** Two e-means fits on the *same* encoder with different seeds do not agree perfectly; at 1,800 rooms the agreement may be far below 1. Cross-encoder agreement is only interpretable as a fraction of that. Without it, the thresholds (ARI 0.45, NMI 0.60) are arbitrary and K* cannot be read. Add the same-encoder, different-seed fit at every K. It costs one extra fit per encoder.

14. **NMI rises with the number of clusters at finite N.** "The largest K with NMI at least 0.60" is biased toward large K. Use adjusted measures (ARI, AMI) only.

15. **The second K* criterion needs a chance level.** "At least 80% of B's 15 nearest inside A's room plus its 5 nearest rooms" is nearly automatic at 64 rooms, where six rooms are 9% of the map. Report it beside the mass covered by those six rooms and beside the same quantity for A's own neighbors.

16. **The NeoMME curve is not a reproduction of *Plato's Cave*.** That paper compares separately trained vision and language models. NeoMME is one model embedding both modalities, so its image-to-caption overlap measures the gap inside one contrastive model. To reproduce the paper, pair DINOv2 image vectors with Jina or Qwen3 embeddings of the same captions (the captions are identified in `ids.json`; embedding 250K takes minutes). Keep the NeoMME curve as a separate, correctly labelled line.

17. **Fixed-k decline with N is largely mechanical**, which the plan acknowledges by adding proportional k. Make proportional k the headline and fixed k the secondary reading, so the result is not reported as a collapse when it is partly a change of scale.

### Execution

18. **Permutation nulls at large N.** For neighbor overlap a permutation is a re-pairing of stored neighbor lists and is cheap. For CKA it is not: 200 permutations over 19.3M rows means 200 passes over tens of gigabytes. Above about 100K rows the null is effectively zero. Compute nulls on a subsample of at most 100K and say so.

19. **`p < 0.005` cannot be resolved with 200 permutations.** The smallest attainable value is 1/201 = 0.00498, so the P0 MONET check passes only with zero exceedances. Use 1,000 permutations there or a threshold of 0.01.

20. **Spectral maps on centroids are ill-posed** unless both graphs share nodes. Centroids differ per encoder. Use a shared sample of rows as the nodes.

21. **MST edge overlap is unstable** under small perturbations. Report the merge-hierarchy agreement as the main reading and edge overlap as secondary, on the 4,096-row sample only.

### Economics

Fit rooms for K* at one pool size per pair (the largest), not at every N. Keep the full N sweep for neighbor overlap only. That removes most of the e-means fits. About 1.5 to 2 GPU-hours.

## P3. SAEs and languages

22. **P3a is confounded by truncation.** `all-MiniLM-L6-v2` reads 256 word pieces (`sentence_bert_config.json`), so on 500-token chunks it sees about half of what Jina sees. Its SAE was also trained on 120-token chunk embeddings. A cross-model difference would mix encoder, text length and SAE training distribution. Use 120-token chunks for both encoders, or pair Jina with an encoder that reads the whole chunk and has an SAE (nomic; that SAE would need a small download).

23. **The P3a line (+1.0 point) has no noise estimate.** Give it a bootstrap interval over queries, and say which similarity is used on the sparse codes.

24. **P3c mixes language with topic.** FineWeb2's languages are not parallel corpora; their topic mixes differ. "Share of map neighbors in the same language" cannot be separated from "share on the same topics". The clean measurement is on parallel sentences: fit on one split, score retrieval on another. That needs FLORES or Tatoeba, which is a download in a tranche described as using data already on disk, and parallel sentences are much shorter than 500-token chunks, so a rotation fitted on them may not transfer to the chunk map. Scope P3c to the parallel-sentence measurement, list the download, and treat the 20-language chunk map as a description, not a test.

25. **P3b is nearly free** once P1 exists and is worth keeping.

About 0.5 GPU-hour.

## P4. LLM internals

26. **It does not answer a question this lab needs answered.** Every other experiment informs how maps are built or upgraded. P4 replicates a result about factual recall inside language models that was published one day before the plan, and extends it in speculative directions. The deliverable is an essay.

27. **The budget is too small by a wide margin.** Choosing the layer pair on validation data, as the source does, means a grid of donor and recipient layers. Ten depths by sixteen is 160 pairs; with about 1,300 validation facts that is roughly 200,000 patched forward passes per ordered model pair, and thirty ordered pairs. That alone exceeds the 10 GPU-hours P4 shares with P3. The "3 to 5 minutes per model" covers extraction only.

28. **The downloads exceed the ceiling and half the roster is gated.** The six named models come to about 50 GiB against a 45 GiB limit. Llama-3.2, Mistral-7B-v0.3 and Gemma-2 need accepted licences.

29. **Donor-free repair has no stated reason to work.** Pulling a failed key toward the mean of its neighbors assumes the failure is a displacement from a local cluster. Nothing in the notes supports that.

**Recommendation:** remove P4 from this campaign. If the owner wants it, give it its own plan, starting with a two-hour replication on three small ungated models at a fixed relative depth, to learn whether the pipeline reproduces before spending more.

## P5. Good-view text JEPA

30. **The plan's own second claim predicts this fails.** A joint map islands when a row's nearest neighbors in the other modality are further than its nearest in its own. A rotation leaves a residual that is specific to the modality; unless that residual is small beside within-modality neighbor distances at 100K rows, the two populations separate. *Plato's Cave* says fine cross-modal agreement falls to about 1% at scale. The pass bar (25% opposite-modality neighbors at k = 15) needs the opposite.

31. **The training set is at the bottom of the source's range.** The source trained on 145K to 940M captions and gives a scaling law. COCO's 113K images with five captions each sit at its small end. Before training anything, read the expected alignment at about 1M captions off that law. If it is below the existing encoders, the run cannot pass.

32. **The benchmark does not exist as described.** A text encoder trained on COCO captions can be evaluated on COCO-like images. COCO has about 123K images, of which 5K are the usual test split. The plan's joint maps of "50K to 250K matched pairs" point at the NeoMME pairs, which are MONET images, a different domain. Pool sizes and domain need to be made consistent.

33. **A zero-training test answers most of it.** Take captions that have images on disk, embed them with the strongest text encoders already cached (Qwen3, Jina), fit the best linear map onto DINOv2 with 100K pairs (rotation, and ridge as an upper bound), and measure opposite-modality neighbor share at 10K and 100K. If the best linear map from a strong encoder gives a few percent, a 109M model trained on 1M captions would need to be far better than every encoder tested, and the source's claim to that effect can be checked directly if its checkpoint is released. Check for a released checkpoint first; testing it costs half an hour.

34. **The bad-view control doubles the training cost.** Run it only if the good-view model passes.

**Recommendation:** gate P5 behind the one-hour test in point 33 and the scaling-law reading in point 31. Fund the 20 GPU-hours only if the test shows a linear map can interleave modalities at 100K at all.

## Cross-cutting

35. **Lines that cannot fail.** Besides the surgery line (point 8), several lines are "report X" and so are not lines. That is fine for exploration, but the plan should label which experiments are tests with a decision and which are measurements, and not call both "pre-registered decision lines".

36. **Docking lines are fractions of a native score, with no intrinsic ceiling.** How well B's rows can be found among A's neighbors is bounded by how much the two encoders agree at all. Report the raw agreement of the two encoders' exact neighbor lists first; it is the context for every docking number.

37. **The frame.** The notes are written as if the literature has established these claims. Several are from single recent sources, one a blog post a day old. The plan inherits that confidence ("proved", "provably"). The experiments should be framed as tests of whether those claims hold on our data, with the plain expectation that some will not.

## Suggested shape

| Step | What | GPU-h | Decision it informs |
| --- | --- | ---: | --- |
| P0 | Audit and self-tests as planned, plus: raw neighbor agreement between each encoder pair; share of Qwen3 chunks truncated; cosine-to-nearest-centroid for a first docked sample | 0.3 | whether the rest is well-posed |
| P1 | Funnel (exact search, then map, then whole pool for one arm). Arms: rotation, rank curve with single-encoder truncation baseline, ridge, whitened, direct regression to map position, map-level Procrustes of a native B map, two chains, surgery with the corrected line. Text pair and the vision triangle on 2M; 19.3M only if 2M passes | 1.5 | is docking a way to upgrade a map and keep its coordinates |
| P2 | Neighbor overlap across N with proportional k as headline; room agreement with the same-encoder seed ceiling at the largest N; separate-model image and caption curve; spectral and tree measures on a shared sample | 2.0 | at what room count a shared atlas holds |
| P3b | Per-room agreement overlay | 0.1 | where encoders agree on the map |
| P3a | SAE against dense on 120-token chunks | 0.5 | whether SAE features are a better common language |
| P3c | Parallel-sentence measurement | 0.2 | how much language separation is removable |
| P5-pre | Linear-map ceiling for image and text at 10K and 100K with cached encoders; checkpoint check; scaling-law reading | 1.0 | whether P5 is worth 20 hours |
| **Total** | | **about 6** | |

Held for separate decisions: P4 (own plan), P5 training (after P5-pre), 19.3M docking (after 2M), unpaired docking.

---

# Addendum: source check and review of the rewrite (2026-11-26)

The first review was made against the literature notes. This addendum is from the primary sources, fetched and read on 2026-11-26, and from the rewritten plan (commit `0523377`). Where only part of a paper's HTML could be read verbatim, that is said.

## Do the sources exist and say what the notes say?

All of them exist, with the stated authors and dates, and every headline number in the notes that I checked matches.

| Note | Source | Checked | Result |
| --- | --- | --- | --- |
| `0313` | Hazy Research blog, 25 Nov 2026 | full page | Numbers match (41% transfer, 55% self-swap, 73% retained, 87% unpaired, 99% chains, 74% at 256 components, 56% / 18% dark memories). Blog post only; no paper, no code. |
| `0314` | arXiv 2610.39302 | abstract, intro, theorem sections verbatim; experiments partly by summary | Numbers match. Code at `github.com/galilai-group/prh-proof` (MIT). **No text-model checkpoint is released.** |
| `0316` | arXiv 2604.18572 v3 | abstract, intro, section 3.1, appendix F and G verbatim | Matches, with one thing the note leaves out (below). |
| `0318` | arXiv 2605.28870 | first half verbatim | Matches in direction; the paper's text gives no effect sizes (they are in figures). |
| `0173` | arXiv 2602.14486 v2 | first third verbatim | Calibration formula and conclusion match. |
| `0317` | arXiv 2609.27252 | first 40K characters verbatim | Matches. All results are at 1,024 samples. |
| `0319` | arXiv 2610.07168 | abstract and intro verbatim | Matches. Concerns language models' hidden states and synthetic grammars only. |

Not fetched: `0315`, `0320`, `0321`, `0322`, `0232` (older, well-known papers; the notes agree with what I know of them).

## What the primary sources change

**S1. *Plato's Cave* reports that proportional k is stable.** Figure 4's caption: "Mutual kNN alignment for k=n/100 is stable." The abstract: "To keep the alignment from collapsing as one scales up the data, k has to grow proportionally." The paper's own reading is "partial coarse agreement, not convergence". So the collapse is a fixed-k result, and the paper already contains the control. The plan's P2 uses 0.1% of N; the paper uses 1%. **Add k = N/100** so the result can be laid beside the paper's.

**S2. The three papers behind P2 do not tell one story.** The plan's framing (section 1) still reads "global H0 skeleton survival vs. fine-neighborhood collapse". What the sources say:
- `0173`: after calibration, *global spectral* measures largely lose their trend and *local neighborhoods* keep significant agreement. Its conclusion is that models converge to "shared local neighborhood relationships".
- `0317`: relational structure survives over metric geometry, *both* locally and globally; calibrated mutual k-NN and H0 overlap correlate at 0.968 across 204 pairs. All at 1,024 samples.
- `0316`: at fixed k, local agreement falls with pool size; at proportional k it holds.
None of them shows that a global skeleton survives while local structure dies. The shared-atlas idea rests on S1 (agreement holds at a fixed fraction of the data), and P2 is the first test of it at scale with rooms. State it that way.

**S3. The measure in `0317` is tree edge overlap.** Its H0 overlap is the shared share of minimum-spanning-tree edges. My point 21 asked for merge-hierarchy agreement as primary and edge overlap as secondary. To test the paper's claim, edge overlap is the faithful measure; keep the hierarchy correlation as ours. Report both, neither as primary.

**S4. The null for mutual k-NN is analytic.** `0173` gives its expectation under permutation as k/(n−1), and `0316` notes the chance correction is under 10⁻⁴ for n ≥ 10⁵. Permutations are not needed for neighbor overlap at any N; use the formula and a small permutation check at N = 1K to confirm the code.

**S5. The sparse-autoencoder claim was made under conditions P3a does not meet.** In `0318`:
- the authors trained the autoencoders themselves, with one recipe for every model (16,384 features; top-k of 32 for text), on the embeddings of the evaluation set;
- they compared sparse codes with dense vectors, not reconstructions;
- the metric is 10-neighbor overlap on random samples of 1,000;
- the wording is "typically higher … with few weak exceptions, which are predominantly for models over the same modality".
P3a compares two text encoders (the same-modality case the paper flags as the exception), using two production autoencoders of different sizes (49K and 98K) trained on different corpora, at a pool of 84K. A null result there could not be told apart from "our autoencoders differ". **Add a matched arm:** train a 16,384-feature top-32 autoencoder on the same 200K embeddings for each encoder (minutes each), and score at samples of 1,000 as the paper does and at the full pool. Then the production autoencoders can be read against a faithful replication.

**S6. The good-view theorem does not cover DINOv2, and the paper says nothing about the modality gap.** Theorem 1 requires the modalities to share one positive-pair distribution ("two observations of one scene"). By the paper's own definition DINOv2 is a bad-view model (two corruptions of one image), so docking into DINOv2 falls under the weaker bound (Theorem 2, misalignment bounded by kernel mismatch over an eigengap), not the exact rotation. The paper does not mention the modality gap, InfoNCE, joint embedding spaces or modality mixing; the original plan's "provably … without InfoNCE's inter-cone gap" was the note's extrapolation. Its largest evaluation pool is 5,000 pairs.

**S7. The numbers in `0314` already answer two of the three gate conditions in P5-pre.**
- The 109M model's score is 0.184 mutual 10-NN with DINOv2 at a pool of 1,024, after training on text for up to 940M web images. Qwen2.5-72B scores 0.154 on the same benchmark.
- The "42×" is: good views reach 0.109 with 21.6M training samples, where next-token prediction needs 900M. So at 21.6M samples the good-view model is *below* the large language models, and a model trained on about 1M captions (the original P5 design) would be lower still. Gate condition 2 fails on the paper's own figures.
- No checkpoint is released (GitHub releases empty; the Hugging Face organisation lists two video models). Gate condition 1 is moot.
- With the best published model at 18% mutual 10-NN in a pool of 1,024, and S1's fixed-k decline, 10% opposite-modality neighbors at k = 15 in a pool of 100K is not a plausible outcome.
The repo does ship `paper/runs.csv` (345 runs) and a Flickr30k quick start (text JEPA, expected retrieval R@1 about 0.25 against 0.13 for bad views). **So:** read the alignment-against-samples curve from `runs.csv` (no compute), and if a trained good-view model is wanted as an arm, run the repo's Flickr quick start (a small model on 145K captions), not a 20-hour design of our own.

**S8. `0313` and `0319` are about language-model hidden states.** Neither mentions embedding models. P1 (docking embedding encoders) and P3c (per-language rotation of one multilingual embedding model) are our own extrapolations. The rewrite's framing rule already treats them as hypotheses; the P3c citation should be described as an inspiration, not a test of that paper.

## The rewrite

It takes up all 37 points, and the structure is right: one gate, a funnel for P1, the seed ceiling in P2, P4 out, P5 reduced to a gate. The assets it newly depends on exist (`neomme-pairs-250k/pairs.parquet`: 250,000 rows; the 120-token chunk shard: 961,400 rows). Remaining issues:

1. **P5-pre is now mostly decided by S7.** Keep the ambient-space measurement (minutes: it gives the linear ceiling for image and text on our data, which is worth knowing for any multimodal map). Drop the joint 3D maps unless ambient opposite-modality share at 100K passes a few percent: six arms by two sizes by three seeds is 36 maps for a result the ambient number already determines. Replace gate conditions 1 and 2 with the `runs.csv` reading. About 0.3 GPU-hours, down from 1.0.

2. **P3a needs the matched arm (S5).** About 0.2 GPU-hours more.

3. **P3c will overfit as written.** A 768 by 768 rotation fitted on about 997 sentence pairs has more free directions than data. Fit in a reduced space (top 64 to 128 components) or report the fit on `dev` beside `devtest` so the gap is visible. Jina v5 is trained for cross-lingual retrieval, so expect little headroom.

4. **P2: room fits at 19.3M are the expensive part and are not needed for K\*.** Five room counts by two seeds by two encoders at 19.3M is twenty fits over 30 to 60 GB files. All three vision encoders are on the 2M set. Find K\* at 2M for every pair, then confirm the chosen K once at 19.3M. Saves roughly an hour.

5. **P2 rule has two alternatives joined by "or"** (ARI ratio or AMI ratio). Pick AMI before running; two chances to pass is a looser line than it reads.

6. **P2: use the analytic null for neighbor overlap (S4) and add k = N/100 (S1).**

7. **P1 rule 2 is a report, not a rule.** Either give it a consequence ("if the docking-specific loss at 256 components is at most 3 points, 256 is the rank for the shared substrate; otherwise use full width") or move it to measurements.

8. **The captions are Florence-2 outputs** that open with "The image shows …", median 40 words, and at least some images are synthetic (`source: synthetic-z-image`). That shared opening inflates similarity between captions, and it is one captioner's view of each image. Say so beside the cross-modal curves, and strip the opening phrase before embedding. It is a weaker stand-in for the paper's human alt-text.

9. **Section 1 framing** should be corrected per S2.

10. **Housekeeping:** the literature folder has two notes numbered `0231` and two numbered `0232`.

With these, the campaign comes to about 5 GPU-hours.
