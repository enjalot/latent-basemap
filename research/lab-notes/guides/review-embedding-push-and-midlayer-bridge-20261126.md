# Review: Embedding Push and Mid-Layer Bridge plans, and where they fit

Written 2026-11-26 by the managing session, at the owner's request. Covers `plan-embedding-push-20261126.md` and `plan-midlayer-bridge-20261126.md`. Neither plan was edited. Round 7 of the Plato campaign was still running when this was written; where a point depends on its final report, that is said.

## Short version

- **Embedding Push** is the applied follow-through of the Plato campaign and belongs next in the queue. Its four experiments are not equally valuable, and one of them (the production gate, E4) tests the favourable case while the production text maps sit in the unfavourable one. Fix that before running it.
- **Mid-Layer Bridge** is upstream science: it asks why the literature's claims did not show up in our measurements. It is well designed for that and cheap, but nothing in the current program waits on its answer. Run it second, trimmed, and treat it as the decision on whether to open a new line of work (maps of model internals), not as part of the map recipe.
- Together they forecast about 9 GPU-hours and 25 GiB of model downloads. They can share the GPU through the lease, as rounds 5 and 6 did.

## Embedding Push

### E1. Fused DINOv2 + SigLIP 2 image map — run first

This is the most useful experiment in either plan. Round 6 left typed text on an image map at 60% with a trained translator and 70.5% with SigLIP 2 retrieval; a map built on both encoders could take text through SigLIP's own text tower with nothing trained, using only the centroid table at query time. That feeds directly into "search as navigation" on the hunt world and the OpenAlex follow-up.

Fixes:

1. **The rule compares across different maps.** Round 6's 59.6% and 70.5% were scored on the 19.3M map's rooms. E1 scores on a new 2M map's own rooms, so "beats round 6 by 10 points" is not a like-for-like comparison. Add two baselines on the same 2M maps: round 6's translator placed on the pure-DINOv2 map (`w = 1`), and SigLIP 2 retrieval with its hit mapped to that map's rooms. State the rule against those.
2. **The comparison that matters is against the pure SigLIP 2 map,** not only against DINOv2. If a SigLIP-only map (`w = 0`) lands text as well as the fused map and keeps most of the visual neighbors, fusion buys nothing. The plan treats `w = 0` as a baseline expected to fail the DINOv2 clause; print how far it fails, because that distance is the whole case for fusion.
3. **Say what fusion saves.** Retrieval-then-highlight already reaches 70.5% with the existing map and needs a SigLIP vector for every image at query time. The fused map needs those vectors to build and only the centroid slices to query. That is the advantage; the page should state it and give the byte counts.
4. **Text against image centroids.** SigLIP text and image vectors sit in different cones, so absolute cosines between a text vector and a centroid's image slice are low. The placement rule weights by similarity among the top 15 centroids; check in E0 that those weights are not flat (if they are, placement degenerates to "the top centroid's position").

### E4. Production gate for the encoder swap — fix the regime, then run second

Round 7's M1 found that the swap loses rows with shorter chunks, with more rows per centroid, and with smaller encoders, in that order.

1. **E4a tests the favourable corner.** It uses 500-token chunks, Jina and Nomic, and 38 rows per centroid. The production text maps are MiniLM on 120-token chunks, and the production maps run at about 74 rows per centroid (19.3M rows on 262,144 centroids) to 100 (104M on about 1M). All three of M1's factors point the wrong way for production. A pass at E4a would promote a recipe for a configuration we do not serve. Add the configuration we do serve: MiniLM on 120-token chunks to a second encoder, at 5M rows, at about 75 rows per centroid. Keep the favourable arm beside it. If the production arm misses the rows-kept line as rounds 5 and 7 suggest it will (0.75 to 0.80), that is the finding, and the question becomes whether 75 to 80% is acceptable for an upgrade, which is the owner's call and not a rule's.
2. **The maps are not production maps.** Every Plato map was built with round 1's quick recipe (e-means levels, a UMAP top, the chain). The production recipe uses the trained top network. A promotion gate should run on at least one map built the production way, or say plainly that it did not.
3. **One clause of the rule cannot fail.** "Pre-existing rows retain at least 98% of their room assignments" under surgery: surgery never moves existing rows (100% in every round of the surgery campaign). Drop the clause or replace it with something that can fail, such as the share of same-distribution arrivals that surgery wrongly treats as new.
4. **E4b is low on information as set up.** Arrivals from the same corpus should mint nothing; unseen rows placed through the new encoder were already scored in every Plato round (they are the queries) at native quality. To learn something, make some arrivals new territory, as round 2's topical split did.
5. **E4c (do room names survive) is cheap and directly useful.** Keep it, and run it on the production arm too.

### E2. Within-family vision swap — worth running, with two changes

It separates "vision" from "different training objective" as the reason the swap failed, and upgrading within a family (a larger DINOv2, a successor model) is a real future need.

1. **Resolution confound on the DINOv2 pair.** The saved DINOv2 ViT-g vectors come from the dataset (full-resolution images). The surgery campaign measured that ViT-g on the 256px thumbnails agrees with the stored vectors at a mean cosine of only 0.951. Pairing a ViT-B embedded from thumbnails with the stored ViT-g mixes resolution into the comparison. The plan guards the CLIP pair against this and not the DINOv2 pair. Embed both models from the same thumbnails; ViT-g at about 260 images a second is over an hour for 1M images, so use 500K rows (about 32 minutes) or budget for it.
2. **The CLIP pair is not within one family.** `openai/clip-vit-base-patch32` was trained on OpenAI's data; `laion/CLIP-ViT-L-14-laion2B` on LAION-2B. That changes training data as well as size. `openai/clip-vit-large-patch14` (ungated, about 1.7 GB) is the same family. Use it, or keep the LAION model as a third arm labelled as a data change.

### E3. Which rows jump — keep it small

Round 7's M1 already answered the first-order question: the rows that change room are those whose nearest centroid changes under the new encoder, not border rows or rows of small centroids. E3's best item is the fifth (do the same rows jump under two different target encoders); it is nearly free and says whether jumping is a property of the text. Keep items 1, 5 and 6 and the reading aid; the rest can wait for a reason.

### Order and budget

E0, E1, E4 (with the production arm), E3, E2. With the added arms, about 6 to 7 GPU-hours; raise the ceiling to 8.

## Mid-Layer Bridge

### What it is good for

Seven rounds measured final pooled embeddings and found far less linear agreement than the literature reports for middle layers on single-entity prompts. The plan's two-by-two (layer depth against pooling) is the right design to say which of the two differences explains that. The fit-only centring, the semantic-utility guard and the matched baselines at the same pool size are the right guards.

### What it does not connect to

Nothing in the map recipe changes with its answer, unless it shows that middle layers align so much better that maps should be built on them, which would be a new product direction, not an adjustment. It should be framed and scheduled as that decision.

### Fixes

1. **The two-by-two is confounded by pool size.** Entities are scored on a 2,000-row test pool, chunks on 10,000, with different neighbor counts. A 10-point gap between cells could be pool size alone (the Plato campaign's fixed-k results show how strongly overlap depends on it). Score both cells on pools of the same size with the same k: subsample the chunk test pool to 2,000 for the two-by-two.
2. **Rule B3b can pass while losing to the linear baseline.** Its thresholds are absolute: 15% opposite-modality neighbors and 10% recall at 10 on a 10K pool. Round 2 measured the *ridge* baseline at 22.5% opposite-modality share at 10K. State B3b relative to the baseline recomputed on the same pool, and add the two bars that matter now: round 2's trained translator and SigLIP 2.
3. **Rule B1 may be decided by the guard, not by alignment.** Mean-pooled middle-layer states of a base language model are topic-heavy and often align well linearly across models; whether they are useful embeddings is a separate matter. If B1 passes on alignment and fails the guard, or the reverse, the page should say which, and the two-by-two table should be the headline either way.
4. **The unified-model arm (Qwen2.5-VL) is the most speculative part and the largest download (7.5 GiB).** Round 6 already shows that a purpose-built joint model (SigLIP 2) is the reference for text on an image map. Run B3b as a measurement, last, and only if time remains.
5. **Anisotropy.** Middle-layer states sit in a narrow cone. The plan centres on the fit split, which handles the first-order part; report the cone statistic (norm of the mean of unit vectors) before and after centring for every layer, so a high agreement number can be checked against it.
6. **Downloads.** About 22 GiB of ungated models. The plan lists them; launching the plan is the approval.

### Trimmed version

B0, B1, B2, then B3a with the relative rule; B3b and B4 only if their gates are met and time remains. About 2.5 to 3 GPU-hours and 10 to 15 GiB of downloads.

## Where they sit in the program

| Thread | State | What these plans add |
| --- | --- | --- |
| Map recipe and worlds (ruler, hunt) | recipe settled through 104M; owner decisions pending on publishing and the default world | E4, if run on the production regime, says whether an encoder can be changed under a production text map; E4c says whether room names survive |
| Map updates (local surgery) | recipe final; interior and room-size fix done | E4b touches it lightly; nothing blocks |
| Cross-encoder (Plato, seven rounds) | one recipe for long-chunk text; translators; text on an image map at 60% for human text against 70.5% for SigLIP 2 | E1 is the natural next step (use SigLIP 2 inside the map); E2 and E3 close open ends |
| Search as navigation (OpenAlex follow-up, hunt) | paused, waiting on a way to land text on a map | E1 is the enabling experiment for image maps |
| New direction: maps of model internals | not started | Mid-Layer Bridge decides whether to start |

**Suggested sequence.** After round 7 reports: Embedding Push with the fixes above, then the trimmed Mid-Layer Bridge. If wall-clock time matters more than tidiness, they can run together: the GPU lease serialises them and their code and output folders are separate, as with rounds 5 and 6. Their timeouts should allow for time spent waiting on the lease.

**Things to settle before launch.**
1. Whether E4 should include the production configuration (recommended), which adds a 5M-row embedding with a second encoder on 120-token Wikipedia or FineWeb chunks.
2. Whether a 75 to 80% rows-kept result on production text maps would be acceptable for an encoder upgrade. If yes, the rule's 80% line is not the line to use.
3. The downloads: about 2.5 GiB for Embedding Push (with the OpenAI CLIP-L swap), 10 to 22 GiB for Mid-Layer Bridge.
