# Publication draft of the basemap research series

**Machine:** gsv
**Assets:** article `http://gsv.local:5194/`; source `gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/`; frozen evidence `http://gsv.local:5194/data/review/2026-09-06.json`.

The owner requested a public-facing revision of the research threads, including clearer concept introductions and an explanation of whether FFR is established terminology. The old September 4 allocation memo and four-page status narrative have been replaced by an approach-led series:

1. Building a reusable map of 103.8 million images (existing decision URL retained).
2. Measuring what a map preserves (new `http://gsv.local:5194/series-04-quality`).
3. Scaling training, projection and browsing.
4. Updating a map while keeping its frame.
5. Choosing an embedding space and connecting images with text.

## New results incorporated

- The 103.8M CLIP viewer is now an audited release, with full identity/posting checks, bounded streaming and explicit thumbnail/original-URL limitations. It replaces the previous review's integration-pending status. Source: `gsv:/home/enjalot/code/latent-scope-3d/docs/monet-104m-4m-release.md` and its linked audit.
- cuML transform is measured: 418.7 s fit, approximately 9.5–9.6K rows/s in tested batches, zero coordinate difference in the same-batch repeat, reception 0.2758 on excluded pool queries and 0.2864 on complement queries into a 4M reference. The article does not infer a causal split between layout and transform error or a universal determinism advantage. Source: `gsv:/data/latent-basemap/sandbox/cuml-transform-20260906/cuml-transform-reception.json`.
- Both 103.8M DINO projections completed (541.7 s in 2D, 481.2 s in 3D). The completed 2D reception scores are 0.8268 excluded-pool and 0.8257 complement. At the snapshot, 3D reception and the 6M training comparison remain incomplete. Source: `gsv:/data/latent-basemap/sandbox/fullcorpus-dino-{2d,3d}/`.
- The earlier review's corrections remain: joint-map results establish edge recovery among training nodes, not unseen-node projection; numeric fuzzy weights are ignored by binary/uniform training; no tested split passes all its criteria on one checkpoint; no headroom law; no scalar causal churn subtraction; no statistical equivalence claim for the draw comparison. The new joint figure combines scores from the same checkpoint, using the independent exact-image rescore.

## FFR terminology and protocol

Fixed-fraction recall is treated as the project's name and operating convention for neighborhood recall. Searches for the exact name and acronym did not establish it as standard literature terminology; no metric-novelty claim is made. The article cites the established neighborhood precision/recall and co-ranking literature:

- [Interpreting Distortions in Dimensionality Reduction by Superimposing Neighbourhood Graphs](https://arxiv.org/abs/1909.12902).
- [dimRed and coRanking: Unifying Dimensionality Reduction in R](https://journal.r-project.org/articles/RJ-2018-039/).

The quality chapter defines k=15, f=0.001, floor(fN) map candidates, source cosine/map Euclidean neighbors, query exclusion and pooled recall. A synthetic interactive diagram shows how increasing the candidate budget raises recall without improving the map. It distinguishes recall from precision and rank penalties, training fidelity from held-out internal fidelity and reception, and exact-neighbor truth from graph-weight fallback. Earlier project k=10 panels and legacy quick scores are not merged with current image values. The 4M common-test gate's self-including internal evaluator is disclosed separately.

## Implementation and verification

The publication snapshot contains 27 hashed source records and repository revisions. Five new figures derive their data from that frozen snapshot: pipeline stages, FFR neighborhood illustration, image-quality comparisons, text-chain updates and the joint-map frontier. The earlier encoder-rank figure has been rewritten to remove clipped labels and internal status framing. Citations link to primary literature or downloadable evidence.

Validation passed: the production build, historical claim checks, snapshot integrity and derived-data checks, and browser checks across all six reading routes. Browser verification covered figure interactions, rendered equations, citations, archive access and mobile overflow. Desktop figures were also inspected visually.

The existing LAN service remains active at port 5194. Source and production builds are prepared for review; no public deployment or GPU queue change is part of this work. Embedded viewer hosts remain `gsv.local` and need public destinations when the owner publishes the series. The article retains the native authoring workflow and existing reading URLs.
