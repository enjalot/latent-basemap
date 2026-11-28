# Card041 — conditional insertion with an unchanged old mapping

Issued 2026-09-12 16:47 UTC under the autonomous24h authority. CPU-only, two threads,8GiB,30minutes per score/audit stage. No GPU work, new training, label classifier, alpha sweep or full-corpus projection. Root owns this card.

## Practical question and hypothesis

Can explicit arrival metadata retain useful placement from an anchored update while keeping the existing map function unchanged for every non-arriving item? This changes the inference contract to f(embedding,route), so it is not an embedding-only continuous parametric function. Correct, persistent source/language labels are required. Equal embeddings with different route labels may map differently. Unknown labels default to the frozen head; automatic source/language detection is outside scope.

This is motivated by the frozen-path principle in Progressive Neural Networks (Rusu et al.,2016, https://arxiv.org/html/1606.04671v4 §2, including its explicit task-label requirement) and stable insertion as a practical goal in LION-tSNE (Boytsov et al.,2017, https://arxiv.org/abs/1708.04983). Neither paper establishes our mixed-map quality, and this simple splice does not implement their architectures/algorithms.

## One fixed composition per domain

Use ONLY original Card004/005 native frozen and anchored heads, with exactly the audited cached coordinates and instruments used by Card027. For a row whose declared group belongs to the arriving set, return anchored coordinates verbatim; for every other row, return frozen coordinates verbatim. Apply the SAME route rule to references, quality queries and confirmation queries. No alignment, interpolation, coordinate rescaling, offset fitting or route tuning.

Jina arriving set: `ml-cmn_Hani` in the multilingual reference/query cohort namespace; confirmation bank has its declared language namespace (Chinese aliases checked explicitly), and must be wholly non-arriving. DINO arriving set: `synthetic-flux-klein`, `synthetic-flux-schnell`, `synthetic-z-image`. The diagnostic `diffusion-aesthetic-4k` stays on the frozen path and is reported separately; it is not relabeled as an arriving training source. Original old-quality groups remain the five real image cohorts and all non-Chinese text cohorts.

Controls: frozen, anchored and fixed Card027 clip049. One routed candidate per domain. Reuse or rederive control retrieval only when coordinate/instrument/helper hashes match. Old-coordinate preservation is an algebraic property of unchanged routing and unchanged frozen checkpoint; it is not evidence of old-neighborhood preservation after new points enter the shared reference set.

## Prospective quality test

Use original image250K/text249987 references, original full-dimensional k15 truth, original quality queries and already-exposed Card006/007 confirmation banks. Fresh029/037/other reserved panels stay untouched. Score both domains independently.

- All non-arriving saved reference, quality and confirmation coordinates must be bit-identical to frozen; all arriving coordinates must be bit-identical to anchored. Fail closed on any route/ID discrepancy.
- Arriving B250/B2000 must remain within.005 of anchored. Arriving B250 gain over frozen must have positive paired95%CI; Jina additionally needs gain>=.03. These are the standalone Card027 stability/benefit criteria, not relaxed Card004/005 gates.
- Old equal-cohort mean B250/B2000 loss<=.005 and each old-cohort loss<=.01 versus frozen. Report diagnostic diffusion recall separately.
- Arriving-query cross-group B250 recovery must stay within.01 of BOTH anchored and frozen. Define cross-group edges by the same arrival mask on reference labels, use queries with>=1 non-arriving truth neighbor, report query-macro and edge-micro values/counts. Also report old-to-arriving recovery descriptively. This guard tests integration with the unchanged old frame.
- Report direct routed-versus-clip049 contrasts and native movement distributions. Original failed cards remain failed. Passing this development test licenses a separately admitted fresh/runtime test, not public replacement or an automatic new training job.

ExactFP64 tie-aware retrieval; persist per-edge inclusion probabilities for cross-group scores and per-query arrays for all heads.2000 paired query bootstrap draws(seed41041, fixed order), source/cohort aggregation declared. One seed and exposed panels; intervals quantify query variability only. Validate label arrays against immutable global-ID/source identity before composition. Independent direct-distance/tie spots, all routing identities, movement and gate/CI arithmetic required before interpretation.
