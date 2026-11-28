# Card050 — source-aware bounded old-map / arriving full-update composition

RegisteredSeptember12 20:34UTC AFTER Card029 scored. CPU-only, existing cached FP32 outputs; noGPU, training, newquerydraw, embeddings or publicreplacement. Original24h authority. CPUcap8GiB/1200s scorer +8GiB/1200s independentaudit.

## Question and fixed candidate

Card029 bounds every point, including newly arriving sources, at4.9% of the old reference radius. Its fresh result fails the within.005 arriving-recall guards narrowly. If the operational requirement is to keep EXISTING map points stable, newly arriving points need not obey an old-position constraint. Does source-aware routing preserve arriving recall while maintaining bounded old movement and reception?

Use the exact opened Card02913600-query/250K-reference panel, truth, T0 and anchored outputs, native radius33.6717 and fraction.049. One candidate: for the three Card005 arriving sources(synthetic-z-image, synthetic-flux-schnell, synthetic-flux-klein), use anchored A; for every other source, use T+project_ball(A-T,.049R). Controls: original T, full A, original bounded-all composition, and T for nonarriving / A for arriving. Reuse original bounded bytes on nonarriving rows and original A bytes on arriving rows. No coefficient, threshold, source or row search.

Map source metadata through original pool-20m global row IDs, verify all query labels match saved Card029 selection, persist reference labels/counts and metadata SHA. The source predicate is a proxy for this declared source-arrival scenario. Arbitrary additions within existing sources, unknown-source queries, or a single metadata-free neural head are not covered. Nonarriving reference sources include any held-out source outside the three arriving labels; do not treat all synthetic sources as arriving.

## Prospective exploratory screen

Only bounded-old/full-arriving is a candidate. ALL: old-real mean native movement<=.01/p99<=.05; every saved NONARRIVING reference/query movement<=.05; old-real equal-source B250/B2000 loss<=.005 and each-source loss<=.01 versus T; arriving B250/B2000 within.005 of A; arriving B250 gain versus T has positive paired95% interval. Use original exactFP64 lowD tie-aware recall helper,2000 source-stratified pairedquerybootseed50050. Report direct contrasts versus bounded-all and frozen-old/full-arriving, original controls, per-source and clipping/movement summaries. Arriving movement is reported, with no old-position cap applied to it.

This changes the operator and scope prospectively for a NEW exploratory card. Card029 remains a failed fresh confirmation with unchanged gates. This opened panel cannot confirm Card050 freshly; a pass would only justify a separately frozen fresh panel or a future budgeted test. Native old-coordinate stability does not imply old-neighbor stability: retention guards remain mandatory. Save all coordinates, query/reference identities, per-query recall and independent direct-distance/formula/gate audit. No inference deployment decision from this screen alone.
