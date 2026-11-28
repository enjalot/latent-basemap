# Can the complete controls question fit its own resources?

Updated October31,2026,1:00PM Eastern. [Campaign](README.md) · [Resources](resources.md) · [Machine evidence](/data2/latent-basemap-research/structured-basemap-20261031/reports/fullsize-path-cost-summary-v1.json).

All four cost pilots used the actual2M inputs, qualified source graphs, full sampler/optimizer state, and batch16384. They ran2176 successful updates under the650874 schedule. The two steady windows per arm bracketed rank refresh/checkpoint costs. Every pilot model was retired after its archive consumer verified decompression, full-state loading and byte identity. None is a scientific control.

| Source | Width | Slower steady window, ms/update | Cold2M source load, s | Process peak host, GiB | Torch reserved device, GiB |
|---|---:|---:|---:|---:|---:|
| OpenAlex |1024|6.551|10.33|8.38|9.15|
| OpenAlex |2048|16.213|10.25|8.38|13.43|
| MONET |1024|6.752|236.34|8.96|9.16|
| MONET |2048|16.602|232.10|8.96|13.45|

Host process maxima, sampled simultaneous group RSS, allocator reservations and full-device samples have different scopes; the linked receipts preserve each. The production forecast reserves14GiB host per trainer and the27GiB full-device ceiling. Cold MONET preprocessing is substantial. It must be included in training and projection costs even though its steady optimization rate is close to OpenAlex at matched width.

Both full4M scorer measurements passed after one bounded identity repair. The initial adapter omitted query/reference hashes when selecting the calibration subset; both attempts failed before ranking and charged13.91CPU seconds combined. Independent static review also missed that contract. The repair verifies full identity first, rebinds only ordered subset queries, and preserves the reference set. Exact full4M coincident/clustered tie tests and full16384 alignment/neighbor stress passed. The measurements use1024 frozen calibration queries and two inherited trained maps per source, with two repeats each. They do not select new controls from development quality.

The draft complete forecast is13.737GPU-stage hours and53.4CPU-core hours including qualification, conservative remaining-stage bounds,6hours of administrative allowance and8protected closeout hours. These are admission bounds, not predicted spending targets. The separate architecture budget remains48GPU-stage/240CPU-core hours. Full new-map geometry can change scoring cost; finite stage limits preserve unfinished status if it does not fit.

Independent production review has required exact numeric-budget and artifact joins, paired source-region contrasts, safe orphan-observation rollback, explicit undefined normalization for collapsed maps, skipped-batch-aware graph exposure, and cumulative cost accounting after resumed work. A checkpoint already at650874 must use a separately reviewed no-step receipt recovery; calling the training loop again could execute an extra optimizer step. These objections and their dispositions remain in the review record.

**Validity:** qualification supports the tested reader/training/scoring paths and measured resource forecast. **Mechanism:** the missing support/capacity row remains unmeasured. **Utility:** resource feasibility is useful operational evidence; application quality remains untested. **Promotion:** not assessed.

The next discriminating observation is the complete registered650874-update trajectory for every cell, with matched1M/2M/4M profiles, uncertainty, learning and exposure. A fast pilot or a saved checkpoint cannot answer that question.
