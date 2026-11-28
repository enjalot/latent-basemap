# PCA384 retrieval: qualification stopped before scoring

The fixed PCA384-versus-PCA192 retrieval comparison produced **no accepted retrieval result**. GPU qualification stopped after 42.708 seconds when the evaluator's compiled cache exceeded its 6 MiB allowance. The study is closed without a retry or a larger cache allowance.

This is an evaluator resource failure. It establishes neither a quality loss nor a quality gain from 384 dimensions, and it does not measure deployment cost.

## Intended comparison

The study selected the first 64 query IDs from each of eight sources in the existing, already-exposed 2,304-query retrieval panel, then sorted the resulting 512 IDs globally. It retained the original full-panel family exclusions and 103,814,446 eligible references. The single planned result was descriptive source-macro B250 for PCA384 minus the accepted PCA192 FP16-reference control, without a bootstrap or a fresh-data claim.

The coefficient recipe preserved the accepted 50K-fit PCA mean and first 192 columns exactly, then appended columns 193–384 from the same saved covariance. Fixed symmetry, orthogonality, residual and captured-variance checks were declared before opening inputs. The original PCA192 projection was a separate path: slicing a normalized 384D coordinate would not reproduce a normalized 192D coordinate.

The planned reference representation used 256-row GPU projection, FP16 storage and FP32 decoding without another normalization. The query path retained the original 2,304-row, 64-row-batch context before selecting 512 rows. Coordinate payload would be 768 bytes per 384D reference versus 384 bytes at 192D; neither figure includes an index.

## What actually happened

The controller stopped during ordered-distance kernel qualification. Two complete shape-specialized kernel variants and part of a third were retained. Cache files occupied **7,434,216 bytes**, exceeding the **6,291,456-byte** allowance by 1,142,760 bytes. No complete scan window, fresh-worker qualification, measured full-scan forecast, reference scan or B250 score was produced.

The model and shared-query archives had been written, but the failed attempt did not accept them as qualified scientific outputs. A separate [coefficient-only audit](evidence/pca384-clustering/coefficient-acceptance.json) subsequently verified the retained basis: the old mean and 192-column prefix are exact, and all fixed geometry gates pass against the original covariance. This accepts basis geometry for the prospectively chosen CPU clustering study. It does not complete this retrieval experiment or establish projection or retrieval quality.

All 27 output files, totaling **10,746,260 bytes**, were preserved. The ten observed process IDs were absent at closure, all six registered memory-file descriptors were closed, the CPU and GPU resource locks were available, and no GPU process remained. Recorded peaks were 1,434,386,432 GPU bytes and 1,585,380,432 host-plus-registered-memory bytes. These are peaks observed by supervision, not deployment requirements.

## Evidence

The [prospective protocol](evidence/pca384-retrieval/protocol.json), [fixed coefficient decision](evidence/pca384-retrieval/coefficient-decision.json), [failure observation](evidence/pca384-retrieval/observation.json), [independent review](evidence/pca384-retrieval/independent-review.json) and [accepted failure closure](evidence/pca384-retrieval/root-acceptance.json) record the identities, limits and incomplete status. The existing [retrieval/clustering comparison](RETRIEVAL_CLUSTERING.md) and [composite lens](COMPOSITE_LENS.md) retain their separate evidence.
