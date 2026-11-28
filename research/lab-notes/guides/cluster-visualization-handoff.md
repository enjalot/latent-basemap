# Cluster visualization handoff

Ready for quantitative-to-visual review: September 18, 2026, 11:00 AM EDT.

Artifact root: `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-stable-assignments-20260918/handoff`. Read `catalogue.json` first. All model and shard paths are local GSV paths; the stable `/data/` root resolves to storage on `/data2/`.

## Delivered scope

| Population | Representation | Comparison packs | Full-corpus assignments |
| --- | --- | --- | --- |
| British Library, 1,080,814 images | CLIP ViT-B/32, 512d | 4 | Same complete BL population |
| Jina, 30,000,000 text chunks | Frozen Jina vectors, 768d | 7 on a shared 1M sample | Complete + supported centroid hierarchy |
| MONET, 103,816,750 images | CLIP, 512d | 8 on a shared 1M sample | Complete + supported centroid hierarchy |
| Same MONET image population | DINO, 1536d | 8 on the same 1M IDs | Complete + supported centroid hierarchy |

There are 27 comparison packs and six additional full-corpus packs. Five-million-row pilots are retained as validation receipts but excluded from the production catalogue. Discovery used 100K rows per fit, three seeds per method and representation. Full population assignment does not mean a 30M/100M density fit. EVoC/HDBSCAN variants are ready to compare at 1M scale; those variants have not been exported over all 30M/103.8M rows.

## What to compare first

Start with the complete centroid hierarchy at depth 2 (up to 64 groups), then inspect finer depth 3 (up to 512 leaves). The supported variant can stop at an internal parent or remain unassigned. Compare BL with EVoC layer 2 and HDBSCAN layer 1; Jina with EVoC layer 1 and HDBSCAN layer 0; MONET CLIP/DINO with EVoC layer 2 and HDBSCAN layer 1. Other retained layers are also available. These are useful review views, not declared semantic winners.

## Held-out delivered-label comparison

Each corpus uses 10,000 confirmation rows and 2,000 queries against exact source-embedding cosine 15-nearest neighbors, excluding self. Noise never counts as a shared cluster. Coverage is across all confirmation points. Agreement below is averaged over accepted queries; neighbors that are unassigned still count against agreement. Group count, granularity and coverage differ, so the largest agreement alone does not identify a winner. Full machine-readable results also retain all-query, macro and chance-adjusted metrics.

| Corpus | Variant | Coverage | Groups observed | Neighbor agreement, accepted queries |
| --- | --- | ---: | ---: | ---: |
| bl | centroid-complete | 100.0% | 499 | 27.3% |
| bl | centroid-complete-depth2 | 100.0% | 64 | 54.7% |
| bl | hdbscan-layer1 | 25.1% | 52 | 65.4% |
| bl | evoc-layer2 | 27.5% | 14 | 76.2% |
| jina | centroid-complete | 100.0% | 511 | 23.7% |
| jina | centroid-complete-depth2 | 100.0% | 64 | 44.7% |
| jina | hdbscan-layer0 | 10.8% | 114 | 31.6% |
| jina | evoc-layer0 | 12.2% | 96 | 40.4% |
| jina | evoc-layer1 | 16.6% | 63 | 51.6% |
| jina | evoc-layer2 | 21.5% | 24 | 57.5% |
| jina | evoc-layer3 | 23.4% | 8 | 58.2% |
| monet-clip | centroid-complete | 100.0% | 506 | 30.2% |
| monet-clip | centroid-complete-depth2 | 100.0% | 64 | 55.4% |
| monet-clip | hdbscan-layer0 | 16.4% | 147 | 39.4% |
| monet-clip | hdbscan-layer1 | 50.6% | 121 | 67.8% |
| monet-clip | evoc-layer0 | 20.4% | 130 | 51.3% |
| monet-clip | evoc-layer1 | 23.0% | 102 | 54.8% |
| monet-clip | evoc-layer2 | 26.4% | 41 | 63.1% |
| monet-clip | evoc-layer3 | 42.3% | 10 | 81.3% |
| monet-dino | centroid-complete | 100.0% | 502 | 41.2% |
| monet-dino | centroid-complete-depth2 | 100.0% | 64 | 59.7% |
| monet-dino | hdbscan-layer0 | 46.7% | 266 | 55.9% |
| monet-dino | hdbscan-layer1 | 59.2% | 221 | 65.3% |
| monet-dino | evoc-layer0 | 36.1% | 231 | 61.5% |
| monet-dino | evoc-layer1 | 44.3% | 151 | 68.9% |
| monet-dino | evoc-layer2 | 48.0% | 57 | 77.6% |
| monet-dino | evoc-layer3 | 49.1% | 18 | 82.3% |

The centroid baseline covers all valid points. Density variants are selective and can be useful for coherent cores. BL EVoC layer 2 covers 94.6% of book covers but only 19.9% of medium illustrations and 22.5% of plates in the delivered population; inspect those categories separately. Jina coverage varies by language; language/cohort scorecards are included. This prevents high aggregate scores from hiding uneven coverage.

## Scores, rejection and incoming points

HDBSCAN and EVoC native membership strengths describe their fitted discovery memberships. For new points, these packs use a separately qualified frozen source-space HNSW five-neighbor assigner: `assignment_score` is the voting fraction; `support_score` is nearest-reference cosine. Centroid packs expose a child margin and winning cosine. None is a calibrated semantic probability. `calibrated_confidence` is always null.

Known discovery IDs retain native memberships, including native noise. New IDs are accepted only when the saved vote and support rule passes. `candidate_node_id` remains separate from the accepted label. Do not turn every candidate into an accepted cluster with a display threshold. Parent-only assignment, unassigned points and invalid vectors are explicit states.

The transfer assigner uses the exact 80% family reference set used for calibration; 10% calibrated the rule and a separate 10% confirmed it. The discovery teacher had seen all 100K discovery points: agreement is teacher fidelity, not independent semantic accuracy. Held-out source-space geometry uses another 10K points outside discovery. BL splits use books; MONET uses SSCD families. Jina multilingual metadata lacks reliable document boundaries, so its holdouts use contiguous 1024-row blocks, not certified document or duplicate exclusion.

### Missing-support stress test

We removed fixed rare and common teacher groups from the reference index and compared against removing the same number of random reference rows. Thresholds stayed frozen. This is a surrogate support-removal test, not a new semantic corpus or a refitted clustering model.

| Corpus | Variant | Removed-group queries still accepted | Matched random-drop acceptance |
| --- | --- | ---: | ---: |
| bl | evoc-layer2 | 0.12% | 72.53% |
| bl | hdbscan-layer1 | 6.77% | 64.34% |
| jina | evoc-layer0 | 0.15% | 39.98% |
| jina | hdbscan-layer0 | 0.00% | 32.92% |
| monet-clip | evoc-layer0 | 0.52% | 52.38% |
| monet-clip | hdbscan-layer0 | 0.30% | 34.21% |
| monet-dino | evoc-layer0 | 0.90% | 66.87% |
| monet-dino | hdbscan-layer0 | 2.94% | 78.84% |

## Stability and scale

The cluster path reads source embeddings and the frozen model only. Display UMAP coordinates/checkpoints never enter assignment. Reusing the pack on a fine-tuned display map preserves every ID and label; update the source-to-map join if row order changes. Updating the source encoder, clustering, reference set or thresholds requires a new pack version. Three-seed refits changed partitions substantially, especially at fine levels: stable deployment is not the same as stable refitting.

Native frozen UMAP transform failed query-batch invariance (leaf churn 18.75% BL, 3.91% Jina, 12.11% CLIP, 10.55% DINO on 256 canaries). It is excluded from incoming inference. The delivered source-space interface passed native/new-ID replay, batch-size, fresh-process and invalid-input tests. Every shared sampled point was checked for identical labels between the 1M and complete-corpus centroid exports, in both complete and supported variants. All full-corpus source IDs, map joins, assignment shards and populations were independently audited; the 103,816,750 MONET provenance keys are unique.

## Rendering contract

- Load the selected pack manifest, then `nodes.parquet` and the ordered completed shards in `shards.json`. Verify hashes when ingesting. All catalogue entries have completed independent audits.
- Join using `source_id` and `map_row`. One-million-point Jina/MONET samples have sparse global map rows. British Library rows map to positions 4,000,000–5,080,813 in the existing combined arrival map.
- Keep source IDs as strings. Node IDs are meaningful only within a pack. CLIP and DINO share image IDs but do not share cluster IDs.
- Root node 0 is structural. Null accepted labels stay unassigned; internal assignments retain their parent color. Inclusive node populations include descendants; residual populations count direct assignments.
- The same assignments join to declared 2D/3D maps. The manifest records coordinate files and source-map bindings, without treating coordinates as clustering inputs.
- `blinded-review-samples.parquet` contains 25,142 sample-medoid, diverse and boundary examples across 27 packs. Keep `method-key.json` hidden during initial review. Diversity is selected from a deterministic reservoir of at most 32 members per node, not a global medoid claim.

No semantic labels, human review or visualization implementation is included.

## Incoming inference

Use the CPU environment recorded in `environment.json`. GPU, analysis UMAP and native EVoC are not needed for inference. Supply the exact frozen source-encoder vectors, before display projection, and stable source IDs whenever reusing existing data. Known discovery IDs with changed vectors are rejected.

```bash
/home/enjalot/code/latent-basemap/.venv/bin/python \
  /data/latent-basemap/sandbox/overseer-codex/clustering-stable-assignments-20260918/handoff/code/assign_points.py \
  --pack /absolute/path/from/catalogue/to/pack \
  --vectors incoming.npy --ids incoming-ids.json \
  --output incoming-assignments.parquet
```

The output is streamed through a temporary Parquet file and published only on completion. It contains input row order, optional source IDs, accepted/candidate nodes, status and typed scores. Calling inference does not refit or renumber the model. An absent `--ids` means genuinely new unidentified points; it cannot preserve native membership for known discovery IDs. Encoder/preprocessing compatibility remains the caller’s responsibility for new IDs.

## Runtime and limitations

| Full export | Rows | Measured end-to-end seconds |
| --- | ---: | ---: |
| jina, both centroid variants | 30,000,000 | 205.2 |
| monet-clip, both centroid variants | 103,816,750 | 373.1 |
| monet-dino, both centroid variants | 103,816,750 | 639.6 |

These timings include streaming, inference and writing both variants, but exclude the separately recorded independent audits. `costs.json` and the complete stage ledger retain failed attempts. CPU worker elapsed time includes queue waits and overlapping work; it is not CPU compute time. Peak GPU memory was not continuously measured. Historical program costs were not altered.

This release is ready for visual review, not a declaration that clustering research is finished. Human semantic quality, genuinely novel incoming distributions, temporal drift, nested discovery-size refits and cross-version split/merge lineage remain open. EVoC/HDBSCAN full-corpus exports should follow a visual choice of useful granularity and coverage. The earlier noisy watcher program was not restarted for this task; all new jobs are finite and locally receipted.

## Incoming CPU performance

Measured on 1,024 previously held-out vectors per call. Cold means a fresh model in a fresh process, with filesystem cache uncontrolled; warm uses the loaded model. RSS includes the subprocess and loaded model.

| Corpus | Family | Cold model call, ms | Mean warm call, ms | Peak host RSS, MiB |
| --- | --- | ---: | ---: | ---: |
| bl | centroid | 13.5 | 5.8 | 118 |
| bl | hdbscan | 399.0 | 39.3 | 460 |
| bl | evoc | 373.9 | 40.6 | 462 |
| jina | centroid | 17.1 | 10.0 | 123 |
| jina | hdbscan | 574.8 | 161.9 | 545 |
| jina | evoc | 609.1 | 160.9 | 548 |
| monet-clip | centroid | 14.9 | 6.1 | 117 |
| monet-clip | hdbscan | 410.3 | 76.4 | 424 |
| monet-clip | evoc | 445.0 | 70.7 | 427 |
| monet-dino | centroid | 24.4 | 21.3 | 130 |
| monet-dino | hdbscan | 754.1 | 164.8 | 748 |
| monet-dino | evoc | 763.2 | 165.2 | 752 |

`assignment-risk-curves.json` supplies vote/support sensitivity for every retained density layer. Those curves describe confirmation-set behavior; they did not select the deployed operating points.

