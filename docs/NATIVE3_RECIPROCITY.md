# Reciprocal-neighbor confidence in native 3D

Reducing attraction to nonreciprocal graph neighbors did **not establish an improvement** in this fresh 512-example test. The primary RNX AUC rose from 0.267472 to 0.271018, a difference of **+0.003547** with a 95% interval of **[−0.002586, +0.009646]**. The interval includes zero; this also does not establish equivalence. The result is integrated as research evidence, with no model promotion.

## Matched training comparison

Both endpoints use one seed, the same native 3D architecture, two-million-row support, neighbor graph, sampler, optimizer settings and 15,000-step starting checkpoint. The treatment continues to 60,000 updates and is compared with the existing ordinary 60,000-step endpoint.

Only the first 1,638 positive pairs in each 16,384-pair batch receive new weights. A positive pair has raw weight 1 when the graph relationship is reciprocal and 0.25 otherwise. These detached FP32 weights are divided by their positive-batch mean. The original loss denominator, negative pairs and far-negative weighting remain unchanged. Optimizer moments may diverge under the new loss; starting state and settings are held fixed. Reciprocity is a graph property, not a label for semantic correctness.

Qualification checked the original loss at weight 1, then verified identical complete state after an uninterrupted 128 updates versus 64 updates followed by a fresh-process restore and 64 updates. The final sampler state exactly matches the ordinary comparator. Across all 45,000 new updates, 29.5503% of sampled positive pairs were reciprocal.

## Fresh cohort and metric

The test reserves 64 examples from each of eight sources, with 512 unique duplicate-family IDs and no overlap with registered training, fitting, calibration or evaluation roles. Both models project the raw stored FP16 embeddings decoded to FP32, using fixed 256-row CPU batches. Source geometry separately uses FP32 unit-normalized embeddings. Distances are squared Euclidean in FP64, with global row IDs breaking ties.

Neighbors are ranked **within this 512-example cohort**. For query i and rank k, let Q_i(k) be the fraction shared between its source and display top-k neighborhoods. Chance-adjusted agreement is:

```
RNX_i(k) = (511 * Q_i(k) - k) / (511 - k)
AUC_i = sum(RNX_i(k) / k, k=1..510) / sum(1 / k, k=1..510)
```

The primary gives each source equal weight. Its interval uses 10,000 paired bootstrap draws within sources, seed 2026102663, for one prespecified comparison. Neighbor sets remain fixed during resampling. Uncertainty is conditional on this cohort and these two fitted models; it does not include training-seed variation or full-corpus neighborhoods.

These fixed-rank values are descriptive:

| Rank | Ordinary RNX | Reciprocal-confidence RNX |
|---:|---:|---:|
| 5 | 0.348311 | 0.349889 |
| 15 | 0.296940 | 0.298684 |
| 30 | 0.277298 | 0.279027 |
| 50 | 0.255816 | 0.259150 |
| 150 | 0.176109 | 0.178266 |
| 500 | −0.009116 | −0.008753 |

At rank 500, chance overlap is already 500/511. Raw overlap near 98% therefore does not imply useful preservation at that scale. The descriptive differences do not replace the unresolved primary result.

## Execution and independent audit

The GPU training stage took 872.743 seconds, including qualification and finalization. CPU selection took 90.832 seconds, evaluation 2.438 seconds, and the saved audit 1.221 seconds. Training peaked at 5.855 GB of observed GPU use and 4.080 GB of process-tree RSS plus registered memory-file charges. The complete closed output is 60,570,897 bytes, including one final numeric weights archive.

The independent audit recomputed all saved source/display distances and ranks, all primary and descriptive contributions, all 10,000 bootstrap draws, role order and weight identity. Original training, inference and volatile optimizer-state replay are separately checked execution certificates; the auditor did not retrain the model.

This experiment has no 2D arm and measures neither retrieval nor clustering benefit, semantic correctness or human navigation. Its scores should not be pooled with the earlier, larger navigation cohort. See the separate [retrieval/clustering study](RETRIEVAL_CLUSTERING.md) and the qualified [composite lens API](COMPOSITE_LENS.md).

Exact retained evidence: [root acceptance](evidence/native3-reciprocity/root-acceptance.json), [prospective protocol](evidence/native3-reciprocity/protocol.json), [evaluation](evidence/native3-reciprocity/evaluation.json), [training](evidence/native3-reciprocity/training.json), and [independent audit](evidence/native3-reciprocity/audit.json).
