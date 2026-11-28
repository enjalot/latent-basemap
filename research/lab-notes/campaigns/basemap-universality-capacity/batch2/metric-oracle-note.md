# Restricted-window diagnostic oracle

The H1 synthetic fixture found that the legacy `metrics.score_exact` dense path returns early when a window contains no source-truth neighbor. Recall and coverage correctly remain zero, but its diagnostic map-top15 positions remain unpopulated even when the window contains candidate points. This is a diagnostic limitation of that path, not evidence that the nearest map candidates are undefined.

H1 production uses the exact tree ranker, which does populate those candidates. Its top15 identities and distances were checked for every fixture query against an independent exhaustive stable-ID sort, including all zero-coverage queries. Recall, coverage, source-target rank/tie intervals, self exclusion, reordered truth subsets and the full-source loss decomposition also agree with the original oracle where that oracle is defined.

The original failed qualification and its cost remain. The [successor qualification](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-atlas-score-qualification-v1.json) records the exact affected synthetic rows. No experiment gate or production scoring formula changed. The [source of the legacy path](/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/metrics.py:269) stays frozen because existing scientific records bind it.

Follow-up disposition: defer a versioned reusable-library correction and consumer audit until it can preserve existing experiment identities. The verified current H1 path continues. There is no claim that historical recall values changed; any effect on historical false-neighbor diagnostics needs a separate consumer-specific audit.
