# Basemap and clustering wind-down — September 18, 2026

Research is stopped at the owner's request. Watchers, inbox retries, scheduled wakeups and the render/publish cron are disabled. The comparison and article servers remain available. The September weekday 2–7 PM Eastern electricity restriction remains a policy for any future restart; no automatic evening resume is scheduled.

## What the last roughly 48 hours established

- **Basemap objective:** weak teacher supervision (weight 0.01) improved close-neighbor recall by 1.65–2.13 percentage points at 60K updates across two fixed warm parents. Stronger supervision often hurt wider-neighborhood recall. Starting weak supervision after 18K graph-only updates kept a 1.49–1.85 point local gain and recovered some wider-scale performance relative to constant supervision. There is no overall winner: panel geometry and other scales retain tradeoffs. These are exposed development evaluations, not fresh confirmation.
- **Clustering assignment:** following the hierarchy is substantially better than predicting a final leaf directly. Across twelve replicated tree/model combinations, parent routing improved finest-group agreement by 15.857–23.503 points. Million-point-tree assignment results transferred to four million outside points; several matched models achieved roughly 93.9% coarse and 86.3% fine agreement. These scores measure reproduction of the tree, not semantic truth.
- **Rare groups:** training-frequency weighting improved fine macro agreement by 0.473–0.572 points across additional discovery trees at four million queries, while losing 0.142–0.178 points in overall agreement. The smallest groups remained poorly handled.
- **Discovery and rejection:** doubling discovery to two million did not resolve fine-group instability or consistently improve source-neighbor retention. Sixteen-way, three-level trees retained more nearest source neighbors in their finest groups than the deeper alternatives in the tested screen. Confidence, distance and competing-group margins did not solve missing-group rejection: at one fixed 0.9 confidence cutoff, omitted-group models accepted about 45% of affected queries with zero correct leaf assignments. More confident predictions are not reliable novelty detection.
- **EVoC engineering:** integer/index, sparse-graph and hierarchy-export checks uncovered real failure modes. A private-copy correction addressed shared MST-bound mutation in the tested reproducible path. The hybrid CPU/GPU implementation preserved all 640 captured arrays in the 8,192-row paired test. Packed-binary median whole-fit time was 10–14% shorter; signed-input cases were slower. These synthetic, instrumented measurements are not a general GPU or corpus-scale speedup claim. Native logarithm bits were reproduced exactly while an earlier one-ULP accuracy assumption was shown to fail.

Clustering is not finished. Remaining requirements include semantic content review, fresh family-disjoint confirmation, robust novelty rejection, stable fine groups, and complete native large-ID/degenerate-case qualification. Basemap experiments are not exhausted; the evidence favors testing a small set of weak-supervision schedules on fresh confirmation data rather than another broad coefficient or onset sweep.

## Why notifications continued

The health timer polled every minute and retried or repeated incidents, sending to both root and runner. The inbox timer separately retried queued reports. A legacy review-page watcher scanned every 30 seconds. Research admission had been deferred for the cumulative preparation/review cap, but this state was not connected to watcher shutdown. Historical queued notices also arrived late. Repeated short pauses did not fix that lifecycle mismatch. The owner wind-down now stops dispatch at its source.

## Links and retained evidence

- Article: http://gsv.local:5194/explorations-baselines-and-combinations
- Comparison: http://gsv.local:5194/baseline-comparison.html
- Detailed report: http://gsv.local:5194/baseline-comparison-data/research-program-20260916T2011Z-report.md
- Shutdown and ledger snapshots: `gsv:/data/latent-basemap/sandbox/overseer-codex/owner-winddown-20260918/`

New shutdown/report work is owner-requested administration, not another admitted research stage. Prior stage and review costs are preserved. No new numerical experiment was run for this summary.
