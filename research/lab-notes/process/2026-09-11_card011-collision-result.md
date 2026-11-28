# Card011: collision-focused negatives reduce retrieval quality

**Machine:** GSV  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card011-scoring/`; `gsv:/data/latent-basemap/sandbox/card011-train/`; [independent audit](2026-09-11_card011-final-independent-audit.json); [initial bypass incident](2026-09-11_card011-attempt1-audit.md).

The repaired experiment fails the original quality screen. Do not promote the collision recipe or extend its GPU spend. Cards012 and013 remain independently authorized.

Three matched continuations of the 300K fixed15 DINO head ran 60,000 successful updates at constant LR .0001. The treatment replaced 5% of negative slots with map-proximate pairs that passed encoder-distance and bidirectional non-neighbor filters. A random-negative control matched the collision pool's source-pair and distance-ratio histogram at each refresh. All arms reset optimizer state uniformly.

| Head | B250 recall | B2000 recall | Panel continuity |
| --- | ---: | ---: | ---: |
| Starting head | .691939 | .839468 | .847369 |
| Ordinary continuation | .706597 | .843291 | .851103 |
| Matched random negatives | .707969 | .843618 | .848110 |
| Collision-focused negatives | .680215 | .838518 | .85649 |

B250 measures recovery of encoder-k15 neighbors within 250 map neighbors against the original 250K reference. Means above weight all nine evaluation cohorts equally. Collision minus ordinary is **−.026382** (paired 95% CI [−.029712, −.023049]); collision minus random is **−.027754** [−.031056, −.024419]. All nine cohort B250 means decline against both controls. Natural pool-weighted B250 also declines: .682405 versus ordinary .711464 and random .710644. The random control is close to ordinary descriptively; this is not an equivalence test.

The continuity point estimate increases, but no uncertainty was computed for that difference. These results do not identify whether repelled points are semantically related, nor establish why recall worsens. They reject this dose/selection/kernel recipe in this single development trajectory, not all hard-negative methods. No fresh confirmation was needed to reject a failed screen.

## Validity and remaining reporting corrections

The first treatment attempts were invalid: the active rank-window branch bypassed injection, producing models identical to ordinary. Those artifacts remain preserved and charged. In the repair, the hook executes after both sampling branches; an actual-fit canary checks treatment divergence and unchanged off-path behavior. The ordinary model was reused. Independent final audit verifies all three resulting parameter states differ, checkpoint file hashes match scoring provenance, all 60K manifests agree, and saved per-query arrays reproduce the reported means. Reported 44.24M injected slots count sampled batches, including skipped/prefetched batches; they are not all successful optimizer exposures.

The severe-false-join diagnostic yields zero for every head on its 1,800-point internal panel. **Zero versus zero does not demonstrate a 20% reduction.** The first scoring JSON incorrectly sets this subcheck true and ratio zero; Codex requested a preserved-v1/corrected-v2 report with undefined ratio and an uninformative diagnostic. The recall failure determines the verdict regardless. No claim about the cause of this diagnostic's degeneracy follows from its zero counts. Its unordered numerator and directed denominator also require clear labeling.

Archived core, sampler and miner match the current files at audit. The archived trainer predates the final addition of refresh viability checks and exposure reporting; the observed diff contains those changes. Training imported live files, so archived source copies are not proof of immutable runtime execution. Random stage pair arrays and full training-stat persistence were also requested for closeout. These provenance limitations remain explicit rather than silently credited as complete.

Total charged GPU time is **5,089 seconds (1.414 hours)**, including the invalid attempt and preparation, below card011's 7,200-second cap. Card012 is preparing the fixed candidate pool and real step-resume machinery for error-directed replay. Its original 9,000-second cap and card013's 5,400-second cap remain unchanged.

## 19:43 UTC closeout update

Runner corrected the severe-join subcheck to null/not-demonstrated and preserved the earlier JSON. Independent comparison confirms every quality mean is unchanged and the overall gate remains false. Unsupported semantic and outside-k60 explanations were removed. Missing random-stage arrays are explicitly disclosed; no reconstruction was requested. The retrospective core/sampler hash match is accepted, while the archive's trainer mismatch remains documented above. This is not complete immutable runtime provenance.
