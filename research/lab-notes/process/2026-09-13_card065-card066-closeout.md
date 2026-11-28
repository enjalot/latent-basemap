# PCA initialization and full-reference collapse repair: audited closeout

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/`; [hashed receipts](2026-09-13_card065-card066-closeout/receipt-hashes.json).

Card065 and Card066 are complete, independently audited negatives under their unchanged prospective gates. These are useful limits on two different interventions; neither is a public map replacement.

## Card065: PCA initialization did not help this recipe

All three fresh starts completed60K successful graph updates. The PCA-supervised start was verified to reproduce training-only PCA targets before graph training; this was not a failed initialization implementation. Global disjoint-pair distance correlation finished at0.172741 for random,0.156934 for shuffled supervision,and0.121746 for PCA. PCA-minus-random97.5%CI[-0.097153,-0.005405] is negative; PCA-minus-shuffled[-0.083362,+0.012977] is inconclusive. Primary+0.03 gains were unmet and continuity/sparse guards also failed. The independent audit passed1,986checks. This does not imply all informative initialization fails; it closes this tested neural PCA initialization recipe.

All preparation, two early identity/resume validation stops, canaries, timing probes and training charged3413.339s against5400s. Failures and original releases remain preserved. Three arms trained under isolated runtime32fa581. No historical gates relaxed.

## Card066: a small-reference repair gain shrinks at full scale

Truth now uses103,813,802reference rows, excluding the union of2948targeted/general queries. Same queries as063, newly computed full-reference encoder neighbors: a reference-scale test, not new-query replication. The original250K truth is not reused.

| Targeted cohort | Teacher B15 | Fixed repair B15 | Difference | Paired97.5%CI |
|---|---:|---:|---:|---:|
| ordinary2M | .00028574 | .00638021 | +.00609447 | [.00453131,.00784859] |
| half4M | .00054059 | .00930990 | +.00876931 | [.00688697,.01072166] |

Both gains are positive and below the0.03 practical threshold. Every other recall/source/sparse/T/C/movement/unchanged-coordinate guard passes. Therefore neither full-reference operator passes. This preserves063's genuine250K result while limiting its applicability at103.8M scale. It is not zero benefit, evidence of universal band repair, or certification of either base head. The public default remains unchanged.

Truth audit passed18,035checks: every retained candidate independently reconstructed; full CPU reference scans repeated for three fixed queries, not all2948. Map-quality audit separately repeats fixed full-reference distance/tie probes and comparisons; its scope is in the receipt. Map-side GPU stage took151.144s against1800s; preflight conservatively estimated752.36s. CPU score23.90s/audit24.80s are separate from GPU occupancy. The source-aware density of competition changes both map retrieval and encoder truth; fixedB15 measures the same small inspection budget against a much larger population.

## Next: Card067 output dimension

A bounded diagnostic tests8D output versus the completed065random3D control. It preserves hidden initialization, matches total initial training RMS, and uses the same300K graph/full radii/60K dose; five independently initialized output rows are added. No supervision or extra loss. The primary is multiscale neighborhood-overlap AUC gain>=.03 with a positive paired95%interval, plus local/global retention guards. A training-only PCA3 readout is diagnostic only. One seed and exposed development queries; no intrinsic-dimension or band-causality inference.

CPU initialization and independent measurement canaries passed. A prelaunch validator incorrectly assumed n_components was present in checkpoint config; it now checks actual output tensors plus bound identity. That stopped controller and prior CPU preparation are preserved; initialization was rerun under d9dd325, no scientific settings changed. GPU device scale, genuine midpoint/epoch resume and wrong-identity tests pass. Measured500/3500-step preflight admits the full new60Karm at1156.81s including reserves, within1500s per-arm and2400s total caps. Training began05:45UTC under both leases. Scoring and independent audit are durably queued, with their sources frozen before outcomes.

The GPU pause between066completion and067admission was used for result/metric review, bounded protocol and implementation, CPU initialization, resume-validator repair and checks. No filler or duplicate control training. Owner window remains authorized through2026-09-13T23:50:55Z.

Primary background: [Parametric UMAP](https://arxiv.org/abs/2009.12981); dimension comparison is our experimental adaptation. The broader literature check also revisited [PaCMAP](https://www.jmlr.org/papers/volume22/20-1061/20-1061.pdf); no PaCMAP result is claimed by this pilot.
