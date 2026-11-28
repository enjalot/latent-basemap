# Uniform-negative policy passes development; scale and query confirmation follow

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card075-scoring/`, `gsv:/data/latent-basemap/sandbox/card076-train/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card077-confirmation/`. [Frozen protocols, source and receipts](2026-09-13_uniform-policy-pass-and-confirmation/).

**Card075 passes its development screen.** Uniform versus ranked 2M finishing improves inverse-K R_NX AUC by **0.01705**, paired95%CI **[0.01463,0.01948]**, above the0.01 advancement threshold. All27 recorded gates pass, including improvement over the original parent. Strict successful-dose/model/snapshot/resume validation and the independent1,467-check numerical audit pass. GPU occupancy1,095.68seconds, below2,400. The notification called this a learning-rate continuation; that is an inherited label, not the intervention. Original sources/notices remain preserved; subsequent queue labels are corrected.

| Metric | Original2M parent | Ranked finish | Uniform-policy finish |
| --- | ---: | ---: | ---: |
| B250, equal-nine | .76006 | .77186 | .77450 |
| R_NX AUC | .27591 | .27444 | .29149 |
| Trustworthiness@15 | .83778 | .82797 | .85597 |
| Continuity@15 | .86879 | .86801 | .87415 |
| Local-radius Spearman | .64401 | .65088 | .64525 |
| Disjoint-pair CPD | .08405 | .10305 | .11817 |

The intervention disables both the ranked sampler and its base negative multiplier, retaining the distance-band weight and tanh cap. It also changes RNG consumption. This is evidence for the combined policy in this context, not uniform sampling alone, identical sample exposure, or classicalUMAP. One matched training pair and exposed development queries do not establish seed robustness or universal dominance.

The radius caveat is material: uniform-minus-ranked rho−.00563, secondary95%CI[-.01107,-.00043]. The point loss is within the recorded.01 margin, but the interval includes larger losses. The pass is not confidence-bounded noninferiority. No old gates changed, and no public model replaced. [Full interpretation](2026-09-13_uniform-policy-pass-and-confirmation/card075-result.md).

## Card076: one new4M arm, existing matched control

Reuse053unchanged_half as a40K ranked continuation from the0334Mhalf3D parent. The new uniform arm has identical parent tensors, LR1e-4,40Ksuccessful dose,freshAdamW,4Mgraph and exact half radii. Thus the scale follow-up does not duplicate an existing control. New core versus053 differs only by five lines for an unused default-off LMC hook, explicitlyNone; diff archived. Runtime `card076-four-million-uniform-policy` committed/pushed `c6b181d`.

CPU sampler8/8,gate5/5,device resume/identity9/9 checksPASS. Full4M500/3500-step preflight and real checkpoint serialization predict1,016.44seconds for the complete arm plus120seconds extrareserve, within1,500per-arm/2,400whole-card caps. GlobalVRAM about15.3GiB duringpreflight; hostMemoryMax48GiB. Physicalhost123GiB/113GiBavailable checked; concurrentCPUprep cap8GiB gives56GiBplannedmaximum, not reliance on swap. BothGPUleases and23:50:55UTC ownerdeadline bind. Production started08:50:08UTC; automatic CPUscore/audit follows. Only40Kendpoint selects; original053/037failures remain.

A documentation-only inherited preflight label said2M/60K; corrected to4M/40K before GPU release. The firstCPUpreparation artifacts were preserved and preparation rebuilt under the final runtime hash. No training/outcome changed.

## Card077: new query-level confirmation of the fixed2M candidate

Freeze023parent/073ranked/075uniform model hashes before drawing10800queries,1200perninecomplementarysources. Reserve1800balanced panelqueries and900disjoint globalpairs. Exclude declared image training/replay/support IDs, prior scored queries, repair panels and recorded cloud-neighborhood IDs. The independent reservation audit passes56checks, including all selected raw rows reread from source. No exact raw-vector duplicates within this panel or versus037's rawqueries; this is not semantic deduplication. Prior full-corpus reference/coordinate exposure is explicitly allowed, so this is new query-level confirmation, not universally unseen data or a new seed.

The firstchecker invocation failed on indentation before checking data. Source and failedreceipt preserved; checker-only repair passed without rebuilding or redrawing the panel. Reservation plusfailedaudit+successfulaudit cost24.89CPUwallseconds and zeroGPUtime. Original reservation protocol is retained separately from the explicit pre-GPU encoder-precision addendum; no selection/quality-gate change.

Card077 is released behind076GPUcompletion, independent of076quality. Three fixedmodels, symmetric strictFP32projection, original250Kreference, exhaustiveFP32encoder truth and persistedboundarymargins. Reference-only FP64fidelity/cost canaries precede new-query outputs. IndependentCPUaudit checks every retained distance/radius and18full-reference queries, with frozen4e-6 squared-distance boundary tolerance; no claim of exactFP64ordering for allqueries. Primary R_NX uses independently computed1800-panel cosine ranks. Repeats075primary and retention thresholds, preserving allpoint-margin caveats. Separate rank/distance/bootstrap/gate audit follows. GPUcap900seconds,host16GiB,VRAM30GiB; bothleases/rollingwindow/deadline. No optimization or full-corpus projection; no automaticpublicreplacement.

The [measurement article](http://gsv.local:5194/explorations-measuring-quality) now explains the development pass and radius caveat. Build, native route/reload and1100/400/320px checksPASS. Article commit`e5aa522`, source and receipts archived here because the article project has no remote. Root owns075claimreview,076scale review,077confirmation and subsequent admissions.
