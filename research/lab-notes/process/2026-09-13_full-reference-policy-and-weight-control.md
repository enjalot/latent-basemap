# Full-reference policy results and a matched base-weight control

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card078-full/`, `gsv:/data/latent-basemap/sandbox/card079-code/`, `gsv:/data/latent-basemap/sandbox/card079-train/`. [Immutable sources, result and audit receipts](2026-09-13_full-reference-policy-and-weight-control/).

## Card078: full-corpus diagnostic qualifies the earlier pass

All **103,816,750** DINO rows projected through the fixed073 ranked and075 uniform2M heads, with original023 coordinates/counts reused from035. GPU stage **1,078.879 seconds**, below2,400. CPUscore272.214seconds and independentaudit33.384seconds; **2,099 checks PASS**. No new training or embedding. Output/source hashes, count census, nested references and direct-distance tie audits pass.

| Reference size | Original B250 | Ranked B250 | Uniform B250 | Uniform at 0.1% budget |
| --- | ---: | ---: | ---: | ---: |
| 250K | .74733 | .76237 | .76326 | .76326 |
| 1M | .61111 | .63741 | .63807 | .80719 |
| 4M | .38652 | .42156 | .41422 | .82652 |
| 16M | .20385 | .22763 | .22178 | .83733 |
| 103.8M | .07407 | .07711 | .08030 | .84874 |

Equal-source means. The900 fixed query IDs are excluded from all reference tiers, whose encoder truth is recomputed separately. Natural-corpus weights and per-source results are retained. At full reference, uniform-minus-ranked B250 **+.003185**, paired95%CI **[-.003113,.009113]**, and uniform-minus-original **+.006222 [-.000444,.012963]**: neither establishes a fixed-budget advantage. Uniform-minus-original at proportional B103816 is **+.010148 [.001704,.019037]**, but inspecting103,816points is not fixed-effort browsing.077's new-query/250K-reference pass remains valid under its different contract; it does not establish dense-corpus browsing superiority. No078promotion gate or public replacement.

Full-reference radius Spearman original/ranked/uniform=.655946/.676987/.655341. Descriptive point comparison, no radius confidence bound registered here. All-final-inactive counts145/34/15 out of103.8M identify a rare exact constant-output mechanism; they do not prove other bands or semantic ambiguity are absent. These900queries were already exposed; not fresh confirmation or seed replication. [Detailed result](2026-09-13_full-reference-policy-and-weight-control/card078-result.md).

## Card079: change base weight while retaining uniform sampling

Registered before reading078quality outcomes. One new2M3D60K continuation from023parent restores the ranked recipe's **base negative weight (0.5)^.75=.5946035575**, keeping uniform nonself sampling. Reuse075uniform base1,073ranked base.5946, and originalparent controls. Same data/graph/half-radii,LR1e-4,freshAdamW,clip1,batch16384,pos.1,seed42. The override applies before the unchanged additive distance-band term and the existing weighted-loss denominator. Weight is not simply an isolated force multiplier after normalization. This third cell tests base weight within uniform sampling and policy at equal base weight; it does not estimate a full2x2 interaction. Geometry-dependent band exposure and AMP skips can differ; ranked-refresh RNG differences remain in the sampling-policy contrast.

Primary: radius Spearman gain>=.005 over075uniform and paired95%CI>0, while retaining R_NX AUC within.005. Both originalparent and075uniform must pass equal-source/per-source/sparse/T15/C15/radius/CPD point guards. Only final60K endpoint selects. Exposed development, no confirmation/public replacement; previous thresholds remain immutable.

Isolated branch **card079-uniform-base-weight**, commit **b667368 pushed**. Minimal default-off core override; independent CPU loss/gradient/positive-weight/denominator/invalid-value controls11PASS, gate conjunction6PASS. Actual device canary12PASS: lower-weight endpoint differs, disabled override and override1 match model/optimizer/sampler/RNG bitwise, midpoint and epoch resume match, wrong weight/policy/LR/warm/arm reject before restoration. Frozen117-file runtime and full admission identity; exact parent tensors verified. Inference export is a standard head; training recipe/override is recorded in immutable admission, manifest and resumable checkpoint identity.

Full2M500/3500-step timing predicts **1,260.58 seconds** including serialization reserve for the full arm. Cardcap2,400seconds including prep/attempts/controller, cumulativearm1,500; bothGPUleases,globalVRAM<30GiB,service32GiB,deadline23:50:55UTC. Actual preflightVRAM8.45GiB. Production started09:43:15UTC. Genuine epoch+20/40/60K step checkpoints, strict positive-successful dose and independent CPU score/audit automatically follow. No extra control training; no dose truncation.

[Measurement article](http://gsv.local:5194/explorations-measuring-quality) updated with the full-reference table and budget interpretation; production build and direct/reload1100/400/320px checks pass. Article source archived because that project has no remote. Root owns interpretation and next allocation; current successor training proceeds independently of078's descriptive result.
