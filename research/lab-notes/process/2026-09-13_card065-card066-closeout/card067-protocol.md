# Card067: output-dimension diagnostic, 3D versus 8D

Registered September13 before new8D fitting or quality outcomes. Owner authority ends2026-09-13T23:50:55Z. This is a practical capacity diagnostic, not a public8D map or a claim about intrinsic dimension.

## Motivation

Card065's PCA start failed global distance ordering and continuity despite verified initialization. Card066 confirmed positive but sub-threshold full-reference collapse-repair gains. The next question is whether eight output coordinates recover materially more neighborhood structure under the existing training recipe. Parametric UMAP supports learned low-dimensional embeddings; this is our dimension intervention, not a replication of a published result. Primary background: https://arxiv.org/abs/2009.12981 . Multiscale co-ranking measurement follows our frozen Card058 policy.

## Matched recipe

Reuse Card065 random3D endpoint, including its unchanged300K fixed15 graph, full local radii,60K successful updates, constantLR.001, AdamWwd.01,clip1,batch16384,seed42,rankwindow75000,fp16device data. Do not retrain a completed control.

New eight-dimensional head retains exactly the same hidden tensors and first three output rows before a declared common affine scale adjustment. Append five independently initialized linear output rows with seed67067. Center all eight and match total centered training RMS to Card065's0.0016655577729554664 on the identical240Ktraining-only rows; independently forward-check scale/center errors<=2e-4. No supervision, loss change, external teacher or auxiliary term. New output rows and scale matching are part of the dimension intervention. The models cannot have identical output tensors; no claim of identical sampled exposure when model-dependent ranks or AMP skips differ. There are five additional output rows, so parameter count is not identical; report it.

Train exactly60K positive-LR successful updates. Save20/40/60K inference and genuine step/epoch resume checkpoints. Only60K used for primary test. Core remains unchanged; isolated frozen runtime, actual loaded-module hashes, immutable identity including output dimension and warm tensors. Genuine GPU midpoint+epoch resume twins, wrong-arm/warm/scale/dimension rejection,8D output/snapshot validation, and actual500/3500-step full-graph preflight precede training.

## Frozen measurement

CPU project both completed endpoints through the same common250K reference and existing queries. Recompute exact-tie recallB250/B2000, per-source and sparse-decile8–10 guards; reportB50/100/500/1000 too. On the same1800-query encoder panel, recompute exact-tie co-ranking R_NX inverse-K AUC and T15/C15. Primary8D diagnostic success requires mean per-query R_NX AUC gain>=.03 vs3D and paired source-stratified95% bootstrap CI>0 (8000 resamples, seed67067). This controls one primary contrast; query resampling is conditional on one trained pair, not seed-level uncertainty.

All guards against matched3D: equal-nineB250/B2000 loss<=.005, each source<=.01, sparse8–10 aggregate<=.005 and each decile<=.01, T15/C15 loss<=.005, radius Spearman loss<=.01, disjoint-pair global distance Spearman loss<=.01. These are point-margin screens, not confidence-bounded noninferiority. Descriptive CPD, neighborhoods and geometry do not replace the primary.

A training-only PCA3 readout of the new8D output is diagnostic only, fit on the same240Ktraining rows; no outcome-based fit/selection. Re-evaluate its neighborhood metrics to ask whether any8D benefit survives linear compression for viewing. It is not a prospective replacement candidate. Failing8D does not establish3D is optimal; passing8D does not establish dimension is the sole cause of bands or justify full-corpus deployment. Existing development queries are exposed, not fresh confirmation. Independent CPU score audit required before claiming a success.

## Bounds

One new GPU arm; total2400exclusive-GPU seconds including canary/preflight/failures/controller, per-arm1500 cumulative; measured whole-dose admission, no truncation. Both leases,globalVRAM<30GiB,hostMemoryMax16GiB,two CPUmaththreads,ownerwindow ledger anddeadline. CPU preparation and scoring charged separately with bounded services. Fail-closed readiness failure is not a scientific result. Preserve every attempt and unchanged gates.
