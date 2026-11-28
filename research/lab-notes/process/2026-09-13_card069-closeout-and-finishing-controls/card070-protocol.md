# Card070: separate gentler finishing from additional training

Registered 2026-09-13 before the new high-LR arm or its quality outcomes. Existing owner authority ends23:50:55UTC.

## Why this comparison

Card069's compressed8D warm start failed: R_NX AUC was0.00414 below ordinary3D continuation (paired95%CI [-0.00752,-0.00091]); global CPD and trustworthiness guards also failed. The matched ordinary continuation improved B250 from0.72426 to0.73506 and AUC from0.27361 to0.28613. That observation confounds extra dose, optimizer reset and a lower learning rate. This card isolates the learning-rate difference while matching the first two.

The original Parametric UMAP paper describes minibatch neural optimization (https://pmc.ncbi.nlm.nih.gov/articles/PMC8516496/); its documented training epochs count differs from nonparametric UMAP (https://umap-learn.readthedocs.io/en/latest/parametric_umap.html). Our comparison therefore specifies successful optimizer updates and actual clocks. Neither source establishes this exact finishing recipe. Earlier Card008 examined finishing LR for anchored arrival updates, a different task; its failed gates remain unchanged. No inference from t-SNE exaggeration or an inaccessible2026OpenReview paper is used to admit this trial.

## Frozen experiment

Reuse Card069 `continued` as `gentle`:60K successful updates at constant1e-4, fresh AdamW from the Card065 random3D endpoint. Train one new `high` arm from EXACTLY those same parent tensors for60K successful updates at constant1e-3. Both optimizers start fresh; all graph, scale, architecture, seed and batch settings identical. This compares two complete continuation recipes, not identical sampled exposure: rank-window negatives depend on current coordinates and AMP skips may differ. Both parents and doses are identical; only configured LR differs.

300K fixed15 graph,1536D stored inputs,3D output,full Card013 radii,seed42,rankwindow75000,batch16384,pos_ratio.1,AdamWwd.01,clip1,device_fp16. No auxiliary loss, no core edits. Retain20/40/60K snapshots plus genuine step/epoch resume checkpoints; only60K endpoint is primary. No training-row selection or PCA intervention. CPU and GPU actual-parent identity/forward checks plus genuine resume twins and wrong identity rejection before admission.

## Frozen quality policy

Primary: gentle minus high inverse-K R_NX AUC >=.01 and paired source-stratified95%CI>0 (8000 resamples,seed70070). Require gentle AUC to exceed original3D by at least.005. Against BOTH high and original3D, require equal-nine B250/B2000 loss<=.005, each source<=.01, sparse deciles8-10 pooled<=.005 and each<=.01, T15/C15 loss<=.005, radius Spearman and disjoint-pair global CPD loss<=.01. Same exact tie-aware250K reference and exposed1800co-ranking panel as069. Point-margin guards are not formal noninferiority intervals. Query resampling is conditional on these trained heads, not seed-level uncertainty.

The gentle arm is reused because its development result suggested this question: this is an outcome-informed follow-up with a prospectively frozen NEW control contrast, not independent confirmation of069. Do not promote the already-observed improvement simply because a control was added. All earlier gates immutable. Independent numerical score audit required; no public replacement or full-corpus projection. If the LR contrast is negative, treat extra training as the simpler working explanation rather than claiming the low rate caused improvement; optimizer-reset effects remain unisolated.

## Resource limits

One new GPU arm,2400exclusive-GPU seconds including initialization/resume canaries, full-graph500/3500-step measured preflight, attempts and controller overhead. Per-arm cumulative1500s; exact full dose admitted or stop, never trim. Both GPU leases; globalVRAM<30GiB,MemoryMax16GiB,two maththreads. Rolling owner ledger and deadline enforced. CPU scoring/audit separately bounded1800s each and notification durably queued. Stop on missing/invalid receipts; a false scientific gate is honest completion.
