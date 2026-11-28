# Card073: matched finishing rates on the2M half-scale3D head

Registered2026-09-13 before new fitting/outcomes. Existing owner window ends23:50:55UTC. Card070 showed a positive but sub-threshold gentle-vs-highLR multiscale gain (+.00810 CI95[.00498,.01127],bar.01), all retention guards passed. Original070FAIL remains. Card071 showed that the existing4M finish improved recall but harmed multiscale overlap/T/C: no blanket scale-up claim.

## Intervention and controls

Start BOTH arms from the validated Card0232M half-scale3D endpoint (the recipe also had a positive fresh-source check in031). Give60K additional successful updates with fresh AdamW: `gentle` constant1e-4 versus `high` constant1e-3. Parent400Kdose is identical for both. Reuse original parent as a zero-extra-cost baseline. This tests the complete two-rate finishing comparison at2M; not a claim that learning rate alone determines geometry, nor a replication of300Kfull-scale or4Mhalf-scale contexts.

Reuse the exact2M DINO1536 substrate, fixed15 graph, IDs and half-strength radii from023 via immutable content-hashed aliases. No data pull/re-embedding, no new graph. Ranknegative window500K (25% of2M),batch16384,pos_ratio.1,seed42,AdamWwd.01,clip1,device_fp16. No auxiliary losses; unchanged current core. Same named warm tensors,3Darchitecture and dose; no identical sampled-negative claim because ranks depend on coordinates and AMP skips may differ. Parent model configs are overridden explicitly for LR/dose and recorded.

Snapshots20/40/60K plus genuine step/epoch checkpoints, exact60K successful positive-LR updates. Real512-node canaries verify midpoint and epoch resume under BOTH LRs and reject wrong arm/warm/scale/dimension/LR identity. No LR or dose change after admission. Model exports and retained checkpoints strict-validated independently of scoring.

## Frozen quality screen

Single primary: gentle minus high inverse-K R_NX AUC >=.01 and paired source-stratified95%CI>0,8000 resamples seed73073. Require gentle AUC >= original parent +.005. Against BOTH high and parent: equal-nine B250/B2000 loss<=.005, each source<=.01; sparse deciles8-10 pooled loss<=.005,each<=.01; T15/C15 loss<=.005; radius Spearman and disjoint-pair global CPD loss<=.01. All point-margin guards. Same250K reference and exposed1800co-ranking panel; retain query arrays and exact tie accounting. No outcome selection from intermediate snapshots. Independent arithmetic/distance audit required. One seed/development data: no automatic fresh confirmation or public replacement; do not reopen old031/037/053gates.

## Resource and readiness bounds

3600exclusive GPU seconds including canaries, actual2M500/3500-step preflight, attempted runs and controller overhead. Per-arm cumulative1500s; admit BOTH complete60Karms or stop without truncation.3500steps do not reach a2Mepoch: separately measure full checkpoint serialization and reserve it for production step/epoch saves; actual cross-epoch resume is tested on the small graph. Both GPU leases,globalVRAM<30GiB,MemoryMax32GiB for the2Mdevice-bank loader,two maththreads. CPU scoring separatelyMemoryMax16GiB and1800s each scorer/auditor. Any concurrent CPU preparation capped8GiB, joint planned caps<=40GiB excluding normal host services; inspect actual usage. Rolling ledger and owner deadline enforced on each stage. Mandatory GPU admission follows frozen CPU code/data/scorer checks. Honest false scientific gate is valid completion.
