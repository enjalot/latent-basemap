# Card033 — conditional 4M 3D test of the half-strength local-scale kernel

Root issues CPU preparation under the active autonomous research window. GPU release is CONDITIONAL on Card031 passing every unchanged fresh-confirmation gate and its independent audit. If that confirmation fails, do not train this card merely to keep the GPU occupied. Root chooses a different next question. Hard end remains2026-09-13T01:52:44Z.

## Scientific contrast

Two fresh 4M full1536 DINO 3D heads: ordinary binary directed15 graph objective versus half-strength local scale d2/sqrt(r_i*r_j). Reuse the exact Card015 initialization (parameter hash b261492f84aa24bd), seed42, constantLR.001, batch16384, positive fraction.10, fneg1, neg_tanh4, and proportional rank-negative window1M. All anchor/replay/derivative/collision/shape-floor interventions are off. Train exactly800K successful positive-LR updates each, preserving Card018/023's updates-per-support-row ratio. AMP skips are charged and do not count toward dose. The graph, initialization, dose and every non-kernel setting match between arms.

The 4M draw preserves the original Card018 real-only2M rows and order, then adds2M uniformly sampled eligible real-image rows from the same original pool, seed33033. New additions exclude the original draw, common reference/validation, recorded confirmation/reserve/query panels, and recorded recent inspection/support sets. Existing prefix membership is preserved; do not claim the entire prefix excludes historical band-inspection rows. Fresh031/032 queries lie in the complement and remain disjoint from all4M support.

New rows use original rawFP16 ->FP32L2 ->FP16; original prefix input bytes are reused exactly. Both training arms consume the same storedFP16 input values via the existing device_fp16 path. Set the existing resident budget to14 decimalGB to admit approximately12.77GB of features+directed edges; do not add a new precision path. GlobalVRAM<30GiB, RSS<48GiB. No forced fallback or automatic int8 quantization.

## Graph and radius admission

Use a streamed exhaustive FP32 dot-product search with TF32off over normalized stored input values, explicit identity-self exclusion and top15 selection. Keep the4M FP16 bank resident (~12.3GB), queries4096 and reference chunks131072; measure the full graph cost before committing. Persist query-block progress and input/code identity for resume. Store direct FP64 squared distances to the selected15 normalized neighbors, rather than interpreting rounded inner-product distances as radii. Raw radius is sqrt(mean squared distance); normalize by the training95th percentile, clamp below1e-6, then take the square root for the half-strength Hook C input.

Admission requires finite nonnegative distances, unique valid nonself neighbors, exact row identity, floor fraction<=.001, and an independent exact-neighbor/distance check on a preselected128-row panel. FP32 boundary alternatives are disclosed with tolerance; no ANN implementation or unmeasured precision claim is substituted. Any graph/training cost or correctness failure stops admission without reducing the intended draw/dose.

## Resources and validation

Whole card cap32400GPU-stage seconds (9h), graph<=1800s, each training arm<=14500s cumulative, remaining preparation/checkpoint reserve within the whole cap. A prospective full-path graph timing check and a real 4M-device training timing check must both fit their remaining caps and the wall deadline. These are maxima, not predicted use. CPU scoring runs outside the GPU lease. Root may schedule independent admitted GPU work before this card; no concurrent heavyGPU use.

Use an isolated worktree and hashes of loaded runtime files. Genuine resumable step checkpoints every100K plus epoch checkpoints; inference snapshots100/200/400/600/800K. Bind graph/input/radius/init hashes, arm, LR/schedule, device budget, precision and dose into resume identity. Require real device resume equivalence and wrong-arm/radius/identity rejection before production. Completion validates exactly800K positive-LR updates, every expected snapshot/checkpoint, positive constantLR, shared initialization and active/absent radius intervention as appropriate.

## Frozen evaluation

Use the original common250K reference and development queries, exact3D FP64 retrieval, original encoder-radius deciles and1800-query continuity panel. Primary half-minus-ordinary radius Spearman gain>=.05 with source-stratified paired95%CI>0. Require equal-nineB250/B2000 loss<=.005, every source loss<=.01, sparse8–10aggregate loss<=.005, every sparse decile loss<=.01, continuity loss<=.005. AND all gates. Comparison with the2M heads and natural weights is descriptive; this is a new matched4M contrast, not a causal estimate of support size alone.

Use held-back800K endpoints for the declared verdict; intermediate snapshots are engineering/diagnostic artifacts and cannot substitute for a failed endpoint. Card031 is a prerequisite result, not a new independent confirmation for these future4M-trained heads. Root must separately freeze any later new-query evaluation before deployment. No public model replacement or larger projection follows automatically.
