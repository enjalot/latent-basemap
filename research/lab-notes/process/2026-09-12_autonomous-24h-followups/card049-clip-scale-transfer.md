# Card049 — conditional CLIP transfer of half-strength 3D local scaling

Registered September12 19:40 UTC, before building CLIP truth or inspecting any new CLIP outcomes. Existing owner24h authority; CPU preparation now, conditional GPU after040 only. The existing033→029→032→035→037→034→038→040 queue retains priority. No GPU launch is authorized by this preparation note alone; root must issue a hashed release after CPU review. Whole-card GPU cap3600s including graph, canaries, preflight, failed attempts and training; per-arm1100s; original hard deadline2026-09-13T01:52:44Z. Three unchanged60K arms or honest admission stop; no dose truncation.

## Practical question

The half-strength3D recipe has a fresh-query DINO2M success. Does it give a useful tradeoff for the already available512-dimensional Monet CLIP embeddings? This tests transfer of an intervention to a cheaper input pipeline, rather than another seed of DINO. It is not a direct semantic ranking between encoders, a new100M CLIP demo, or a validation of image/text alignment.

## Fixed data and precision

Reuse the original Card010300K training row IDs and source labels, plus the original eval-common-v2250K reference and10,660 validation IDs/nine cohorts. Reuse the same1,800 continuity-panel row selection. All selections remain fixed and training/reference/query disjointness must be proved. Gather rows from existing `gsv:/data2/monet/pool-20m/clip512.f32.npy` using the same global-row namespace; source manifest says19,344,847×512, aligned by provenance. No remote data transfer or embedding generation. Verify all row/source joins, finite nonzero input and raw-file fingerprints before/after reading.

Build FP32-normalized inputs stored in FP16, retaining original row IDs. Training uses the standard device-FP16 path. Graph and encoder evaluation use cosine normalization of those stored vectors; CPU model scoring uses FP32 normalization of those same inputs. Record the quantization/normalization contract. Compute a NEW CLIP fixed15 training graph, CLIP query→reference15 truth and CLIP encoder radii/deciles. Do not reuse DINO graph, truth or radii. Exhaustive GPU FP32 inner products with TF32 disabled; independent blocked FP64 checks on128 predeclared training rows and18 validation rows. Material rank errors above4e-6 stop admission; ties and near-ties are reported. No source or cohort is removed for poor quality.

## Matched recipe

Use the proven core/sampler at8b7ecab under an isolated execution worktree. Fresh3D MLP, input512, same hidden architecture/width2048 as the ordinary3D DINO pilot. Seed42, one saved initialization shared across all three arms; no copying incompatible input weights from DINO. LR.001 constant, AdamW weight decay.01, clip1, batch16384, positive fraction.1, rank-negative window75000, fneg1, tanh4, exact60K successful positive-LR updates. All arrival/replay/derivative/collision/correlation interventions off. Save20K/40K/60K inference snapshots and real step+epoch resumable checkpoints with full identity/RNG/optimizer/loader state.

Arms: ordinary3d (scale hook off), half3d (r_i=sqrt(max(encoder training15-radius/train-p95,1e-6))), shuffled_half3d (same radii permuted within each source, seed49049). The core kernel is d_map_squared/(r_i*r_j). A shared denominator control is not substituted for location-specific shuffled radii. Reject nonfinite/zero radii or a floor fraction above10% before training; report source distributions.

## Prospective useful-tradeoff screen

Only half3d is a candidate. All checks must pass:
- Local-radius Spearman gain≥.05 over ordinary, paired95% interval above0; half-minus-shuffled interval above0.
- Equal-cohort B250/B2000 loss≤.005 versus BOTH controls, and each cohort loss≤.01 versus BOTH.
- CLIP encoder-radius deciles8–10 aggregate recall loss≤.005 and each decile loss≤.01 versus BOTH at both budgets.
- Continuity loss≤.005 versus BOTH, on the fixed1,800-point panel with NEW CLIP truth.

Use2000 source-stratified paired query bootstraps, seed49049. Persist all IDs, source groups, truth, coordinates, per-query arrays and source/decile tables; exact low-dimensional distance/tie-aware recall helper remains unchanged. Severe-join counts descriptive only. This is one-seed development evidence, not a deployment or full-corpus claim. DINO/CLIP own-truth values must not be interpreted as comparative semantic quality.

## Engineering and scheduling

CPU data build cap6GiB/1200s. Actual device canary must verify512-D HookC, shared init, off-path identity, genuine mid-step and epoch-crossing resume, wrong-arm/radii/data rejection and successful dose accounting. Device preflight measures full300K fits at500/3500 successful updates with checkpointing, includes graph/prep charges and a120s reserve, and requires all3 arms within the remaining3600s and wall window. No CPU inference substitute for device timing. Global VRAM<30GiB; training RSS<32GiB; both GPU leases. Atomic per-card and24h ledgers. CPU scoring/audit can overlap later authorized GPU work. A failed scientific screen changes no earlier gate.

Pre-GPU engineering refinement: the longer preflight uses3500 updates, ensuring it crosses the real300K graph epoch boundary and includes an epoch checkpoint. The original500/2500 proposal would stop just short of that boundary. Training dose, gates and time caps are unchanged; no049GPU has run.
