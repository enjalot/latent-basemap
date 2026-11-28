# Card088 frozen positive-support continuation protocol

Frozen by root before any Card088 GPU work, 2026-09-13. This final implementation protocol resolves the CPU draft; the draft remains preserved. Owner deadline: 2026-09-13T23:50:55Z. Cards085 and086 remain ahead and unchanged. This document is not a GPU release.

## Question and controls

Test whether spreading a fixed number of attractive pair slots over a broader same-support neighborhood improves the existing DINO2M3D map. Both NEW arms start from the exact original023 half-scale endpoint, fresh AdamW, constant LR1e-4 and60K successful positive-LR updates. Keep original15-derived kernel radii, batch16384, positive fraction0.1, binary labels, uniform nonself negative primitive, base weight1/band weight1/tanh cap4, and no auxiliary loss. Historical075 is an external practical guard, not the matched control.

Preserve the ordered original15 training-local neighbor IDs. Append the closest45 eligible points outside self AND that original15 set, using the fixed2M stored FP16 features and an explicitly FP32-normalized dot-product search with TF32 off. Resolve exact score ties by ascending training-local ID. Retain the46th eligible boundary score. This is not certified global ranks16–60. New search arithmetic can disagree with the preserved original15; report that separately without replacing those IDs.

Two common120M-endpoint tables have exact integer weights: original15 uses6 on each original neighbor and0 on extras; mixture uses3 on original neighbors and1 on extras. Each source row has mass90 in both arms; mixture allocates45 to each group. Replacement CDF uses FP64 and right-side inverse lookup, never an epsilon floor. Zero-weight edges must never be sampled. Positive zero-width probability must be <=1e-10 on the actual CUDA CDF, with count and mass reported; the integer recipe is expected to have none.

## Cadence and randomness

Both arms use30M positive draws per logical epoch over120M endpoints. This preserves the original15N batch/tail cadence while changing support allocation. Negative sampling remains the original seed42 primitive; positive draws use a separate generator seeded88130 plus logical epoch. Reconstruct epoch from durable attempted-batch counts; persist the complete logical draw vector and within-epoch cursor at step checkpoints. Do not infer exposure from successful dose: retain actual attempted AND successful positive/negative slots, short tails, original15/extra45 counts and skip reconciliation. Report AMP-dependent differences rather than claiming identical successful noise exposure.

Device admission must establish true512-node production-model full-state mid-epoch and real epoch resume twins, wrong identity rejection, target/weight/zero lookup correctness, meaningful treatment exposure and differing positive IDs/endpoints, and adapter restoration of the original production sampler. This is not a full2M epoch-resume proof. Full2M preflights additionally verify actual CDF, first-attempt negative ID/RNG parity,500/3500 successful updates and measured epoch construction/checkpoint costs. Both arms must fit the complete60K dose without truncation.

## Search audit and resource admission

Run a tiny independent search/precision canary and three full-support timing windows before full graph search. All search work is charged. Full search uses bounded tiles and streamed outputs with source identities and per-chunk hashes. The fixed64-row audit exhaustively scans the full support using FP64-normalized CUDA dot products and independently implemented NumPy ordering; verify retained candidates and stored scores within4e-6, report recall and boundary ties. This is a sampled full-support numerical audit, not exhaustive CPU or every-row FP64 certification. Preserve prior attempts and stop on material disagreements or bad source rows.

Card cap4800 GPU-occupancy seconds including graph, all preflights/canaries, loading, retries, checkpointing and controller; each arm cumulative1600s. Graph plus preparation cap1500s and at least3000s measured post-graph reserve. The4800s envelope is not evidence the experiment fits. Measure full-dose estimates and stop before training if joint caps or deadline cannot hold. No dose reduction or hidden cost exclusion.

Use both actual external GPU leases. Global VRAM<30GiB. GPU process-tree RSS<=32GiB while root CPU work is capped16GiB, preserving owner aggregate48GiB; service memory and no-swap enforcement are required. A larger GPU allocation needs explicit root serialization and a revised bound before release, not an assumption based on physical host RAM. Runtime, final protocol, quality protocol, graph/input/preparation identities and fresh PASS receipts are bound before dependent stages.

## Quality and interpretation

The separate frozen card088-quality-prereg.md is normative: one primary mixture-minus-original15 R_NX AUC gain>=0.005 and paired95% lower endpoint>0, plus ALL prespecified source/sparse/geometry guards against original15,075 and023. Root owns CPU scorer and independent audit; trainer never declares quality. Existing exposed10660/250K and1800-panel instruments are retained; no fresh-seal access, whole-corpus projection or public replacement.

Counterevidence remains: earlier corrected Jina/MiniLM mid-near experiments and the300K adaptive-neighborhood screen hurt recall. This broader-neighbor allocation is not PaCMAP second-of-six sampling or a second mid-near loss. Card087 motivates checking visible candidate quality but does not identify the mechanism or demonstrate this remedy. One initialization and exposed-query continuation results remain development evidence.
