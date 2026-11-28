# Card088: positive support allocation on a fixed 2M map

Root CPU-preparation scope, 2026-09-13. No GPU release yet. Owner research window ends2026-09-13T23:50:55Z. Card085 and Card086 remain unchanged and ahead in the queue.

## Question and motivation

Does spending the SAME number of attractive pair slots across a broader neighborhood improve multiscale quality of the existing DINO2M3D map? This is distinct from086's weighting within15 endpoints, changing kernel radii, adding total attraction, or PaCMAP second-of-six random mid-near pairs. Card087's full-density distance deficit motivates investigating candidate quality; it does not establish this training mechanism as the cause or fix.

Negative prior evidence matters: corrected Jina factorial and MiniLM2M mid-near runs hurt recall; Card010's adaptive300K2D graph also hurt recall. No matched fixed2M3D broader-support comparison was found in the scoped archive. This is a bounded exploratory continuation screen, not evidence that wider graphs help.

## Proposed matched design for CPU feasibility review

Two NEW arms from the exact original023 half-scale2M3D endpoint, fresh AdamW, constantLR1e-4,60K successful updates each, unchanged075 uniform negative recipe and original15-derived kernel radii. Same support/features, batch, binary labels, pair-loss reduction, noise law and weighted-CDF replacement mechanism.075 is an external practical reference, not the newly matched control.

Use a common60-target-per-row endpoint table: the exact original15 IDs plus the closest45 eligible targets outside those IDs in a NEW audited same-support search. Keep original15 ordering intact. Name the extra set 'closest45 outside original15', not certified global ranks16–60 unless numerical agreement establishes that. No evaluation or other-support kNN substitution.

Control has nonzero weight only on original15. Treatment gives half of each row's positive probability mass to original15 and half to the additional45. Both expose the same60-column shape and replacement implementation; intentional zero control weights are allowed but must never be sampled. No epsilon floor or hidden extra positive slots. A useful candidate implementation is near weights1/far0 for control, near0.5/far1/6 for mixture; actual stored weights and normalized per-row masses must be audited. Equivalent CPU-efficient representation may be proposed before the protocol is frozen; do not silently change pair law.

Graph search must use the stored fixed2M feature contract with explicit normalization/precision and self exclusion. Existing15 hashes/provenance remain intact. First inspect existing exact graph builders and costs; pin chosen code and require a fresh measured device preflight before any full search. Independently check selected candidates and a sampled exhaustive search. Record ties, old15 membership agreement, recall at the required extra-target boundary, and any precision disagreement. Search failures are engineering failures, not scientific negatives.

## Prospective quality design

Root owns scorer end to end. Primary mixture-minus-new-control R_NX AUC gain>=.005 with paired95% lower bound>0 on the existing exposed1800 panel. Keep common250K/10660 query/reference IDs and source/sparse retention guards; also compare against original023 and external075 as practical guards. No threshold change from outcomes. Exact guards must be frozen before training after root integration review. Distance regret is descriptive, never a rescue for failed gates. No fresh confirmation, full-corpus projection or public replacement is authorized by this draft.

## Engineering and resource envelope

Planning envelope4800 GPU-occupancy seconds INCLUDING graph, canaries, calibration if any, two measured full-dose training stages, checkpointing, retries and controller time; this is a ceiling for prospective admission, not a promise the recipe fits. Graph/preparation may use up to1500s only if measured joint admission still leaves both full60K arms and reserves. Each training arm cumulative<=1600s. Stop or request root revision if joint cost cannot fit; do not truncate dose. Use external actual dual leases and the owner rolling ledger. Global VRAM<30GiB, aggregate host RSS<48GiB, no concurrent heavy GPU job, no GPU stage can exceed the authority deadline.

CPU readiness should quantify storage/device footprint of120M endpoints/CDF (or propose a law-equivalent bounded representation). Keep actual attempted/successful positive/negative exposure including skips and tails, row-mass/zero-weight CDF diagnostics, independent noise RNG, loadable snapshots and genuine resumable step/epoch state. Real device controls must prove off-path behavior, zero-weight exclusion, target/weight identity, wrong graph/law/parent/recipe rejection, and full-state resume. No graph build, device canary, training or root release during this CPU scope.

## Handoff

Runner owns isolated CPU feasibility/runtime preparation only; root owns final design, scorer, review, release and claims. Existing085/086 files and services are not to be edited. Retain the archival counterevidence and all scientific/precision limitations in readiness. Root may stop this proposal if cost, data or evidence makes it uninformative.
