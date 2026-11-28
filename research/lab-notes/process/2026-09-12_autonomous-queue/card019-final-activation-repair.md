# Card019 — repair a measured constant-output region

Issued September12,2026,04:08UTC under the autonomous window ending September13,01:52:44UTC. GPU cap3600seconds, including canaries, setup, repairs and output writes. CPU data/scoring may run alongside other cards. Root owns launch; queue after compact Card016 and before the longer Card018 if ready. This changes only queue order, not Card018's scientific recipe or allocation. No reserve confirmation is opened.

## Motivation and scope

The frozen12M PCA7682D head maps88 distinct embeddings to its output bias because every final hidden ReLU is inactive. Exact CPUFP32/FP64 inference and zero input Jacobians reproduce this local failure. The fixed gym connector retains rank-two derivatives, so this mechanism does not explain that band. Dying-ReLU literature supplies context, not a theorem about our trained region (Lu et al.,2020, arXiv1903.06733).

Test whether a small negative slope in the final hidden activation yields useful local neighborhood recovery beyond ordinary fine-tuning, while retaining quality elsewhere. Two arms suffice for this mechanism test; no slope sweep. Merely eliminating identical outputs or zero derivatives is not a quality success.

## Data and matched continuation

Use the existing Card013300K draw IDs and directed binary full-D15-neighbor graph. Recover ORIGINAL raw fp16 rows from pool-20m, castFP32, apply the saved6M PCA mean/components, then L2 normalize. Do not PCA-transform the re-normalized/re-quantized Card013 substrate. Store training inputsfp16; evaluate original deployment PCA inputsFP32 symmetrically. Bind original checkpoint/PCA/data/graph hashes and input contract.

All88 pile rows are excluded from this update draw; seven were included in original12M training. The fixed200K survey overlaps592 update rows, and the uniform2048 panel overlaps4; neither is wholly update-unseen. Report those memberships. Common eval250Kreference/query and fresh reserved10K exclusions remain enforced.

Both arms start with IDENTICAL frozen12M weights and fresh Adam optimizer, constantLR.0001 (explicitly reset AFTERload), batch16384, positive fraction.10, ranknegative window75000, seed42,60K successful updates. Preserve other champion kernel/architecture settings identically, disable unrelated replay/anchor/derivative/radius hooks. Final-layer intervention only:

- `relu`: original `up.1=ReLU`.
- `leaky`: `up.1=LeakyReLU(negative_slope=.01)`.

No new parameters or initialization draws. Bind activation string/slope into admission, save/load, resumable checkpoint identity and scorer reconstruction; strict state_dict alone cannot detect this stateless intervention. All other nonlinearities stayReLU. Save20K/40K/60K inference snapshots and genuine step/epoch checkpoints. Require default-off identity, save/load exactness, leaky-device resume twin, and wrong-activation resume rejection. Isolate executable source and enforce both GPU locks,VRAM<30GiB,RSS<48GiB.

Before training scores, preserve the frozen teacher AND activation-swapped-untrained projections as separate comparators. This distinguishes the immediate activation change from subsequent optimization; only the matched trained comparison identifies its benefit under this update recipe. A broader architectural claim would require a fresh-training follow-up.

## Frozen targeted endpoint and guards

The88 rows were selected for an exact pile, not their neighbor scores. A CPU design diagnostic found frozen B250=.96591, leaving little large-budget headroom. AtB15, the87 exact-distance ties produce arbitrary deterministic ordering: ascending-ID recall=.12045, while expected recall over boundary-tie permutations=.166536. Therefore use EXACT-boundary tie-averaged recall as the primary metric; retain deterministic and min/max tie bounds. Do not interpret arbitrary tie breaking as recovered structure.

Fixed88queries versus the original200K reference, identity self exclusion, full-D encoderk15 truth. Primary leaky minus ordinary continuation: mean expectedB15 gain>=.03 AND paired95%CI>0. Paired bootstrap resamples these88 selected rows; it does not represent corpus prevalence or independent seeds. ExpectedB250 loss must be<=.005 versus BOTH ordinary continuation and frozen teacher. B63 is descriptive. Freeze metric inputs and canary engineered ties/self exclusion before trained outputs.

Global guards use original eval-common-v2 full-D truth and common query/reference IDs, exact original deployment PCA inputs for all four models, original1800-point continuity panel and fixed encoder-radius deciles. Trained leaky must retain quality versus BOTH trainedReLU and frozenReLU: equal-nine B250/B2000 loss<=.005, eachsource<=.01, sparse8–10mean<=.005, eachsparsedecile<=.01,continuityloss<=.005. Source-stratified pairedCIs,2,000 draws; equal-source means handle unequal cohort sizes. Untrained-swap is a diagnostic, not an additional primary hypothesis.

Report exact duplicate-group sizes, active-unit counts, smallest/largest Jacobian singular values on fixedpile/controls/gym, normalized native movement and aligned movement separately, and count how many priorpile points recover nonzero derivatives. These diagnostics are not promotion gates. No claim of stable coordinates, semantic separation or global band removal follows from a pass. A failed quality gate is an honest negative even if the pile disappears.
