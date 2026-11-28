# M2 round-two response to independent review

October30,2026. All four findings are accepted. The complete prospective recipe is [round2-revised.md](round2-revised.md); this response maps changes to [the frozen review](../../reviews/m2-transport-flow/round2-review.md), SHA256 e2c3fbae0b131b3f57a729d86371e44a798d91f7b1abd2d69b7034a60ee624f4. The original proposal, math, source ledger, checks, manifests and literature capsule remain unchanged.

The initial OpenAlex2D screen still contains exactly C/A/U under one frozen registry, restricted root with no fit, and route-only URT/H0. It still requests at most2.5 GPU-stage hours, replacing M2 round one's card. No mandatory fit, corpus, dataset, loss or exposure was added. The existing5.5-hour follow-up now has a stricter, explicit utility gate.

## R2-1 — Full residual and feature arithmetic

**Changed:** The revised numerical-contract subsection defines FP64 training statistics and their serialization; promotion before feature subtraction/division; one final FP32 feature cast; FP32 book serialization; promotion before distance subtraction; separate ordered FP64 subtraction, multiplication and accumulation; smallest-ID exact ties; and FP64 residual subtraction carried across every stage. Residuals are never rounded to FP32 between books and are not reconstructed by a separately rounded code-vector sum. The same recurrence supplies initialization, Lloyd residuals, repair distances, exported memberships, support counts and insertion. Margin diagnostics reuse it. Runtime FP64 scratch and optional promoted-book storage are counted.

**Qualification:** The new [scalar reference/check](round2-revision-checks.py) reproduces the reviewer's arithmetic witness embedded in the actual16D/16-entry/three-stage shape. Canonical codes are(1,1,0); an intentionally wrong inter-stage FP32 cast gives(1,0,0). The first residuals are0.9999999552965164 and0.9999999403953552; the second-stage margin changes from1.4901161193847656e-8 to0. The3,072-byte FP32 book round trip, reordered row evaluation and staged output roster preserve the scalar results exactly.

**Limit:** No neural inference or production parity was tested. The revised text keeps deterministic canonical singleton inference and requires bitwise feature/address/coordinate qualification for accelerated batch paths under the bound implementation. Mismatch means canonical fallback with its full cost forecast or no admission. Finite probes are implementation checks, not proof for all inputs or cross-device bit identity. Real-arithmetic margin theorems remain explicitly distinct from numerical serving behavior.

## R2-2 — Separate mechanism, sharing and useful root improvement

**Changed:** The full5.5-hour application follow-up requires all three results: the original C/U conditioning signal; C/A retention and actual head-storage reduction; and C/restricted-root utility. The third requires at least+.5pp R15 with primary95% lower bound above zero, all-six-budget simultaneous lower bounds above-.5pp, and simultaneous zero-R harm upper bound<=1pp. It uses the already declared family bootstrap with a separately identified seven-endpoint root comparison. No additional head or initial root-quality pre-screen is introduced.

**Qualification:** At coverage20%, root18%, C=A15%, U14%, C/U gains1pp and reduces eligible miss by16.7%, but C/root loses3pp. The fixture passes the relative point thresholds and fails the root utility gate. It does not simulate confidence intervals; the negative root point estimate already excludes escalation.

**Limit:** A positive relative mechanism with root harm, unresolved root retention or unresolved tying can support only one diagnostic within the remaining admitted2.5-hour card, at most15%=.375 GPU-stage hours, with no additional fit or primary-checkpoint selection. The proposed diagnostic uses already registered endpoints and cohort/movement decompositions to investigate objective mismatch or ongoing optimization. It cannot silently authorize the5.5-hour extension. The full gate still requires implementation validity, adequate exposure, a feasible complete forecast and portfolio admission.

## R2-3 — Counterexample now includes mandatory zero

**Changed:** The revised final appendix explicitly withdraws the original {-1,+1} witness as an example of this particular router. The replacement first book is[0,+2,-2,0,...,0], padded to16D/16 entries, with two all-zero later books. The training distribution at0,+2,-2 has probabilities3/4,1/8,1/8, mean0 and variance1. Sufficient within-prefix rows/edges/families can make the repeated-set level-two prefixes active; no numeric graph was constructed.

**Qualification:** Query1-epsilon and15 references just above1 yield codes(0,0,0) versus(1,0,0), so level-two C=0. At delta1e-8 and epsilon1e-6 the ideal real-coordinate distortion bound is9.99998000001e-9. The check separately measures the serialized FP32-coordinate bound9.999980926522766e-9, avoiding a claim that casting preserves the exact decimal formula. Both tend to zero with rare mass. A unit-circle construction verifies compatible cosine-source ordering: the farthest boundary reference has distance about2.43e-12, while the nearest exact center is about.4597 away.

**Limit:** This is an admissible fixed-book logical witness, not a corpus frequency estimate, proof about Lloyd convergence or evidence against all residual-code systems. The original artifact remains frozen and its erroneous scoped example is superseded explicitly.

## R2-4 — Prefix-training attribution

**Changed:** Rechecked [RQ-VAE §3.1.3/equations5–7 and Appendix C.1](https://arxiv.org/html/2203.01941v2), and [SoundStream §III-C](https://arxiv.org/html/2107.03312v1). RQ-VAE reconstructs from the final sum, uses intermediate latent commitment terms and evaluates partial-prefix decoding after training. SoundStream supplies the variable-prefix training precedent. The revised mechanism paragraph and final appendix correct the original proposal/source-ledger interpretation. Our three-level source-pair cycle remains a new transfer.

**Limit:** Neither image nor audio evidence establishes basemap neighbor coverage or displayed geometry. This attribution correction changes no experimental arm or cost.

## Receipts and preservation

[round2-revision-check-results.json](round2-revision-check-results.json) records the new scalar witnesses: nice19, one thread, empty CUDA visibility, a256MiB address-space cap, about20MiB peak virtual memory and13MiB peak resident memory. The check uses only Python standard-library scalar arithmetic and tiny lists; there is no numerical corpus/model/graph loading, GPU use, graph construction, queue change or protected evaluation.

[round2-revision-manifest.json](round2-revision-manifest.json) binds revised files and verifies all original R1/R2 file hashes. The reviewer retains independent authority over design closure; actual production parity, throughput, source coverage, useful sharing and dense-population performance remain future measured gates.
