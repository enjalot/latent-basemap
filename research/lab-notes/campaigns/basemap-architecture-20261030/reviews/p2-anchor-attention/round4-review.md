# P2 R4 independent review — compiled source-memory control

**Recommendation: repair the initialization omission, then retain R4 as an archived, bounded alternative. Prefer R2 for attention before compression and R3 for the first retained-overview local-window comparison.** The exact affine folding and its converse are valid. The comparator preserves the proposed relation bank's affine access and its raw-value bypass. The32-projection restriction of the attention branch and the absence of source-prior attribution are accurately stated. One low-severity recipe repair remains; no extra fit, source, budget or automatic continuation is required.

Reviewed October30,2026 against [round4-proposal.md](../../tracks/p2-anchor-attention/round4-proposal.md), SHA256 `0d551a544feec32c4305bcccc70f251454fb22df6bbfa80e0af035dcbf7265e7`, and its frozen [math](../../tracks/p2-anchor-attention/round4-math.md), [sources](../../tracks/p2-anchor-attention/round4-sources.md), checks and manifest. Full hashes and preservation checks are in the [review manifest](round4-review-manifest.json). I independently read the three primary methods, inspected the synthetic fixture/receipt, checked the inherited R3 contracts and the cited frozen M3 producer convention. No developing peer R4 draft, model/corpus/graph array, protected outcome, GPU or runtime/controller state was accessed. Verification here is analytic and documentary; no new numerical run was needed.

## Required repair

### R4-1 — Low: bind the virtual chart bias used in G initialization

**Evidence.** Math§3 defines the unfolded controller as `x B_x + sum_i T_i B_i + beta_j`, with free per-chart beta. Its exact folded constant is `zeta_j = beta_j + sum_i E_i B_i + e_j sum_i B_i`. Proposal§3 specifies how to initialize virtual B_x/B_i and the common a/b/e, then says to fold them into B,D,zeta. It never specifies virtual beta_j's initial value. A's zero affine biases do not unambiguously initialize a different virtual control parameter, and the fixture's generic random beta is an algebra example, not a declared production initializer.

**Why it matters.** Setting both outer gate matrices to zero makes the initial displayed outputs equal, but does not remove this choice: the first gradient of G's outer V depends on `u=SiLU(xB+s²D+zeta_j)`. Different virtual beta values can therefore produce different first updates despite identical initial coordinates. The claimed complete common initialization is not fully reproducible from the text.

**Minimal repair.** Explicitly set virtual beta_j to zero, or name another prospective exact initializer, and write the resulting zeta initialization. Confirm that virtual tensors are discarded after the binary64 fold/binary32 export and that only the already counted B,D,zeta,V,eta,W_y,delta train. This is a recipe clarification, not another control or numerical task.

**Closure evidence.** A preserved revision/response with the explicit initializer and unchanged roster/count/budget. Existing analytic folding evidence is sufficient; no new fit or repeated synthetic check is required. Runtime initialization serialization and replay still need ordinary qualification later.

## Mathematics and control attribution

For token i, `T_i=E_i+s_i a+s_i² b+e_j`, with `s=4xU^T`. Let `C_i=a B_i`, `D_i=b B_i` and `k=sum_i E_i B_i`. Direct expansion gives

`xB_x + sum_i T_i B_i + beta_j = x(B_x+4U^T C) + (s*s)D + k + e_j sum_i B_i + beta_j`.

This verifies the forward folding without discarding a token or pooling away its identity. The raw source contribution absorbs the linear anchor term; a chart bias absorbs the frozen E and chart-embedding terms. The squared-anchor features remain explicit. It is an affine-controller equivalence, not an exact reduction of the attention/LayerNorm/FFN block.

The converse is also valid when b is nonzero and the unfolded controller has free raw-source weights and per-chart biases: choose `B_i=b^T D_i/||b||²`, then cancel its induced linear term with B_x and constant term with beta_j. The constructed controller recovers arbitrary direct B,D,zeta of the same hidden width. If b is zero, its token bank lacks the quadratic features and that converse fails, as stated. Learning direct coefficients has a different gradient/decay geometry from learning the virtual factors; function equality does not establish matched optimization.

The attention derivative includes query, key and value paths because all three read the current record's tokens. Mean-pooling a head yields `sum_k mean_i(alpha_ik) V_k`, a normalized gated pool whose gates depend on pair interactions. The subsequent nonlinear FFN cannot in general be moved through that pooling. The scalar primitive witness with token values(x,1) is nonaffine; the submission correctly declines to treat it as a scalar realization of a16D LayerNorm block or a separation from nonlinear G.

For fixed U, `dT_i=4(dx U_i^T)(a+2s_i b)`. Every memory-branch source derivative lies in the anchor span. The unit pair `(x0±t v)/sqrt(1+t²)` with Uv=0 and v orthogonal to x0 has equal s, tokens and attention output. Imposing the15 centroid-difference constraints still leaves at least720 ambient dimensions under the stated rank bound; a strict routing margin survives for sufficiently small t. The raw controller/value paths can separate that pair. This establishes a conditional memory-branch limitation, not whole-model collapse or corpus occupancy.

The complete fixed-chart output families factor through the stated upper bounds339 and323 linear source measurements: controller and anchor projections plus three output-specific value projections for each gate feature and the base linear term. These bounds exclude the separately specified router and are not injectivity claims. The distinction from R2 is consequential: R2 puts an injective source bank before its mixer, whereas R4's relation mixer sees32 fixed projections. Raw bypass access does not erase that distinction.

The parameter-matched G is therefore a legitimate strong control. Its learned forward can omit E because E's contribution to this entire affine token-access class is a constant/chart term. E still affects its registered initialization and is retained in provenance. A can exploit E through a different nonlinear prior. Any A advantage would compare those complete computational packages, including depth, nonlinearities, width and optimization. It would not separately identify source anchoring, permutation symmetry or an abstract attention advantage. The proposal preserves that interpretation and does not require an unfunded third arm.

## Gram sketch and source memory

E=UU^T R is a deterministic training-derived feature, not a source-neighbor label or additional independent information beyond U. All8192 candidate rows inspected to choose U belong to its exposure, rather than only the selected32 IDs. Farthest-first emphasizes finite-panel extremes and need not represent population frequency or rare useful distinctions. The16-column sketch can lose relations.

The orthonormal-anchor case gives E=R exactly in real arithmetic. The inequality `||E-R||_F <= ||C-I||_2 ||R||_F` follows directly from submultiplicativity. Thus a source-derived name does not imply informative cross-anchor structure. Gram dispersion and sketch rank are appropriate pre-fit diagnostics; they are not quality-based permission to replace the memory.

Joint source rotation preserves xU^T and UU^T in real arithmetic. Elementwise raw-value gating and Adam do not inherit this symmetry. Jointly permuting already frozen U/E rows is a model symmetry; regenerating R from row positions without transforming the producer is a different operation. Immutable row order and actual binary32 artifacts remain part of release qualification.

The cited M3 source-panel normalization, farthest-first order and identity tie convention support possible prefix reuse only after the exact metadata join. A first32 prefix does not supply E or another model's trained K/V, trunk, relation kernel, labels or outputs. The text correctly refuses to treat that proposal as an executed producer. No arrival-time corpus retrieval or shared arrival graph is hidden in the32 private tokens.

## Independent primary-source check

| Primary method | Verified claim and boundary |
| --- | --- |
| [Set Transformer,§§3.1–3.2 equations6–12 and Table1](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf) | The paper distinguishes input-dependent self-attention, inducing-point interactions and seed pooling. R4 uses pre-normalization and mean pooling rather than reproducing its post-normalized MAB/PMA. Its maximum-regression table reports a max-pooling baseline beating SAB+PMA, supporting the submission's refusal to claim universal superiority. Universality is not a width72 finite-sample advantage. |
| [Key-Value Memory Networks,§§3.1–3.2](https://aclanthology.org/D16-1147.pdf) | Normalized key addressing, weighted value reading and the updated query for later hops are explicit. The paper also has inverted-index candidate retrieval and task-specific document/value construction. R4's fixed32-source memory uses neither that external retrieval nor its QA supervision. A one-read softmax-gating identity is compatible with these equations. |
| [Linear Attention,§§3.2–3.3 equations4–12](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf) | For a chosen finite feature map, associativity permits cached key/value sums. Input-dependent K/V require their own sums. The paper explicitly distinguishes the infinite-dimensional exponential kernel from its finite ELU+1 replacement. This does not exactly compile arbitrary softmax or imply a32-slot speedup. |

No primary paper supplies a basemap effect-size or an attention-versus-G expressivity theorem. The submission appropriately treats the fold, information bounds, memory prior and local utility as its own derivations/hypotheses.

## Counts, full operation and future test

Independent expansion reproduces the2,224-parameter attention block: four biased16→16 maps, two FFN affines and two affine LayerNorms. The complete counts are117,203 versus117,123 trainable parameters,116,003 versus116,043 active elements for one chart, and100,608 shared frozen U/E/ID bytes. G's virtual initialization tensors are temporary producer state. The80-parameter difference does not equate activation cost or optimization.

The stated leading local work471,552 versus279,552 and full first-arrival work7,580,160 versus7,388,160 are consistent. A's local arithmetic is about1.69× G; the root-dominated arrival increase is about2.60%. Elementwise formation/gates, normalization, softmax, transfers and frame work remain additional. The256MiB attention-probability tensor at32768 endpoint occurrences is correct; it is not the full training peak. The source-panel/Gram/sketch costs and inherited root state are declared separately.

The retained root is the same exact native3D650874 artifact, not a generic A4M encoder. Its4M exposure and historical fit/preparation dependencies belong to the complete atlas. Head, router, memory and frame families need their actual verified union, while unknown upstream overlap remains unknown. Failed root/truth/role compatibility defers this integrated card; a standalone isolated pair would need a new recorded contract.

The R3 emitted-coordinate repair is carried forward: score actual binary32 frame/fallback coordinates; use the exact distance/tie path; retain invalid-cell query mass; qualify singleton/batch/order/reload on the path actually timed. The inherited fixed timing workload is warm host-to-host default-view placement with4096 common inputs, five paired sweeps, pooled singleton p95 and total-time B256 throughput. R4's separate cost ceilings of2× latency and0.5× throughput are explicitly declared tradeoff criteria; they do not rewrite R3's20% improvement gate or authorize a full-arrival claim.

The primary A−G default-view contrast, root-restricted utility comparisons, fixed source truth/candidates/weights, coverage equality, complete ties, support rules, family intervals and no silent rerouting remain coherent. Attention loss/code changes cannot replace useful displayed geometry. Common16384-event successful updates, the fixed131072 LR horizon and cost-only32768/65536 prefixes do not imply convergence or seed robustness. Nonfinite rollback, state witnesses and no skipped events still require implementation evidence.

The3GPU-stage-hour card includes the complete pair, producer, frames, projection/scoring and qualification, with finite CPU/memory/disk/wall ceilings and1.25 variable-work headroom. Its fit-rate requirements36.41 or18.20 updates/s are forecasts, not measurements. It replaces a selected P2 slot and has no automatic continuation. A failed complete pilot cannot justify dropping G, shortening below a declared prefix, or treating a missing root as free. Actual feasibility remains open.

The minimum discriminator remains exactly the submitted two fresh heads on OpenAlexA1M, a common source router/memory,4096 exposed queries and clean1M references, plus the unchanged qualified root restricted to the same candidate windows. No additional fit follows from this review. Until measured R2 cost and a specific source-memory question justify the alternative, archiving R4 is the more informative decision: R2 addresses attention before compression more directly, and R3 tests simpler local allocation with the same retained-overview opportunity.
