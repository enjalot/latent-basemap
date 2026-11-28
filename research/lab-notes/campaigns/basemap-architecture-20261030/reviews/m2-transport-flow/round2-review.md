# M2 round-two independent review

Reviewer: `review_m2_flow`, October 30, 2026. Reviewed the frozen [proposal](../../tracks/m2-transport-flow/round2-proposal.md), SHA-256 `1f1285ec4ce7505a845d2eeb48862b2efbfe016e7e8fe748d897cc2a3dc95fdf`, its [math](../../tracks/m2-transport-flow/round2-math.md), [source ledger](../../tracks/m2-transport-flow/round2-sources.md), checks and manifest. All submitted hashes and the manifest's first-round preservation hashes matched. Other tracks' unpublished round-two drafts were not read.

**Recommendation: repair then test the minimal form. Prefer this round's three-head discriminator over M2's first-round initial fit card, within the same 2.5-hour request.** The four repairs below concern an executable numerical contract, interpretation of the follow-up gate, one counterexample and one citation. They do not falsify compositional addresses. The three indispensable heads are already present; no additional fit is requested. Full throughput, source coverage, beneficial sharing and useful 100M payload remain empirical gates.

## Actual mechanism and surviving claim

Two frozen A4M networks produce the overview `y0` and a standardized 16D feature `h`. Three sequential, full-dimensional, 16-entry residual quantizers produce a 12-bit address. Prefixes with sufficient A1M row/edge/family support enter an immutable registry. A query defaults to its deepest supported prefix at level at most two. Its references are all members of that named prefix, including descendants; their coordinates must be decoded in that same view. There is no union of several views, source reranking, population refit or record-specific learned latent.

The detail decoder retains `h` and `y0`, adds learned prefix-token context and a level indicator, and predicts a correction in the overview's coordinate units. This is an A contract with an unchanged F overview. Deterministic point selection and parent/child endpoints are defined; arbitrary viewport selection and seamless camera transitions are deliberately absent. An inserted point can use an existing ancestor but cannot create a new active chart without a new release.

The strongest idea is a controlled test of **explicit discrete conditioning and parameter tying**. C versus U tests the finite computational prior supplied by the prefix. The address is computed from `h`, so C has no extra source information. C versus A removes equality constraints between prefix context vectors while retaining the same nonlinear core and initial outputs. This is a meaningful intervention on token sharing and gradient pooling. It is not a comparison against thousands of independent decoder cores. Code cardinality alone contributes no independently learned geometry.

## Severity-ranked findings

### R2-1 — Medium, implementation contract: residual precision still permits different served prefixes

The proposal fixes FP32 features/books, FP64 distance accumulation, coordinate order and smallest-ID ties, but does not explicitly fix the precision and rounding of `r_l = r_(l-1)-E_l[c_l]`, or whether subtraction inside the distance is promoted before it happens. These choices precede later argmins. A pinned implementation would choose one eventually; the current mathematical recipe does not yet choose it.

The independent [fixture](round2-checks.py) gives a concrete difference with reserved-zero books. Let `h=1`, the first nonzero center be `3*2^-26`, and the second nonzero center be `2-2^-23`. All are exactly representable in FP32. Both paths use ordered FP64 squared distances and the same tie rule. Keeping residual subtraction in FP64 yields codes `(1,1)`. Rounding the first residual to FP32 yields `(1,0)`: the rounded residual lands on the second-stage bisector and code zero wins the tie. The two residuals are `0.9999999552965164` and `0.9999999403953552`. Padding unused dimensions with zeros and duplicating centers embeds this case in the stated 16D/16-entry model.

**Minimal repair:** choose and document one full arithmetic sequence: feature-standardization casts, promotion before distance subtraction, product/accumulation order, residual subtraction/rounding after each stage, and center serialization. Use it consistently for training residuals, exported memberships, support counts, future insertions and margin diagnostics. Add the fixture as an arithmetic witness and retain the existing singleton/reorder/reload qualification. A declaration plus a deterministic reference implementation closes the design issue; production parity and affordability remain later gates. This is not an argument for cross-device bit identity.

### R2-2 — Medium, decision interpretation: the full follow-up can trigger while every fitted head harms the restricted overview

Proposal lines 128–130 gate C versus U and C versus A. Line 174 can then request the 5.5-hour follow-up. Restricted-root scores are mandatory, but their role in that decision is unspecified.

For example, hold eligibility coverage at 20%. Let restricted-root R15 be 18%, C and A each 15%, and U 14%. C beats U by 1 pp, reduces its eligible-but-missed mass by 16.7%, and retains A exactly. These differences can have narrow intervals, with all broader-budget C/U/A retention conditions satisfied and sufficient table storage savings. Yet the best conditioned head loses 3 pp to unchanged coordinates in the same eligible set. The fixture verifies the point-threshold arithmetic. Such an outcome supports a relative conditioning effect; it does not establish useful new detail geometry.

**Minimal repair:** prospectively distinguish the C/U mechanism result from the C/restricted-root utility result, and state how both govern the full follow-up. A clear option is to require a declared positive R15 contrast and broader-fidelity retention against restricted root for application-motivated escalation. A positive C/U result with root harm or unresolved root retention can instead justify the already bounded diagnostic, naming the uncertainty and respecting the 15% ceiling. If a larger mechanism-only follow-up is still desired, explicitly label and justify that resource choice rather than letting the existing “promising geometry” label imply root improvement. The initial three-head experiment should still run when admitted; no router-quality or root-quality pre-screen is requested. All needed root scores already exist in the roster.

### R2-3 — Low, counterexample scope: the distortion fixture omits the proposal's reserved zero

Math §4 and the submitted check place a query at `-epsilon` and neighbors at `+epsilon` under the book `{-1,+1}`. Adding the mandatory zero changes this example: all those nearby points select zero, so the stated boundary failure disappears. The general limitation is true, but that particular construction is not an instance of the proposed router.

**Minimal repair:** use the admissible construction independently checked here. The first 16-entry book contains `0,+2,-2` and 13 duplicate zero entries; the next two books are zero. A training distribution with masses `3/4,1/8,1/8` on `0,+2,-2` has mean zero and variance one, and gives both relevant coarse prefixes ample row support. Within-prefix source edges and families can make them active. Put the held-out query at `1-epsilon` and its 15 nearest references at `1+epsilon*(1+j/100)`. They have different first prefixes, hence zero level-two coverage. A population with rare boundary mass `delta` has distortion at most `delta*(1-epsilon)^2`, tending to zero. With the submitted `delta=1e-8`, `epsilon=1e-6`, the bound is `9.99998e-9`. This repairs the fixed-book logical counterexample, not a claim about Lloyd convergence or frequency of corpus failures. Repeated centers and repeated-set descendants are expressly allowed by this design.

### R2-4 — Low, primary-source scope: RQ-VAE does not train its decoder with reconstruction loss at every prefix

Proposal line 92 groups SoundStream and RQ-VAE as examples of shared decoders trained across prefix lengths. [RQ-VAE §3.1.3, equations 5–7](https://arxiv.org/html/2203.01941v2) uses the final quantized sum for image reconstruction; its commitment loss sums latent errors over prefixes. Appendix C.1 evaluates decoding partial sums after training. This differs from directly training decoder reconstruction at all prefix lengths.

**Minimal repair:** attribute training at variable prefixes to SoundStream, and describe RQ-VAE as evidence for residual codes, prefix commitment and empirical partial-prefix decoding. The proposed three-level source-pair cycle remains a new adaptation. This wording repair removes no experimental arm or justification supplied by SoundStream.

## Independent literature verification

The following checks used primary method statements rather than abstracts or secondary summaries. None supplies a basemap coverage guarantee.

| Primary source | Verified statement and limit |
| --- | --- |
| [Equitz and Cover, §III Theorem 2, equations 11–15; §V-A](https://isl.stanford.edu/~cover/papers/paper94.pdf) | Successive refinement requires compatible rate-distortion-optimal test channels with `X -> fine -> coarse`. Their Gaussian squared-error construction is an asymptotic block-coding result. A nested finite greedy address and a fixed zero entry do not establish these conditions. The proposal correctly refuses that transfer. |
| [Stacked Quantizers, §3 encoding, initialization and refinement](https://arxiv.org/html/1411.2173v1) | Greedy full-space residual encoding has work proportional to number of stages, entries and dimensions. The method distinguishes sequential initialization from later codebook refinement and warns that unrestricted least-squares updates can destroy the useful hierarchy. Freezing earlier books is a defensible simpler choice, not an optimal additive quantization claim. |
| [SoundStream, §III-C Algorithm 1 and quantizer dropout](https://arxiv.org/html/2107.03312v1) | Training samples the number of used quantizers uniformly and reconstructs using that prefix, supplying the intended shared-decoder precedent. The encoder, quantizers and decoder are jointly learned for audio reconstruction/adversarial objectives. This proposal freezes the encoder, fits books separately and learns source-pair geometry instead. |
| [RQ-VAE, §3.1.2–3.1.3 and Appendix C.1](https://arxiv.org/html/2203.01941v2) | Residual recursion and partial sums are explicit. Intermediate reconstruction quality is empirical; arbitrary learned books need not reduce every point's residual. The proposal's zero candidate proves its own monotonicity. The training/evaluation distinction needs R2-4. |
| [OPQ, §3 equations 4–7](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Ge_Optimized_Product_Quantization_2013_CVPR_paper.pdf) | Rotation changes which subspaces are independently quantized under the product constraint. With unrestricted full-dimensional residual books, rotating features and every center preserves distances and the real-arithmetic greedy code. The proposal correctly excludes rotation as an automatic expressive upgrade. |
| [TIGER, §3.1 “Handling Collisions”](https://arxiv.org/html/2305.05065v2) | Semantic-ID collisions are resolved with an appended item-specific token and a lookup table. The proposal correctly declines that mechanism: its addresses identify sets, while continuous features supply within-set coordinates. TIGER's retrieval result is not evidence of unseen 2D geometry. |

I did not independently re-audit every auxiliary bibliography entry or an unpinned library implementation. No theorem or software default from those unchecked entries is needed for this recommendation.

## Mathematical audit

The prefix proof is sound in real arithmetic. With previously selected centers fixed, each competitor gap satisfies

```text
g_b(h+t) = g_b(h) + 2 t^T (e_a-e_b)
         >= g_b(h) - 2 ||t|| ||e_b-e_a||.
```

Thus displacement below every normalized gap preserves the first assignment. Subtracting the same selected center preserves the displacement, so induction proves the full prefix condition. Identical centers never need a zero denominator: their ID ordering is constant. Strict inequality is essential at genuine ties. Intersecting the corresponding halfspaces gives the stated convex cell in h-space. Neither its preimage through the encoder nor its overview image must be connected. The source-neighbor coverage lower bound therefore requires actual feature-neighbor distances and positive margins; source metric fidelity is not proved by a short code.

Reserved zero gives `min_b ||r-e_b||² <= ||r||²`, and the supplied greedy-versus-global-optimum counterexample remains valid. Both properties concern quantization reconstruction, not coordinate geometry. The independent receipt checks 32 small points and 96 strict-margin perturbations; those examples supplement the derivation, not a corpus claim. R2-1 explains why real-arithmetic proofs do not specify serialized numerical behavior.

For a query selecting node j with probability `a_j`, whose reference membership mass is `p_j`, conditional expectation gives `E[load]=N sum_j a_j p_j`. The collision-entropy specialization requires matched query/reference laws and a genuine depth partition. It must not be applied to probabilities of selected fallback nodes as if those nodes had disjoint membership. For example, selection probabilities `.2,.3,.5` and node membership masses `.2,.5,.5` give `.44N`, not `.38N`; the proposal's general fallback expression handles this correctly. Actual tail loads and family-based role sampling remain measurements, not iid predictions.

For a fixed named view, the displayed Jacobian in math §5 correctly differentiates the retained continuous features while holding context fixed. Selector changes can jump at boundaries. Tied-token gradients sum across their contexts, so compatible contexts can help and opposing gradients can cancel. A and C retain a shared core; untied contexts do not become independent per-chart networks. The checkerboard example refutes an additive linear context model, not this nonlinear decoder.

The exact-code-only tie argument also checks out: with M eligible collocated references and all source-neighbor mass among them, a fractional map tie budget B yields `R=B/M`. Retaining h/y0 avoids that forced collision but cannot distinguish equal retained inputs. The documented runtime squared-distance kernel and its zero guard confirm the acknowledged zero separating gradient at exact collisions and the clamp plateau. Identity initialization is not an escape guarantee.

## Objectives, controls, state and cost

The graph binding, one-copy undirected edge construction, fuzzy-weight-proportional sampling, positive target one and within-prefix negatives form a coherent new objective. Reusing an edge at multiple levels is repeated task exposure, not additional source truth. The level schedule, frozen native-unit kernel, movement penalty, optimizer and full-versus-short prospective horizon are sufficiently specified for this design review, subject to the numerical binding in R2-1 and a future pinned sampler implementation. C/A/U use the same eligibility and event stream; their gradients and optimizer trajectories are expected to differ. Prefix-level row/edge/family exposure must remain visible even if overall positive-endpoint coverage reaches 90%.

The existing H0 tree and URT are routing comparators, not geometry controls. They correctly receive no extra heads in the minimum. H0's different feature access and alignment-fit exposure are disclosed. The saved H0 report confirms the quoted 16/256-window coverage and load values; no native/neural baseline substitution remains. Coverage must be identical across C/A/U/restricted root, while unconditional recovery and missed eligible mass distinguish geometry. The full-population budgets and tie clipping now respect the first-round clarification. Source-truth eligibility is never a serving oracle.

Independent arithmetic reproduces the new parameter counts:

| New 2D head | Resident FP32 values | Trainable values | Values from learned parameters used in one level-two path |
| --- | ---: | ---: | ---: |
| C | 23,042 | 23,042 | 22,658 core + 16 context |
| A, maximum registry | 127,490 | 125,186 | 22,658 core + 16 context |
| U | 23,102 | 23,102 | 23,102 |

Fixed suffix zeros still occupy the declared padded A storage. The dense core performs its stated full input arithmetic even when suffix slots are zero. RQ, coarse-conditioned RQ and URT contain respectively 768, 8,448 and 69,888 book values; all consult three 16-entry full-space books per point. The submitted 2D linear head FLOPs, two-parent counts and whole-model totals are consistent with the retained source recipes. The large head-storage ratio gives only about 1.5% difference in parent-plus-head model state at the maximum registry. It establishes neither a 20% whole-service saving nor an independently trained chart per possible code.

Reference state dominates at large populations: the stated eager 2D root plus three views costs 3.2 GB at 100M, identity/code/posting state another 1.4 GB, and an optional h16 cache 6.4 GB, before indexes and overhead. Default level two remains roughly 390,625 references per view under perfect balance at 100M; even nominal level three is about 24,414. Fallback and concentration can increase these loads. The lazy alternative needs source inputs and parent computation or retained h; a small address cannot reconstruct the displayed coordinate by itself. The API and state ledger correctly expose this dependency.

All three full fits total 196,608 updates, 201,326,592 positives and 1,811,939,328 negatives. The 1.10-hour fitting allowance requires about 20.1 ms/update, excluding the separately charged projections. This is a forecast, not verified throughput. The pilot's full-horizon / common-prefix / no-admission ordering protects the decisive controls. Cost-only work, canonical singleton feature production, empty-book repair, sorted FP64 centroid accumulation, URT fitting, CDF construction and exact scoring all need inclusion in the complete forecast. Moving work to the CPU does not evade the declared 16-core-hour, 16-GiB-host, 8-GiB-device and 2-GiB-artifact limits. The card is arithmetically bounded inside the 48-hour portfolio; actual admission still requires that forecast and available resources.

The four-head 3D follow-up correctly compares whole router/training recipes when membership and pair distributions change. It cannot attribute that two-C contrast solely to codebook sharing or output dimension. R2-2 should be resolved before treating its trigger as an application-utility decision. No MONET fit or 100M projection is necessary for the first discriminator.

## Smallest discriminating future test and R1 versus R2

Keep the initial OpenAlex 2D card: one frozen RQ registry, exactly C/A/U, restricted y0 under identical membership, and the declared route-only URT/H0 context. Decide the common exposure from cost alone, then evaluate the registered development queries at requested level two. Levels one and three remain separate profiles. Make three conclusions separately: C/U conditioning effect, C/A token-tying retention and storage, and C/restricted-root useful geometry. Route coverage versus actual payload is a fourth, independent result. No further learned comparator is needed.

A root loss can coexist with a conditioning effect; an A advantage can show harmful tying; weak RQ coverage can coexist with a valid decoder result. A short or poorly exposed run limits the negative conclusion to that exposure. Neither a single-fit family interval nor a clean1M improvement establishes seed robustness, spatial zoom, native 3D superiority, or 100M universality.

I prefer this finite second-round intervention to the first-round coupling-head discriminator because it tests a concrete allocation/sharing prior and a deployable hierarchy with explicit controls. The preference is about discriminatory value, not evidence that RQ already preserves more neighbors. Round one's exact graph-free router and closed graph intervention remain useful retained alternatives; projection still prevents ambient invertibility from supplying the missing neighborhood guarantee. The 2.5-hour second-round request replaces the first-round card. The additional 5.5 hours is a conditional portfolio choice, not an entitlement.

The independent [script](round2-checks.py) and [receipt](round2-check-results.json) used standard-library arithmetic, nice 19, one thread, empty CUDA visibility, all required thread caps and a 256-MiB address-space limit; process peak virtual memory was about 25 MiB. An initial command found no `python` executable; the fixtures ran successfully with `python3`. Small edits tightened the boundary fixture before this review froze. No GPU, model/corpus/graph load, graph rebuild, protected outcome, queue mutation or child agent was used. First-round and shared-theory records remain unchanged; the review manifest records the checked hashes.
