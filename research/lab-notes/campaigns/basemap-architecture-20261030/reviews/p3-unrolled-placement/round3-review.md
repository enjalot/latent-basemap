# P3 round three independent review

Reviewer: `/root/review_p3_unrolled`. October 30, 2026. **Recommendation: repair the small scope/qualification defects, then defer pending the registered useful R2 teacher and measured cost prerequisite.** If both prerequisites hold, test the specified pair of consumers. There is no blocker in the coordinate-margin theorem or the matched-information comparison. A training-stage result may be scientifically useful even if the replacement is unattractive for serving; neither result proves that the field was necessary for learning.

Reviewed frozen proposal SHA256 `8453f8591f640ddb3bfd3f98d8b6923be50ad7b9f5440de8965aa953902d214a`; math `1c1f4efca52407af09dcceaeaa0b1d9477244e48fb8a07120f254012e3c1ba29`; sources `c78052b871be3a9c6dfbeaf09a4bef12684a2a9cb7993e1a461d984a5c8ce903`; researcher manifest `45aa9ef7d5a992185b1d6eca9c9cb379ab9731511364c4f152db64868b0d4074`. The companion review manifest binds the remaining artifacts and preservation checks.

## What is actually being tested

The teacher T is the qualified final six-step R2 field. Both consumers inherit its frozen trunk, source prototypes, temperatures and effective range parameter. Their common 371D input contains exactly the field's per-query information: warm state, ranges and three affinity vectors. P trains a 64-unit residual head on native source pairs; D trains the same initialized head on the same ordered events plus teacher-coordinate targets. The common feature function is learned information in **both** arms. D's additional labels are the treatment, not an unexplained architectural advantage.

This is global F with canonical 768D input and a new persistent 3D release. It keeps all common feature computation and prototype scans. It removes the six field steps, locations and step parameters from serving, but does not remove the learned feature producer from provenance. It neither creates a window selector nor certifies arbitrary future inputs. Reprojecting references with each endpoint, rather than mixing teacher references and student queries, is the right contract.

## Severity-ranked findings

### R3-1 — Medium: a mean Amdahl fraction cannot rule out the primary p95 speed target

**Evidence.** Proposal line 27 says common work above 80% of teacher cost prevents the registered 20% singleton p95 reduction. Math §7 supplies an additive-cost Amdahl argument without specifying the statistic. That argument is correct for fixed costs or means, but component means are not bounds on a quantile ratio. The later instruction to use means for amortization is correct and should also delimit this earlier admission claim.

**Counterexample.** Consider 100 synthetic requests with shared cost 1, teacher field cost .01 on 94 requests and 3.01 on six, and static-head cost .005. Shared mean cost is 84.03% of teacher mean cost, yet teacher p95 is 4.01 and student p95 is 1.005: the p95 ratio is .2506. No actual device timing is asserted. This disproves using the mean shared fraction as the proposed p95 impossibility certificate.

**Minimum repair and closure evidence.** Label the additive equation and break-even computation as mean/fixed-work accounting. Keep end-to-end measured p95 as the admission and final serving endpoint. A valid quantile lower bound can instead use `Q_.95(C_student) >= Q_.95(C_shared)` when the *same per-request shared path* is a genuine pointwise lower bound, with measurement uncertainty and execution interactions acknowledged. Do not add separately measured component p95s or presume isolated kernel timings are additive after fusion. This is a scope repair to the existing cost-only pilot, not a new experimental gate or a reason to dismiss the compiler on FLOPs alone.

### R3-2 — Medium implementation risk: first-128-only cache validation misses later tile/ID corruption

**Evidence.** Proposal line 61 validates the first 128 training rows against direct execution. The planned cache has one million row bindings and may be generated in tiles. A cache that is correct for the first tile but shifts feature/target values by one record thereafter passes that test; hashing its bytes and saving a correct-looking ID order does not establish that each value belongs to its stated ID. If P and D train on wrongly joined graph endpoints, poor utility would be an implementation failure rather than a valid compiler negative.

**Minimum repair and closure evidence.** Use the already budgeted bounded direct/cache check across a prospectively fixed spread of training IDs, including early/late records and representative tile boundaries, after the producer tile plan is frozen and before either consumer fits. Verify complete ID count/order/uniqueness using metadata, and validate that the sampled source ID resolves to the same feature and target rows through the actual endpoint gather. Include a tiny synthetic shifted-tile or misjoined-ID fixture that the validator must reject. This need not inspect new roles, enlarge the support, or require a second full teacher pass. State a wrong row binding as a validity failure. It remains a future implementation qualification, not work completed by this design review.

### R3-3 — Low mechanism scope: the joint ball projection retains hidden-to-display coupling

**Evidence.** Proposal line 47 and math §1 describe auxiliary ζ as not subsequently driving y. There is no iterative ζ state in the student, but its **joint 35D ball projection** does couple the preprojection hidden outputs into displayed coordinates. For `u=(h,v)` outside the radius-8 ball,

`y = 8v/||u||`, and `partial y / partial h = -8 v h^T / ||u||^3`.

With one hidden value 12 and one display value 5, the displayed value is `40/13`; setting the hidden value to zero makes it 5. The independent finite-difference check agrees with the nonzero cross derivative to `1.1e-11`. Thus even beyond shared hidden-layer parameters, hidden-output gradients can affect the display through normalization.

**Minimum repair and closure evidence.** Say that the student removes recurrent hidden-state evolution while retaining shared-head and joint-projection coupling. Preserve the submitted architecture and its full 35D serving arithmetic. Add this cross-block direction to the already required static-head/projection derivative qualification; no separate architecture fit or ablation is needed. The main inference-iteration hypothesis survives unchanged.

## Independent mathematical checks

For ordinary distances, the reverse triangle inequality gives

`| ||u_q-u_j|| - ||t_q-t_j|| | <= e_q+e_j`.

Therefore, for any teacher-inside reference j and teacher-outside k,

`d_U(q,k)-d_U(q,j) >= d_T(q,k)-d_T(q,j)-2e_q-e_j-e_k`.

Taking the teacher boundary gap and a maximum over **all eligible references** proves the submitted `gap_B > 2(e_q+E_R)` condition. A maximum over the full clean population is also valid and can be more conservative than the query-specific family-excluded set. At a positive boundary gap the teacher top-B set is unambiguous; exact set equality gives equality of selected source-truth mass. It does not make an inaccurate teacher correct. Zero-gap fractional ties remain uncertified unless coordinates agree exactly or a stronger tie argument is supplied.

The distance units matter. For a query at zero, teacher references 4 and 5, and student references 4.6 and 4.4, the top-1 order reverses. The squared teacher gap is 9, while the ordinary gap is 1 and `2E_R=1.2`. Incorrectly using squared gap in the submitted linear-error inequality would certify this reversal. The submission correctly uses ordinary distances. Equivalently, a squared-distance check would need `d_out²-d_in² > 2h(d_out+d_in)`, with `h=e_q+E_R`, in real arithmetic; it cannot reuse the linear threshold unchanged.

All-reference scope is also essential: a formerly distant reference can move from distance 7 to .5 while the teacher's first two references at 1 and 2 remain exact. A check limited to teacher-near references would miss the new false neighbor. The submission expressly forbids that shortcut and requires the O(R) maximum scan.

The finite-precision enclosure is a reasonable **conditional specification**, not a completed certificate. The large `2^-45` allowance dominates the usual rounding accumulation for a 3D norm under the stated ordinary FP64 operations. Differences between bounded FP32 coordinates, their squares and 3D sums do not approach FP64 underflow or overflow. Outward bounds must include error maxima, their addition, boundary conversion and the final comparison. Ordering the authoritative squared distances, then bounding their ordinary norms, is coherent with the stronger scorer-order inequality. Runtime arithmetic must satisfy those assumptions; otherwise the proposed numerical-indicator fallback is appropriate. This diagnostic must remain nonvetoing and must not replace actual student scoring.

I independently checked the submitted unit-circle construction: source distance from angle zero is `2 sin(t/2)`, strictly increasing over the chosen small positive angles. Moving the first 15 displayed coordinates outward and the next 15 inward by `16 delta` swaps the selected sets while maximum error tends to zero. The teacher cutoff gap is only `2 delta`, so the sufficient bound correctly fails. This is an exact geometric witness; its limiting argument does not certify FP32 source ordering for arbitrarily tiny delta. The author explicitly labels that distinction. Adding unchanged far references dilutes population MSE without curing the query's failure.

The complete feature input makes teacher output a deterministic function of z, so the conditional residual variance is zero (interpreting vector variance as total squared deviation). That eliminates an omitted-input obstruction, not width, optimizer or unseen-support limitations. The multiplicity-weighted teacher gradient is also correct: a point with endpoint frequency `nu_i` receives display gradient `2 nu_i(y_i-y_Ti)/3` and hidden gradient `.2 nu_i(zeta_i-zeta_Ti)/32`. Deduplicating forwards while retaining gathered event multiplicity is essential.

## Primary-source audit

I opened the actual papers independently rather than relying on the submission's summaries.

- **Ba and Caruana, §§2.1–2.3, §3.2 and Table 1:** equation 1 regresses teacher logits; the linear bottleneck can fold into the input matrix. The 12M mimic's 21.6% TIMIT error is comparable to the 12M deep baseline's 21.9%, not to the 125M ensemble teacher's 18.5%. The transfer-set caveat supports the proposal's caution about reusing teacher-training inputs. These are empirical motivations, not a 64-unit coordinate-compiler theorem. [Official paper](https://papers.nips.cc/paper/5484-do-deep-nets-really-need-to-be-deep.pdf).
- **Urban et al., §§2.2–2.6 and Table 2:** the stated 69.5%, 87.3% and 92.6% at 10M parameters are correct for the listed architectures. The 160 precomputed augmented epochs include teacher predictions, with shared ordering for students. The remaining compression gap supports scoped negatives and counting teacher work; it does not establish a basemap impossibility. [Author manuscript v4](https://arxiv.org/pdf/1603.05691v4).
- **Park et al., §3.2, equations 5–11:** mean-distance normalization, normalized displacement angles, Huber penalties and optional task loss are as described. Translation, orthogonal frame and positive scale remain unconstrained by those normalized relations. The paper uses all minibatch tuples and cautions that relations alone do not convey needed individual outputs. The proposed exclusion of these extra targets is justified. The official PDF returned 403; I checked the author manuscript. [Primary manuscript v2](https://arxiv.org/pdf/1904.05068v2).
- **Czarnecki et al., §2 equations 1–2; §3 Theorems 1–2/Proposition 1; §4.1–4.2:** derivative targets and projected targets are additional supervision. The compact-domain C1 approximation statement and finite interpolation statement do not bound this student's width or unseen error. The Ackley discussion supplies the stated high-frequency, low-data caveat. No derivative objective is hidden in the proposed first fit. [Official paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/758a06618c69880a6cee5314ee42d52f-Paper.pdf).

The local 0233 note corroborates the corrected DINO regression values and explicitly limits their scope. I did not inspect its old models or outcomes outside the supplied research record, and did not read another R3 draft.

## Serving, exposure and complete-cost audit

The arithmetic and model-size counts check: 26,083 new trainables; 3,605,255 resident neural scalars; 14,814,248 FP32 neural/source bytes. Replacing 101,504 counted field operations by 51,968 head FLOPs reduces the stated leading total by **0.66512%**, while increasing resident state. This supplies a strong economic warning, not a measured latency result. The qualified fused teacher, full host-input-to-host-output timing and distinct batch-throughput guard are appropriate comparators. The new release must still compute the hidden components needed by its joint projection.

The maximum complete roster is four consumers: P and D in each of two qualifying spaces, 163,840 successful updates each, with descriptive 81,920 exports. This totals 655,360 updates and 10,737,418,240 repeated pair events. The two D fits have the same numerical count of teacher-target endpoint visits. These are visits, not independent points or labels. The four-fit R2 producer screen remains a dependency, yielding eight total fits and 3.50 GPU-stage hours at the stated ceilings. Replaying its event prefixes does not create independent exposure; the proposal correctly requires actual event-hash identity before reusing counters.

Caches are 1,624,000,000 training bytes and 444,000,000 reference bytes per space before overhead. Releasing the owned training cache before reference scoring and handling spaces sequentially makes the nominal 2 GiB scratch allowance plausible, subject to real index, gather and restart buffers. It does not authorize deleting inherited artifacts. The worst-case unique-endpoint feature traffic is **17.527 TB** over all four fits. The .60h fit allowance implies 3.296 ms per successful update before overhead, or 2.637 ms if that allowance alone includes the 1.25 steady-path multiplier. Those are admission requirements implied by a planning allowance, not measured throughput or additional fixed gates.

Timing is itself material projector work: per model and space, singleton warmup/timing contributes 1,480 rows and batch warmup/timing contributes 491,520 rows, totaling 493,000. Across T/P/D and two spaces this is **2,958,000 rows**, including 986,000 teacher rows beyond training/reference label production. The proposal says timing is charged; make these counts explicit in the eventual measured ledger, including repeated calibration IDs and warmups. The two million training teacher rows and two million clean-reference teacher rows are separate passes across the two spaces. Student final-training error passes, all four student checkpoint projections, direct/cache qualification and the cost pilot are additional work. Reusing a teacher score does not eliminate teacher-reference outputs needed to measure paired coordinate errors.

Ten primary and six hidden profiles, 768 million 32D calibration/reference distance opportunities, six final B15 contrasts and the conservative one-space multiplicity rule are consistent. Complete-family point weighting, own-reference scoring, broad-budget/tail harms and conditional-on-selection language are retained. No seed/support-draw interval is claimed. A narrow allowed-loss margin may remain unresolved; the proposal's distinction between failure and inconclusive evidence is appropriate. Shared-feature inheritance and teacher selection prevent a causal claim that iteration was necessary to learn these features.

## Minimum discriminator and coordinator handoff

The cheapest useful next action is the already required complete-cost pilot **after** a useful qualified R2 final teacher exists. Correct R3-1's statistic scope, repair the bounded cache validator, and retain the joint-projection mechanism description. If serving savings and the complete roster remain plausible, one qualifying space requires exactly P and D under the .75h ceiling; two spaces require all four under 1.25h. Do not omit P, substitute S0 as its control, select another teacher after outcomes, or add the raw-input student.

Report two independent conclusions after any admitted fit: (1) whether output labels improve source utility over the identical pair-only consumer and whether either retains T; (2) whether a retained student meets the measured serving rule. If utility survives but speed does not, preserve the useful static/training-stage result and reject only the serving economics of this release/workload. If the cost prerequisite fails before fitting, there is no student-quality or training-prior result to infer. If MSE falls but utility does not survive, preserve the scoped surrogate failure. The gap certificate may explain a result but is not a promotion criterion.

R2 remains the preferable first P3 allocation; R3 replaces its fine-only conditional follow-up if selected. The full 48-hour portfolio is not allocated by this review, and failed pilots/producer work retain their debit. R1 remains an alternative subject to its existing nonreset fallback rule. No separate atlas is required before this global F hypothesis.

The submitted CPU check replayed with identical scientific values. The independent check adds the squared-gap and omitted-reference witnesses, the hidden/display projection derivative, the quantile counterexample and cost arithmetic; it used under 11 MiB RSS and under .001 seconds. All execution used an empty CUDA device list, one numerical thread, one worker, nice 19 and a short timeout. No GPU, model/corpus load, source graph, protected numerical outcome, queue edit or child agent was used. These checks qualify algebra only, not a runtime or empirical compression claim.
