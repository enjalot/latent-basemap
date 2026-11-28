# P2 round 2 — response to independent review

**Status:** both mandatory design objections accepted and repaired; requesting independent closure. No trained result, execution admission or promotion is claimed. Campaign evidence remains frozen at **2026-10-30 04:06 UTC**, with the previously cited report snapshot at 03:42:53 UTC. The [revised proposal](round2-revised.md) is the current design. The [original R2 proposal](round2-proposal.md), [math](round2-math.md), R1 submissions and reviewer files are preserved.

I read the complete [frozen review](../../reviews/p2-anchor-attention/round2-review.md), SHA256 `35e95d32bdf6ff3a5db138aa8081bbf1049ea748ab5764f8e3c459ad9bc275c9`, and its manifest. I read no other unpublished R2 proposal. No GPU, corpus/model loading, graph reconstruction, queue/controller or protected numerical work occurred.

| Objection | Disposition | Concrete repair and evidence |
|---|---|---|
| **R2-1, high: shared22 chart control confounds decoder attribution** | **Accepted.** “Full input interface” was insufficient because the first affine imposed a shared source projection before chart-specific nonlinear processing. | Revised §4 replaces the funded 2096→22→3 MLP with the already-defined **48,393-parameter full-value gated head**. Exactly three heads remain. Equations, shared initialization, controller initialization, differential, construction, state bytes and costs are explicit in §§4,7,8,10. The former MLP is unfunded. |
| **R2-2, medium: local primary selection/aggregation not bound** | **Accepted.** Shared eligibility alone did not identify the served estimator. | Revised §6 fixes nearest-one default j*, a reference window containing records whose nearest-two memberships include j*, identical truth/weights/budgets across root and all heads, paired family uncertainty, and explicit invalid/support-limited treatment. A second view, union or oracle cannot pass the primary gate. |

## R2-1: replace the shared value bottleneck

For the removed control, define
`z(x)=Wv[vec(T0),vec(Z),p] in R22`.
Its chart output is
`h_j(x)=W2 SiLU(z(x)+We e_j+b1)+b2`.
Every registered output factors through z. Its stacked Jacobian has rank at most22 even when all input fields are present and Z is nonlinear. My previous qualification about hidden width did not fix this causal problem.

The funded replacement is now:

```text
v = vec([T0,Z])                            # 2048 raw values
r = SiLU(affine48→19([p,e_j]))              # controller only
g = 1 + affine19→2048(r)
H_g(x,j) = affine2048→3(g*v) + affine32→3(p)
```

For fixed chart j, its differential contains `Wout diag(g_j) J_v` as well as controller/p terms. A source direction removed by p can still affect the output through v. The nineteen controller units do not force all values through a shared nineteen-dimensional source code.

The revised roster is **H_f full attention / H_p p-only attention / H_g full-value gating**, all on the same selected frozen root. The two attention heads retain their shared tensor initialization; chart embeddings are copied across all three. The revision explicitly initializes chart embeddings and attention L with Normal(0,0.02), hashes them, and initializes the gate-output affine to zero so its initial multiplier is one. The other gate affines use the declared named-module Xavier policy. I do not claim equal initial functions across the different decoder classes. Equal initial root predictions likewise do not imply equal gradient geometry.

| Quantity | H_f or H_p | H_g replacement |
|---|---:|---:|
| Trainable parameters | 47,555 | **48,393** |
| FP32 parameter bytes | 190,220 | **193,572** |
| Leading matrix FLOPs for first chart | 584,064 | **92,128** |
| Additional gate products | — | **2,048** |

H_g is 838 parameters, or 1.762%, larger than attention. The three-head roster totals **143,503 parameters / 574,012 bytes**; only the chosen head need be deployed. Norms/nonlinearities, memory traffic, frozen encoder recomputation, route and frame work remain part of measured serving/training cost.

The available gate construction can assign one triplet of raw values to each of sixteen chart IDs. Its sixteen registered outputs can have rank48 without attention. The tiny check constructs that matrix and obtains rank48 exactly; the same construction restricted to two charts has rank6. This is an interface construction, not an empirical result or proof of required production dimension.

**Remaining distinction:** H_g's gate reads p and chart identity, whereas attention keys also depend on the full bank. Thus H_f−H_g tests the specified conditional mixing mechanisms and their optimization at actual cost. It does not establish attention necessity versus every possible full-input MLP/gate. The chart-conditioned plain MLP remains a documented alternative, not a fourth fit.

**Cost repair:** there is no extra fit or GPU entitlement. All three revised head paths must be timed again in the already-reserved pilot/qualification allowance, including frozen encoder recomputation and event machinery. No padding is added to H_g. The 65,536-update three-head horizon still means196,608 updates: a simplified common rate54.61/s before or65.54/s after the1.20 multiplier in the existing one-hour fit slot. The prospective32,768 fallback is27.31/s before or32.77/s after allowance. Actual admission uses the sum of the three measured times and all construction/scoring/qualification work; it may shorten all three together before outcomes or leave local testing unrun.

## R2-2: evaluate the default view a user receives

The primary is now one contribution per query at
`j*(q)=argmin_j (source squared distance to centroid j, immutable chart ID)`.
For that j*, `V(q)` contains the fixed full-reference records eligible for that chart under nearest-two membership. H_f, H_p, H_g and unchanged root coordinates are evaluated in **the identical V(q)** against **the identical full-reference source-top-15 weights**. The root comparison therefore measures geometry beyond filtering.

Primary budgets remain15/250/2000 and0.01%/0.1%/1% of the full reference count, with the revision binding ceiling-to-integer and recording clipping by the window size. Truth is never recomputed within a window. C must match exactly across heads. The ordinary4096-query primary panel has uniform1/4096 weights; if its existing sampling manifest is unequal-probability, the revision binds normalized inverse inclusion probability weights before the pilot. Missing required sampling design blocks admission. Extra rare-region strata and chart-balanced means remain separate. Shared family-bootstrap draws retain these base weights and paired per-query differences.

The fixed primary population is not reduced after outcomes. Any positive-weight query whose selected chart is support-limited, missing, numerically invalid or unqualified makes the complete primary result incomplete/unscorable and withholds a complete pass. Report the affected query weight and families/cohorts. Do not reroute to the second chart, insert overview fallback into this contrast, or renormalize over successful cells. A valid empty window is different: it receives C=R=0. A supported-only descriptive subset must be fixed from common training support/event exposure before head quality and cannot replace the primary.

The supported API still permits overview fallback as a separate operational result. That does not repair a missing local scientific contrast. Second-view, candidate-union, chart-balanced or oracle scores are secondary and cannot satisfy the primary threshold. No extra scorer/fit for those options is required.

The synthetic policy check has two queries with weights0.25/0.75. Their default coverage is0.75 while a union achieves1.0. An invalid chart affecting0.25 query mass yields a missing primary result, rather than a renormalized successful-only score. These arbitrary toy values check the policy distinction; they predict no corpus coverage.

## Other review findings carried into the revision

- **Rank48 boundary:** the witness concerns all sixteen registered outputs. A fixed pair of eligible3D outputs has only six differential components, so it does not create a rank32 obstruction. The proposal now says this directly.
- **Access versus lost information:** the allowed conclusion is that additional computed features help this decoder on this frozen parent. The p=t, x(t)=(t,t²) example shows an injective code can still be harder for a restricted readout to use. No full/p-only gain proves information-theoretic necessity or the insufficiency of every32D code.
- **Bank theorem:** `J_T^T J_T=I+AA^T` survives; with rank(A)≤256<768, the ambient minimum singular value is exactly one. This guarantees the retained real-arithmetic bank, not the downstream code or FP32 geometry.
- **Initialization/gradients:** zero outer residual matrices block interior gradients initially but allow outer gradients. The tiny check verifies nonzero interior gradients after one outer update in a scalar construction. The actual implementation must check its gradients during existing qualification; no training sweep is added.
- **Scope:** the root comparison remains normalized attention versus the matched multiplicative mixer on common full-input construction, including upstream adaptation. It does not isolate early versus late compression. No rotation, seed, early32, J-root, fourth-head or full-density fit is added.
- **Scheduling recommendation:** an explicitly prospectively reallocated prefix-parent access study could be valid, as the review notes. This revision does not quietly adopt a new schedule: it retains the original cost-selected continuation and three-head card, or marks the local branch unrun. Any coordinator substitution would need its frozen parent/horizon and complete revised ledger before head outcomes.
- **Persistent placement/navigation:** the per-record feature axis, frozen preprocessing/router/frames, exact timed-path serving checks and point-selected named-view boundary remain. Arbitrary viewport zoom and useful100M resolution remain unestablished.

## Verification and remaining objections

The new [check script](round2-revision-checks.py) and [receipt](round2-revision-checks.json) use pure Python binary64, one process/thread, nice19, empty CUDA visibility, a512MiB address-space cap and10CPU-second cap. The Python image's measured VmHWM was16,664KiB. Two short invocations were used; the second added direct /proc memory accounting because the lifetime rusage counter included pre-exec launcher memory. Both algebra runs passed. This is not production qualification.

Checks confirm the shared-code counterexample (maximum output discrepancy2.67e−15), gated rank48 construction, top-two rank6 limit, count arithmetic, primary-selection/invalid-cell policy, feature-access-without-information-loss example, and zero-outer gradient opening. Original R1/R2 artifacts listed in their manifests all retain their frozen hashes. The revision manifest records the new artifacts, reviewed dependencies and preservation checks.

I have no rebuttal to R2-1 or R2-2. Both are repaired at the design level. The strongest remaining objection is empirical: the bank and extra features may be sufficient, while the specified cheaper gate matches attention. Complete runtime/memory, actual FP32 persistence, trained source-neighbor quality, support adequacy, seed/basis robustness and navigation payload remain unmeasured. The proposal remains a six-hour replacement candidate inside the total48-hour portfolio, with two roots and at most the conditional three heads.

