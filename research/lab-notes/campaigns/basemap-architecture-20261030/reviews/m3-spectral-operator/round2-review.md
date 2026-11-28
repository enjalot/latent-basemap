# M3 round2 independent adversarial review

Reviewed October 30, 2026. Frozen proposal SHA256: `2bee09cdf412d93fe7a1be389c9deb0b13f20c3968a3ad4b92ff5e2b666ecad1`. The [receipt](round2-review-manifest.json) binds the proposal, mathematics, source record, researcher checks, and independent reviewer fixtures. No other second-round proposal or developing review was read. R1 files and the shared geometry audit were preserved.

**Recommendation: repair then test the minimal form. Prefer the repaired R2 screen to R1 for an inference-architecture question.** The six-step nonlinear operator is mathematically coherent and materially different from the first round's auxiliary-target intervention. Its main formulas survive this review. The proposed conditional-versus-static follow-up, however, changes the attainable range of constant conductances as well as conditioning. The training recipe also needs an immutable binding before the six-fit comparison can be reproduced or costed. These are repairable design issues, not reasons to reject learned-memory operators.

## What the model actually does

Each canonical 768-vector independently produces a 32×16 forcing field, a 32-value gate/readout code, and a 64-value raw-input bypass. On a fixed complete topology of 32 labeled feature slots, it computes 496 conductances from that input and performs six simultaneous radial diffusion updates. A flattened field, gate code and bypass feed a 608→128→3 decoder. All learned components train through the same direct source-relation objective. No corpus graph, teacher target, neighbor attachment, arrival memory, eigensystem, or implicit inverse is evaluated at placement time.

The strongest plausible mechanism is an optimization and representation bias: the field can modify slot contrasts through symmetric, bounded, nonlinear interactions while retaining its channel means. A fixed affine head cannot generally absorb these updates. This establishes an actual computation, not an expressivity advantage over nonlinear attention or an MLP. Both proposed controls are credible alternatives.

The serving contract is one frozen **F** map. Canonical preprocessing, weights, keys, biases, topology and six-step numerical implementation determine each coordinate. The fixed slots are neither source landmarks nor named windows. There is no A or T capability here. Persistent state consists of learned parameters, small edge indices, inherited preprocessing, and the application's usual placed-coordinate index. No stored per-reference forcing field, gate array or iterate tape is required. Numerical batch/reload parity remains a future implementation qualification, as the proposal acknowledges.

## Severity-ranked objections and repairs

### R2-1 — High, attribution defect confined to the conditional follow-up: the static arm has a narrower constant-gate family

**Evidence.** Proposal lines 169–171 remove `a_i*a_j` while retaining `theta_e=2*tanh(b_e)`. The static logits therefore lie in `(-2,2)`. Dynamic logits can lie in `(-3,3)`, including when the gate is completely independent of input. Thus the proposed intervention removes both conditional variation and some attainable constant graphs.

A legal counterexample sets `W_q=0`, every query bias to `atanh(0.5)`, identical unit keys `(1,...,1)/sqrt(32)`, and each `theta_e=1.8`. Then every input has the same edge logit

```
1.8 + tanh(sqrt(32)/2)^2 = 2.7861231693707356,
g_dynamic_constant = 0.9448252574136365.
```

Every edge of the proposed static arm instead satisfies

```
g_static < 0.05 + 0.95*sigmoid(2) = 0.8867572240789882.
```

There is no input conditioning in this witness. Consequently, an O6 advantage over this static arm cannot uniquely identify a benefit from conditioning. This does not predict that the confound will explain any future result, nor show that surrounding learned layers cannot compensate. It shows that the contrast changes a second relevant degree of freedom.

**Minimum repair.** Keep the initial O6/A2/M256 screen. For the follow-up, allow the static graph to cover every attainable dynamic edge value, for example `g_static=0.05+0.95*sigmoid(3*tanh(c_e))` with the same 496 constant edge parameters. This is a deliberately strong constant-graph comparator; retain F, direct q, bypass, radial nonlinearity, step count and decoder. State its initialization, active/masked parameters and arithmetic. Alternatively retain the original arm but narrow the conclusion to the two specified packages rather than isolating conditioning.

**Closes with:** the revised control equation and interpretation, plus an algebraic range-containment check. No extra fit or corpus experiment is needed to repair the design.

### R2-2 — High, reproducibility and continuation defect: “current registered” does not bind a scientific recipe

**Evidence.** Proposal lines 62 and 153 refer to the current registered objective/optimizer without naming an immutable configuration or listing its values. The manifest hashes the research contracts, not an executable scientific recipe. The available trainer has multiple kernels, positive-target modes, negative policies, optional losses, precision modes and learning-rate schedules. Its default settings are not a safe substitute for the campaign recipe. The read-only trainer snapshot is recorded in the receipt.

The consequential ambiguity is the learning-rate clock. The [capacity plan](../../../../../guides/plan-basemap-universality-capacity-20261027.md) specifies Wshort=323,102 as a prefix of the common 650,874-update schedule. The new proposal specifies a 100K screen and continuation to Wshort but does not say whether the screen is a prefix of that horizon, a newly annealed 100K run, or another schedule. Reducing the screen horizon after a cost pilot could silently change the schedule too. Continuing a completed short cosine schedule versus training a static model from scratch on a long schedule would confound the intended conditional comparison.

**Minimum repair.** Bind one existing immutable recipe/configuration and list all overrides, or add a compact complete recipe table. It must identify source/support/graph role manifests, fresh initialization versus inherited checkpoint, seed and common module initialization, input normalization, exact map kernel/loss and weights, positive/negative sampling and refresh clock, pair batch and endpoint treatment, optimizer hyperparameters, precision/accumulation rules, and successful-update schedule. In particular, fix the LR horizon separately from the screen stopping point and define the continuation/resume behavior for both dynamic and static arms. Specify missing A2 details such as LayerNorm epsilon and attention scaling through a named implementation or explicit values. Existing metadata can supply these bindings; no array/model load is requested.

**Closes with:** a frozen configuration/override artifact and a response showing how the 100K or cost-reduced prefix extends to the same Wshort clock. A later implementation must verify the bound recipe, but a production run is not needed for review closure.

### R2-3 — Medium, prospective interpretation: the alternative utility branch and follow-up trigger are underspecified

**Evidence.** Line 163 gives a +0.5 pp B15 planning margin against M256, makes A2 visible, and allows a 20% cost improvement at equivalent geometry. Line 169 requires O6 to be useful against both controls. It does not specify the corresponding A2 quality criterion, the B15 non-inferiority margin for the cost route, which measured cost endpoint gets the 20% comparison, or whether a follow-up can be source-specific. Training time, warm singleton p95, batch throughput and weight bytes can disagree.

This does not invalidate reporting the six-arm profiles. It leaves enough discretion to choose the favorable cost measure or comparator interpretation after results. The existing B250/B2000 and zero-B15 harm limits are useful and should remain explicit.

**Minimum repair.** Add a short outcome table defining the primary O6–M256 and O6–A2 contrasts in each source, the endpoint and margin for any cheaper-at-equivalent-quality claim, and the interpretation of mixed-source or uncertain results. A descriptive result need not be turned into a pass/fail gate. If no cost-selection branch is intended yet, state that cost profiles are descriptive and do not activate that branch. Do not add seeds, fits, reserves, or a new portfolio gate.

**Closes with:** the prospective interpretation table. This is a specification repair, not a demand for narrow future intervals or proof of utility before exploration.

## Independent source audit

All sources below were opened directly. Their conclusions are not transferred to unseen basemap quality.

| Primary source and exact material | Verified claim and transfer limit |
|---|---|
| [GRAND](https://proceedings.mlr.press/v139/chamberlain21a/chamberlain21a.pdf), §§3.1–3.3, equations (1)–(4) and discretization discussion | Graph diffusion is expressed through gradients/divergence and attention; positive normalized mixing supports a maximum principle. O6 adds forcing and a symmetric radial vector flux, so its convexity/contraction needs its own proof. The proposal correctly supplies one. Observed graph nodes and learned private slots are different objects. |
| [monDEQ](https://papers.nips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf), §§3.2–3.5, equation (6), Algorithms 1–2, Theorem 2/equations (9)–(11) | Existence of an equilibrium, convergence of a chosen iteration, and its implicit derivative are separate claims. The paper's backward linear solve is for an equilibrium. O6 correctly differentiates six actual steps instead; it cannot inherit constant-memory equilibrium backpropagation. |
| [Official monDEQ splitting.py](https://raw.githubusercontent.com/locuslab/monotone_op_net/master/splitting.py), `MONForwardBackwardSplitting.forward/backward` | The online code uses tensor-norm tolerance loops and an equilibrium backward procedure. Copying its batch-aggregated stopping rule would not establish pointwise finite-step identity. The proposal avoids this. This is a live branch source, not a frozen implementation dependency; no code was executed. |
| [Elastic GNN](https://arxiv.org/pdf/2107.06996), §3.1 equations (5)–(8), §3.2 and Theorem 1 | Fidelity and graph penalties yield a nonlinear message-passing optimization; the group penalty couples channels. Its normalized incidence and nonsmooth primal–dual algorithm differ from O6. Neither its convergence conditions nor attack robustness establish a denoising prior for the learned slots. |
| [IGNN](https://proceedings.neurips.cc/paper/2020/file/8b5c8441a8ff8e151b191c53c1842a38-Paper.pdf), §4, Theorem 4.1 and §4.2 | The Perron–Frobenius condition assumes componentwise nonexpansive activation and a particular graph/weight operator. O6's radial cross-channel map is different. The proposal correctly does not invoke this theorem for its own model or invoke long-range graph reach on a complete topology. |
| [Set Transformer](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf), §3.1 equations (6)–(10), §3.4 | SAB/MAB supply an attention comparator; ISAB introduces learned inducing vectors. The source MAB is post-LayerNorm, whereas A2 explicitly chooses pre-LayerNorm and adds log-gate bias. That is a legitimate specified adaptation, not an exact source reproduction. Its fixed labeled flattening carries no set-invariance theorem. |
| [Understanding Convolution on Graphs via Energies](https://arxiv.org/pdf/2206.10991), §§4.1–4.2, Theorem 4.3 and §5 | Symmetric channel mixing can create attractive or repulsive dynamics and favor different frequencies. O6 intentionally excludes repulsion inside its convex operator. The source's asymptotic spectral results do not prove either oversmoothing or useful detail for this finite learned-memory model. |

No central claim depended on an unverified secondary citation. These sources support the methodological distinctions; the proposal's specific radial operator and numerical constants are its own construction.

## Mathematical checks

Write `psi(s)=a*s`, with `a=(1+||s||²/4)^(-1/2)`. Direct differentiation gives

```
Dpsi = a*I - (a^3/4)*s*s^T.
```

Its eigenvalue along s is `a^3`, and the orthogonal eigenvalues are `a`. Thus `0 < Dpsi <= I`. For the complete graph, `B^T B = m*I - 11^T`, so the Hessian of the stated energy satisfies `I <= H <= 3I`. The update Jacobian `I-H/3` consequently lies between zero and `(2/3)I`. Integrating it along a line proves the global Frobenius contraction; no entrywise-max contraction is needed. Strong convexity/coercivity gives a unique equilibrium, and the descent bound and `2*||Z6-Z5||_F` certificate follow. Six steps define the model even when the certificate is loose.

The coordinatewise update has nonnegative coefficients: the own-slot coefficient is at least `2/3 - 31/48 = 1/48`, and all coefficients including forcing sum to one. This establishes the channel-range claim. Antisymmetric edge flux cancels on summation; starting at F preserves each slot sum. A mean-only decoder would indeed erase the operator's effect. Flattening avoids that algebraic collapse, although learned weights may still ignore contrasts.

The equilibrium differential and its signs are correct:

```
H*dZ* = dF - (2/m)*B^T[psi(BZ*) * dg].
```

At fixed g, the forcing Jacobian is `H^-1`, with eigenvalues in `[1/3,1]`. This claim is explicitly about equilibrium, not a lower singular-value guarantee for the finite unroll or final map. The gate derivative bound also checks out: each key has norm at most one and `0.95*sigmoid' <= 0.2375`, yielding the stated `0.475` bound. The forcing coefficient in finite-step input stability remains one because `eta=1-kappa`; the gate term acquires `1-kappa^T`. No bound on the upstream neural derivatives follows.

The finite reverse pass is correct, including the accumulated gate adjoint and the extra initial-state contribution to F. The radial derivative's rank-one cross-channel term is essential. The [independent script](round2-review-checks.py) uses separate fixtures and verifies an energy directional derivative and a joint F/g finite-unroll VJP. Errors were `2.27e-11` and `6.04e-11`, respectively; conserved-sum error was `2.22e-16`. A constant slot translation attains the sharp Frobenius factor 2/3. The checked six-step equilibrium error was 0.004865 versus a 0.011341 certificate. These small fixtures corroborate the algebra; they do not qualify a GPU custom backward or floating-point scatter order.

The source-valid failure construction also survives. On `x(t)=(cos(t),sin(t),0,...)`, cosine and Euclidean distance from t=0 both put 0.25 before 0.27. The independently reduced two-group recurrence gives displayed coordinates 0.1225711783 and 0.1088660754, reversing that order. A finite upstream network can interpolate the three permitted forcing/query values, and `SiLU(z)-SiLU(-z)=z` implements the claimed readout. No source-metric violation is needed. Energy descent and stable internal dynamics therefore do not certify source-neighbor preservation.

Finally, fixed g with linear flux is a fixed matrix polynomial and folds into an affine readout. Radial nonlinearity prevents this generally. The conductance family remains restricted: its input logit contribution is an outer product, and `g(q)=g(-q)` exactly. Those are useful capacity limitations, not defects in a proposal that makes no arbitrary-operator or injectivity claim.

## Controls, exposure, and full cost

O6, A2 and M256 have the same available forcing, gate information, direct q and raw-input bypass, with no early common 32D bottleneck. A2 accesses gates through logit biases; M256 gets their complete upper triangle explicitly. Their information is available through different computations, as intended. M256 has a preserved 512D residual path despite its 256-wide hidden branch. Its extra parameters are disclosed. This is a valid architecture-package comparison after R2-2 is repaired; it does not isolate six steps versus one, weight tying, symmetry, convexity, or conditioning individually. No additional zero-step fit is indispensable to that initial question.

Independent parameter arithmetic reproduces all three counts. The following forward arithmetic excludes the separately listed nonlinear, reduction and transport costs:

| Quantity | O6 | A2 | M256 |
|---|---:|---:|---:|
| Trainable parameters | 4,229,971 | 4,236,531 | 4,619,859 |
| FP32 weight bytes | 16,919,884 | 16,946,124 | 18,479,436 |
| Common affine plus counted mixer FLOPs/point | 8,749,632 | 8,973,056 | 9,227,008 |
| Sequential mixer units | 6 updates | 2 attention/FFN blocks | 1 two-affine residual block |

The 496-edge complete topology, 6,080 learned graph-parameter bytes and 7,936 edge-index bytes are accounted for. So are the O6 16,320 saved-state bytes/point, 2,976 forward reciprocal square roots/point and edge scratch. The reverse pass must recompute radial quantities and scatter adjoints; these are additional to the forward table. The roughly 450 MB operator-buffer estimate at 20K endpoint evaluations is plausible with chunked adjoints, not an upper bound on total training memory. Full common activations, all three arms' tapes, optimizer state, input/graph residency, library workspace and compiler/kernel choices still require the planned pilot.

The nominal initial ledger sums correctly to two GPU-stage hours and retains all six fits. At 100K updates in a 900-second fit/projection slot it requires more than 111 successful updates/s before allowing for projection/loading. The [historical A1M small-model fit table](../../../basemap-universality-capacity/quality-cost-report.md) reports 1.189–1.276 fit hours for 650,874 updates. This makes the proposed short-screen scale understandable, but does not establish O6/A2 throughput: these mixers introduce sequential work, and materialized edge tensors can turn modest FLOP counts into substantial memory traffic. The already required cost-only pilot is essential. This is a forecast risk, not a newly discovered mathematical blocker or a request to run that pilot now.

The full evaluation is not free: six models imply 24.576 billion query/reference distance pairs at the stated 4,096×1M scope. Worst-budget source-severity gathers can logically read about 755 GB across the six models before reuse. The fallback truth scan arithmetic, about 6.291 TFLOPs per source, is correct. The proposal separately budgets 24 CPU-core hours, 4 GiB host, 8 GiB GPU, 4 GiB scratch and 2 GiB retention, and requires compatible truth manifests. No new reference-support search, teacher bank, or source graph has been omitted. Missing compatible truth or an over-budget implementation must trigger the already specified new cost decision, not a silent smaller evaluation.

The follow-up arithmetic also sums to four additional GPU-stage hours; reused O6 prefixes are counted once, and A2/M256 remain short-horizon comparators. This can test the repaired conditional-versus-static contrast at Wshort, but cannot establish superiority over longer-trained A2/M256. R1 and R2 remain alternatives inside the same conditional six-hour M3 envelope and the aggregate 48-hour program. No allocation or execution is authorized by this review.

Exposure reporting is appropriately broader than update count: fitted support, graph endpoint/family/edge coverage, repeated events, inherited encoder/PCA information and distinct-role unions remain separate. The target is unchanged across arms and all training gradients reach the displayed map. There is no new auxiliary target or hidden source reranking. Exact source truth, full-reference budgets, tie mass, zero fractions, tails, collision cohorts and broad-panel metrics are retained. Fitted/unseen panels and protected roles remain separated. Query-family intervals cannot stand in for fit-seed or support-draw uncertainty.

## Smallest discriminating study and coordinator handoff

After R2-2 is fixed, the smallest useful initial question is O6 versus M256 at common support, information, source-event policy and successful-update clock. The submitted six-fit screen adds A2 in both sources and is the better retained card: it confronts both strong simpler explanations without adding a speculative teacher or chart stage. Cost admission must price the whole roster and complete declared scoring before inspecting development quality. If the common affordable horizon is underexposed or optimization remains active, report that limit rather than a family negative.

Only after a useful initial result should the repaired constant-graph comparison ask whether input conditioning matters. R2-1 can be repaired without adding fits. R2-3 clarifies the prospective interpretation and does not require a new testing roster. Production forward/backward parity, full-stage feasibility and corpus utility are future observations; the present design review cannot close them.

**Strongest insight:** a fixed private feature graph can support a genuinely nonlinear pointwise inference operator with explicit finite gradients and no support-attachment dependency. **Most serious objection:** the original static follow-up cannot attribute an advantage solely to conditioning. **Minimum repairs:** broaden/narrow that control honestly, freeze the scientific recipe including continuation clock, and specify the alternative utility interpretation. **Round choice:** prefer repaired R2 for the architecture question; preserve R1 as the reviewed graph-supervision alternative if training priors are the portfolio priority.

The independent fixtures used standard-library Python, one worker, accelerator invisibility, one-thread environment variables, nice 19 and a 384 MiB address-space limit; observed process high-water memory was about 12.4 MiB. No GPU/MPS, corpus array, trained model, source graph rebuild, protected outcome, queue/controller change, or child agent was used.
