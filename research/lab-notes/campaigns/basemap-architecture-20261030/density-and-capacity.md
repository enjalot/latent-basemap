# Why an architecture study needs a density axis

**Coordinator theory note, October 30, 2026.** This explains a possible mechanism and its experimental consequence. It is not a fitted model of MONET or OpenAlex, a proof of either corpus's intrinsic dimension, or an estimate of their best achievable B15.

A frozen mapping can generalize smoothly from limited support while its fixed-budget neighbor recovery deteriorates as the reference population grows. There is no contradiction: approximation of a function and preservation of increasingly fine neighbor ranks are different demands. The architecture program needs to measure both training-support scale and served-population scale.

## A simple projection calculation

Consider independent samples from a locally uniform, full-dimensional distribution in \(\mathbb R^m\), and a fixed coordinate projection to \(\mathbb R^d\), with \(d<m\). Work away from boundaries and in a regime where local source density is approximately constant. Also assume a finite, positive, locally regular projected density at the query image: local source density alone does not control all other mass along its projection fiber. The radius containing roughly \(k\) source neighbors satisfies

\[
N\rho_m V_m r_k^m\approx k,
\qquad r_k\asymp(k/N)^{1/m}.
\]

The image of a typical source-neighbor displacement has projected magnitude of order \(r_k\), with a dimension-dependent factor. A projected ball of that radius has probability mass of order \(r_k^d\). It therefore contains roughly

\[
B_{\rm competition}\asymp N r_k^d
\asymp k^{d/m}N^{1-d/m}
\]

reference points, most of which can differ greatly in the discarded coordinates. More explicitly the scale is `N rho_d V_d c^d [k/(N rho_m V_m)]^(d/m)`, with c a typical nondegenerate angular projection factor. This is a scaling heuristic for this projection/distribution model. It does not give an exact expected rank of each source neighbor, since source-radius fluctuations, angular projection, boundaries and conditioning change constants and distributions.

The important consequence is qualitative: increasing \(N\) can increase map competition even when the mapping is known exactly and no fitting error exists. The geometry of small neighbor radii is also why neighborhood-based intrinsic-dimension estimates depend on scale and sampling. See [Facco et al., TWO-NN](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610237/) for the local-density assumptions behind one such estimator. A single finite-sample dimension estimate should not be plugged into the expression as a corpus-wide law.

For a smooth nonlinear map, a local rank-\(d\) derivative and regular image density can produce a related effect. But globally learned folds, discontinuities, discrete membership, variable dimension, concentrated semantics and finite data invalidate a casual transfer of this calculation. Treat it as a failure construction and a reason to run the density contrast, not as a universal impossibility theorem. The small exact neighbor-relation obstruction in [the shared math note](coordinator-math.md) is a different argument with a different scope.

## What internal dimension can change

A learned 32D internal representation can improve source geometry, provide a more discriminating router, and allow conditional decoders to place points differently in named windows. Those are testable benefits. If the final service always returns one fixed 2D coordinate and all records compete by its Euclidean distance, an excellent 32D representation does not automatically transmit its neighbor ordering through that final bottleneck.

An atlas changes the competition population. If a router puts nearby source points into shared charts, each chart can spend more of its 2D area on a smaller region. The cost is that some true neighbors cross a boundary, some points appear in several charts, and viewers need a coherent way to move between frames. More charts are not automatically more effective capacity: useful coverage, balanced exposure and distinct local information must increase too.

There is also an approximation issue. Suppose, for one fixed ideal map, a learned projector has coordinate error at most \(\epsilon\) per point in a common frame. Its error in a pair distance is at most \(2\epsilon\) by the triangle inequality. Comparing two candidate distances can accumulate up to \(4\epsilon\) uncertainty. A sufficient condition for preserving a particular rank comparison is therefore an ideal distance gap exceeding \(4\epsilon\). This is a deterministic sufficient condition, usually loose; it requires a meaningful ideal target and aligned frame. As competition densifies, many rank gaps shrink. A seemingly small approximation error can then matter more. Coordinate MSE alone neither bounds every point's error nor supplies an ideal source-faithful map.

## Consequences for the future 48-hour program

Use existing, exposed data roles and already qualified source truth. Do not open new reserves or regenerate a whole corpus merely to complete a grid. For each selected architecture, separate these contrasts:

| Contrast | What remains fixed | What it can explain |
| --- | --- | --- |
| More unique training support | Served queries/references, architecture, declared work policy | Whether the learned map is still support-limited under that policy |
| More served references | Frozen checkpoint/router/chart versions and query identities | How competitor density and newly available source neighbors change recovery |
| Current versus fixed source targets | Same growing reference ladder | Separate harder competition for old neighbors from changes in source truth |
| Better high-dimensional routing | Query/reference identities and full-source truth; compare actual payload | Whether eligibility improves before changing local geometry; optionally score unchanged overview coordinates within each router's memberships |
| Better local decoder | Frozen membership and total candidate budget | Whether coordinates improve within the same eligible population |
| More parameters or compute | Support and serving contract | Whether greater model resources help, with both work and wall time disclosed |

The density ladder should begin with already retained small/reference panels and extend only after cost qualification. A large-catalog projection can consume the budget without resolving the architecture comparison. A branch that succeeds at routing but fails local placement is an informative partial mechanism; a branch that succeeds at local placement but misses boundaries needs a routing/overlap follow-up. Neither should be reported as a universal map.

With 48 GPU-stage hours, the program cannot estimate a full model-size × support-size × architecture × draw × seed × population response surface. Its purpose is to identify mechanisms worth a later capacity study and to retain their limits. Any selected deeper comparison should report which of these axes remains fixed or unresolved. A flat 2M→4M curve on one architecture and one population does not answer whether 1M examples represent the entire embedding space.
