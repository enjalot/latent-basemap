# Model size, compositional structure and local capacity

Coordinator theory note, October 30, 2026. These are reasons to compare architectures and interpret scale curves. They are not fitted laws for the two corpora or proofs that a useful low-dimensional basemap exists.

The number of records served is not the number of independent parameters a map must memorize. A linear function can be evaluated on a hundred million or a billion inputs without changing its parameter count. Its usefulness depends on whether the desired relationships admit such a simple function. Conversely, a function with many unrelated local details can require much more information and capacity. The basemap problem adds a separate complication: a faithful 2D/3D coordinate target may itself be unavailable for all source relationships.

## What approximation theory supports

[Yarotsky, Theorem 1](https://arxiv.org/html/1610.01145v3) constructs ReLU networks approximating the unit ball of `W^{s,infinity}([0,1]^d)` in uniform norm, for positive integer smoothness order s. As epsilon tends to zero, the bound is `O(epsilon^(-d/s) log(1/epsilon))` weights and computation units, with logarithmic depth and dimension/smoothness-dependent constants. This is an existence result for approximation of a specified smooth function, not an SGD guarantee or a statement about source-neighbor recall. Generic smoothness still carries a dimension-dependent exponent.

[Mhaskar, Liao and Poggio, Theorem 2](https://ojs.aaai.org/index.php/AAAI/article/download/10913/10772) studies a more structured class: smooth functions composed along a binary tree from low-dimensional constituents. A matching deep architecture has an approximation bound involving constituent dimension rather than the full input dimension in the accuracy exponent. The assumption is about the target function's composition; adding a tree to an arbitrary map does not establish that assumption. Their stated theorem uses a smooth activation class.

[Schmidt-Hieber, Theorems 1–2](https://jschmidthieber.personalweb.utwente.nl/publications/AOS1875.pdf) gives statistical bounds for sparse ReLU regression under explicit composition, smoothness, noise and architecture assumptions, including an empirical optimization-gap term. This usefully distinguishes approximation, sample information and optimization. The basemap's relational objective, dependent graph events and changing reference-rank target are different. These rates should not be plugged into a 1M/4M experiment as numerical forecasts.

The transferable hypothesis is that a suitable compositional architecture may represent a useful mapping more efficiently. Whether source embeddings have the needed structure, whether the chosen architecture exposes it, and whether the training objective can learn it remain empirical.

## A local-capacity calculation

The following is an illustrative approximation model, not an imported neural-network theorem. Suppose a region of diameter r in intrinsic dimension m has local error of order

`error(r,p) = a r^s p^(-s/m)`

when assigned p effective parameters. If K equal regions reduce diameter by `K^(-1/m)` but divide a fixed total parameter budget P evenly, then

`error(K^(-1/m), P/K) = a P^(-s/m)`.

The improvement from smaller domains cancels the loss of parameters per domain in this homogeneous model. The aggregate here is maximum error or a normalized weighted mean of equal local errors; an unnormalized sum over charts would multiply it by K. Merely making more charts is therefore not a general escape from the dimensional difficulty. Shared features, lower local dimension, heterogeneous complexity, easier optimization, or a changed candidate population can alter the conclusion. Each is a different mechanism to measure.

For a second illustrative model, let region j have evaluation weight w_j and approximation difficulty a_j, with error `a_j p_j^(-alpha)` for a common positive alpha. Minimizing weighted error under `sum_j p_j=P` gives, for positive weights/difficulties and continuous allocations,

```text
p_j = P (w_j a_j)^(1/(alpha+1)) / sum_l (w_l a_l)^(1/(alpha+1))
minimum weighted error = P^(-alpha)
    * [sum_j (w_j a_j)^(1/(alpha+1))]^(alpha+1).
```

This follows from the Lagrange derivative and the convexity of `p^(-alpha)`. It motivates adaptive capacity rather than equal capacity everywhere. It does not prescribe a basemap allocation: real experts have integer sizes, shared parameters, routing error, unequal local dimensions, finite support and nonconvex training. A rare region may deserve protection despite small average weight; a pure average-error allocation would otherwise underfund it.

For the proposed hierarchy/sparse-expert experiments, report total and active parameters, positive endpoints and distinct edges per local component, source-region tails and routing coverage. A million examples split among many charts can leave some heads poorly supervised even when global endpoint coverage is high.

## Architecture can change gradient interference

Let a point's displayed coordinate be `f_theta(x)` and let `J_x` be its Jacobian with respect to parameters. For an isolated loss contribution on point a, the first-order effect of a gradient step on point b is

`delta f_b = -eta J_b J_a^T grad_(f_a) loss + higher-order terms`.

The matrix `J_b J_a^T` describes cross-point parameter coupling for this local calculation. If `g_a` and `g_b` are the respective coordinate-loss gradients, the update increases b's loss to first order when `g_b^T J_b J_a^T g_a < 0`; a nonzero coupling alone is not conflict. For a pair loss, both endpoint terms appear; see [the pairwise derivation](coordinator-math.md). This is ordinary finite-dimensional differentiation where the map is differentiable, not an assumption of infinite width or a complete Adam dynamics model.

With fixed routing and independent chart-head parameter blocks, updates to one head have zero direct parameter-Jacobian effect on another head. A shared trainable trunk still couples them. A shared chart-conditioned decoder also couples charts through its weights, even if their chart embeddings differ. Thus local capacity can help by reducing conflicting updates as well as by increasing expressivity. It can also lose useful sharing or fail on sparse regions.

Attention, explicit optimization layers and multiresolution features can change these Jacobians without adding output dimensions. That is a plausible optimization mechanism. A useful hidden code alone is insufficient if the displayed readout discards its distinctions, if its derivative is suppressed, or if the objective rewards an unhelpful scale. The revised first-round controls deliberately test these alternatives.

## Why more samples can look flat

For an iid training draw of n points, a region with probability mass p is unseen with probability `(1-p)^n`. This elementary calculation concerns random coverage, not map generalization. A shared rule can predict an unobserved region; unrelated local structure cannot be inferred merely because the rest of the corpus was sampled. Many individually rare regions can carry substantial combined mass.

A flat 2M→4M curve can therefore coexist with several different situations: a well-learned coarse function, a fixed-capacity approximation floor, an output-geometry limit, an unchanged narrow target/sampler, underoptimization, or improvements confined to rare regions that the chosen average barely measures. None follows from the curve alone. Growing the reference population can increase map competition and tighten the approximation accuracy needed to preserve ranks under the conditions in [density-and-capacity.md](density-and-capacity.md). An exactly known map can also lose recovery through projection-induced competition. An exact isometric low-dimensional representation has no such distortion merely because more references are added.

The 48-hour architecture program should identify a small number of mechanisms and their operating ranges. It cannot establish a general sample-complexity law for a 100M corpus from one support draw and one model size. Its successful outcome is a defensible next capacity experiment, with the approximation, information, optimization, routing and display questions separated.
