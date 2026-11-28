# M1 round 3 primary-source ledger

Read October30, 2026. These sources support the explicit coordinate architecture and delimit its claims. No paper reports the basemap experiment proposed here. Papers and official code were read as text; no imported package, dataset, model, accelerator or runtime was used. Existing `research/markdowns` was searched for the new residual-flow papers before drafting; no canonical entry for them was found. This track does not modify the shared index.

## Contractive residual blocks

Jens Behrmann, Will Grathwohl, Ricky T. Q. Chen, David Duvenaud and Joern-Henrik Jacobsen. **Invertible Residual Networks.** ICML 2019, PMLR 97:573–582. [Proceedings](https://proceedings.mlr.press/v97/behrmann19a.html), [paper](https://proceedings.mlr.press/v97/behrmann19a/behrmann19a.pdf).

Read section 2, Theorem1, Algorithm1, Lemma2 and section 2.1. A residual block I+g is invertible when Lip(g)<1; fixed-point inversion and forward/inverse Lipschitz bounds are explicit. Section2.1 also states that finite power iteration underestimates the spectral norm and therefore does not itself guarantee the requested constraint. Our two-block dimensions, conservative Gram normalization, .25 coefficient and pair supervision are separate design choices. Image classification and density results do not establish neighbor preservation.

The [authors' `conv_iResNet.py`](https://raw.githubusercontent.com/jhjacobsen/invertible-resnet/master/models/conv_iResNet.py), especially `conv_iresnet_block.forward`, `.inverse` and `._wrapper_spectral_norm`, was inspected: residual addition, fixed-count inversion and spectral-normalization wrappers are explicit; log-determinant calculation can be skipped. Our program neither executes this code nor adopts its convolutional, ActNorm, splitting or density machinery. The mutable URL is a reading reference, not a pinned production dependency.

## Conditioning is not numerical invertibility

Jens Behrmann, Paul Vicol, Kuan-Chieh Wang, Roger Grosse and Joern-Henrik Jacobsen. **Understanding and Mitigating Exploding Inverses in Invertible Neural Networks.** AISTATS 2021, PMLR 130:1792–1800. [Proceedings](https://proceedings.mlr.press/v130/behrmann21a.html), [paper](https://proceedings.mlr.press/v130/behrmann21a/behrmann21a.pdf).

Read sections 2–3.2, Definition1, Theorem2 and the error-propagation inequality preceding section 3. A forward perturbation is amplified by the inverse Lipschitz constant, with additional inverse-evaluation error. The coupling-block analysis assumes the stated smooth Lipschitz constituent functions; it distinguishes global additive bounds from input-dependent affine behavior. Experiments show that algebraic invertibility can fail numerically. We use this to require native tests and avoid treating a bounded diagonal scale as a bound on full conditioner shear. Our stronger global residual constraint remains a real-function guarantee, not a floating-point bijection certificate. We use no paper accuracy/throughput numbers as forecasts.

## What residual-flow likelihood machinery is unnecessary here

Ricky T. Q. Chen, Jens Behrmann, David Duvenaud and Joern-Henrik Jacobsen. **Residual Flows for Invertible Generative Modeling.** NeurIPS 2019. [Primary paper](https://papers.neurips.cc/paper/9183-residual-flows-for-invertible-generative-modeling.pdf), [authors' repository](https://github.com/rtqichen/residual-flows).

Read sections 2–3.3, equations 3 and 8–10, and Theorem2. The paper addresses biased truncated log-density estimation using randomized truncation and a separate gradient series. Its activation discussion concerns derivatives needed when a likelihood objective depends on a Jacobian: second-derivative saturation differs from ordinary tanh first-derivative saturation. We do not transplant its likelihood or memory claims. The proposed pair loss evaluates explicit endpoints and uses ordinary first-order parameter backpropagation; it needs neither log determinants nor their stochastic estimators. Smooth tanh is selected for a simple bounded residual, with saturation left as a measured optimization limitation.

## The flow architecture read from frozen M2

Laurent Dinh, Jascha Sohl-Dickstein and Samy Bengio. **Density Estimation Using Real NVP.** ICLR 2017. [Primary paper](https://arxiv.org/pdf/1605.08803).

Read sections 3.2–3.5, equations 4–12. Affine coupling leaves one block unchanged and applies an input-conditioned scale/translation to the other; its triangular Jacobian enables an explicit inverse and determinant. Alternating partitions increase expressivity. These identities explain the frozen M2 architecture, but do not control the full Jacobian's shear merely by clipping the scale output. We choose residual contraction to obtain an explicit global condition bound and avoid spending on a second flow family. Neither paper nor M2 claims that projecting an invertible high-dimensional map to 3D remains injective or preserves source neighbors.

## A square pullback differs from a generative surface

Georgios Arvanitidis, Lars Kai Hansen and Søren Hauberg. **Latent Space Oddity: On the Curvature of Deep Generative Models.** ICLR 2018; inspected arXiv v3, December13, 2021. [Primary paper](https://arxiv.org/pdf/1710.11379).

Re-read section 3, equations 4–8 and section 4/Theorem1. A decoder induces curve length through its Jacobian and a pullback tensor JᵀJ, with full tangent rank needed for positive definiteness. Its stated stochastic generator yields the expected metric JμᵀJμ+JσᵀJσ. Our square global diffeomorphism is a narrower construction: its ambient pullback is globally Euclidean and flat. The paper's non-square generative geometry and uncertainty treatment do not transfer automatically. Exact chord distance in our coordinates follows from our onto-map proof; it is not asserted for the paper's general surface or for paths confined to a data subset.

## Internal evidence and independent derivations

Read the [third-round assignment](../../round3-brief.md), [comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md), [04:06 evidence update](../../evidence/context-update-0406.md), own frozen rounds 1–2, and the authorized frozen M2 [round-one revision](../m2-transport-flow/round1-revised.md), [math](../m2-transport-flow/math.md), [sources](../m2-transport-flow/sources.md) and [closure](../../reviews/m2-transport-flow/round1-closure.md). No developing third-round peer draft or review was read.

M2 makes retained 4M encoder information and two body passes explicit, compares its projected flow to an equal-input residual head, and identifies projection, scale/shear and zero-output initialization limits. Our fresh common E32 producer is a different information contract and cannot be compared by absolute quality alone. We reuse its accounting lessons, not its weights or empirical results.

Our contributions are the 32D/two-block card; Gram normalization and its cost; explicit frame/log-coordinate reduction; unchanged-producer and matched free-residual controls; exact-family neighbor reversal; the separation of ambient geometry from a data-subset intrinsic metric; and scoped routing/local-display gates. The [CPU receipt](round3-checks-results.json) establishes only the finite reference checks described in [round3-math.md](round3-math.md). No new basemap quality result is claimed.
