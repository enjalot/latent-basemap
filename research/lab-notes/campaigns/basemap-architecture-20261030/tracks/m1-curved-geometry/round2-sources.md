# M1 round-2 primary-source reading record

Read October 30, 2026, before the second proposal was frozen. These five primary papers are materially beyond the round-one constant-curvature bibliography. Full method sections/equations listed below were read; the record distinguishes source claims from this proposal's transfer. Papers and official code were read as text, not imported or executed. No claim depends on a web search summary. Mutable official implementation links are reading references, not pinned production dependencies.

## 1. Smooth local metrics and actual geodesics

Søren Hauberg, Oren Freifeld and Michael J. Black. **A Geometric Take on Metric Learning.** NeurIPS 2012. [Official paper](https://papers.neurips.cc/paper/4539-a-geometric-take-on-metric-learning.pdf).

Read sections 1–3.1, equations 2–8 and Lemma 1. Equation 6 smooths local SPD tensors as \(M(x)=\sum_rw_r(x)M_r\); equations 4–5 define path length and the shortest-path problem. The paper explicitly distinguishes local/straight-line distance approximations from Riemannian distance, and develops geodesic, exponential and logarithmic computations. Demonstrations concern learned metrics and body-shape analysis, not persistent high-dimensional basemaps.

**Use here:** a learned SPD field can define a legitimate Riemannian geometry; obtaining its distance requires a path problem. **Boundary:** our three-node straight energy is deliberately a different object. We derive its triangle failure and do not import geodesic guarantees. The full Christoffel/Euler–Lagrange expression in the math note is derived directly; no compressed source equation is transplanted without its assumptions.

## 2. Pullback geometry and the cost of its derivatives

Georgios Arvanitidis, Lars Kai Hansen and Søren Hauberg. **Latent Space Oddity: On the Curvature of Deep Generative Models.** ICLR 2018; inspected arXiv v3, December 13, 2021. [Primary paper](https://arxiv.org/pdf/1710.11379).

Read section 3, equations 2 and 4–8; section 4/Theorem 1, equations 9–10; section 4.1; and the geodesic derivation in Appendix A. The deterministic construction uses \(J_f^\top J_f\). For the stated stochastic generator, Theorem 1 gives expected metric \(J_\mu^\top J_\mu+J_\sigma^\top J_\sigma\). The practical route solves a geodesic boundary-value problem and addresses generator uncertainty away from observed codes.

**Use here:** compare a tensor field with the pullback of an actual coordinate map; count derivative/solver work if claiming intrinsic paths. **Boundary:** positive definiteness additionally needs full tangent rank, not differentiability alone. Their generative ambient space is not our source-neighbor truth. A learned pair-supervised tensor inherits neither the decoder's physical units nor its uncertainty interpretation. Our3D decoder's rank cannot realize an SPD metric on a full 32D domain.

## 3. Predicted Jacobians require a compatibility operation

Noam Aigerman, Kunal Gupta, Vladimir G. Kim, Siddhartha Chaudhuri, Jun Saito and Thibault Groueix. **Neural Jacobian Fields: Learning Intrinsic Mappings of Arbitrary Meshes.** ACMTransactions on Graphics 41(4), article 109, 2022. [Primary paper](https://arxiv.org/pdf/2205.02904), [DOI](https://doi.org/10.1145/3528223.3530141).

Read sections 3.1–3.2, equations 1–4 and the differentiable-solver discussion. A network predicts 3×3 matrices at triangle centroids conditioned on a global shape code; restriction produces tangent pseudo-Jacobians. Equation 3 fits an actual vertex map by area-weighted least-squares gradient error. Equation 4 implements the resulting mesh Poisson system, with its translation ambiguity fixed.

**Use here:** predicts a matrix field and constructs coordinates as separate operations. **Boundary:** the Poisson solve depends on the entire source mesh and is not a pointwise insertion function on arbitrary embeddings. Our fixed-path feature is a different compatibility choice and has no equivalent least-squares projection guarantee. We do not import a mesh or solve a population graph in this proposal.

**Official implementation inspected:** [source_njf/PoissonSystem.py](https://raw.githubusercontent.com/ThibaultGROUEIX/NeuralJacobianFields/main/source_njf/PoissonSystem.py), in the [authors' repository](https://github.com/ThibaultGROUEIX/NeuralJacobianFields). Read mesh-gradient/area/Laplacian assembly, constrained system construction, solve and backward paths. The code builds mesh-specific sparse operators; the solver fixes translation and centers output vertices. Its custom linear-solve backward uses another solve. This confirms dependence on source-mesh state despite pointwise matrix predictions. The code was only read; its Torch/device paths were not executed. No production version or throughput is claimed from this inspection.

## 4. Orientation is a gauge choice, not an extra distance

Pim de Haan, Maurice Weiler, Taco Cohen and Max Welling. **Gauge Equivariant Mesh CNNs: Anisotropic Convolutions on Geometric Graphs.** ICLR 2021; inspected arXiv v3, November 19, 2021. [Primary paper](https://arxiv.org/pdf/2003.05425), [official repository](https://github.com/Qualcomm-AI-research/gauge-equivariant-mesh-cnn).

Read section 2/Algorithm 1, sections 3–3.1 and equations 3–4; the parallel-transport construction in Appendix A. Features transform under a representation of local frame rotations. Kernels satisfy \(K(\theta-g)=\rho_{\rm out}(-g)K(\theta)\rho_{\rm in}(g)\), and neighboring orientation-sensitive features require transport between frames.

**Use here:** distinguish a metric from a choice of its square-root frame. **Boundary:** that paper has mesh tangent planes, connections and equivariant feature representations. Our latent coordinates supply none of those geometric structures. Choosing the SPD square root removes one frame ambiguity in a fixed latent basis; it does not make the network gauge equivariant or the segment integral parallel transport. The flat rotating-coframe collapse in the math note is our own counterexample. Repository README was inspected for provenance; no implementation-equivalence claim is made.

## 5. Surrogates can be cheaper without being exact geometry

Georgios Arvanitidis, Bogdan Georgiev and Bernhard Schölkopf. **A Prior-Based Approximate Latent Riemannian Metric.** AISTATS 2022, PMLR 151. [Official paper](https://proceedings.mlr.press/v151/arvanitidis22a/arvanitidis22a.pdf), [proceedings entry](https://proceedings.mlr.press/v151/arvanitidis22a.html).

Read section 2's pullback/geodesic setup, section 3's learned prior, section 4.1/equation 6 and the assumptions around section 4.2's approximation analysis. The proposed conformal metric is
\[
M_\psi(z)=(\alpha\nu_\psi(z)+\beta)^{-2/d}I.
\]
Its volume element is inversely related to learned prior density; the motivation includes the cost and instability of generator-Jacobian geometry.

**Use here:** computationally tractable surrogates deserve separate empirical evaluation and explicit interpretation. **Boundary:** a conformal density-derived tensor is isotropic, while our pair-trained field is directional. A prior approximation does not certify source-neighbor retention, nor does it make straight segments shortest paths. This proposal introduces no density model or generative reconstruction target. We do not claim the approximation propositions apply to the new supervised field.

## Campaign evidence and independent contributions

Read the [second-round assignment](../../round2-brief.md), [comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md), [04:06 update](../../evidence/context-update-0406.md), and our own frozen [first-round revision](round1-revised.md). Current native3D cohort improvements motivate the benchmark and are not literature claims. Exact inherited producer/sampler details remain linked to their frozen specification.

The bounded rational coframe, finite three-node route/feature pairing, matched 18,752-parameter coordinate control, curl correction, local injectivity condition, score Lipschitz bound and analytic fold example are derivations for this proposal. They are not attributed as results of the papers above. The small [CPU fixture](round2_checks.py) provides reproducible arithmetic evidence for selected equations only. Its [JSON receipt](round2-checks-results.json) does not establish native precision parity, model training, corpus quality or useful manifold structure.
