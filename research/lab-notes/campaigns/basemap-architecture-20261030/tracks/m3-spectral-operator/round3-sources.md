# M3 round 3 — primary-source and assumption ledger

Read October30,2026. This ledger supports [the proposal](round3-proposal.md) and separates source results from our new finite-memory construction. No paper's graph benchmark is a basemap result. No paper implementation or checkpoint was run.

The existing [literature index](../../../../README.md) and campaign [literature map](../../literature-map.md) were checked before proposing notes. They already contain **0035 Diffusion Maps**, **0292 Diffusion Wavelets** and **0302 Monotone equilibrium networks**. This submission adds a claim-level track ledger, not duplicate canonical notes. The previous [monDEQ capsule](literature-capsule.md) remains unchanged. GraphiT is a new relevant reading here; no canonical knowledge-base edit is requested by this artifact.

## 1. GRAND: Graph Neural Diffusion

**Benjamin P. Chamberlain, James Rowbottom, Maria Gorinova, Stefan Webb, Emanuele Rossi, Michael M. Bronstein. 2021. Proceedings of the 38th International Conference on Machine Learning, PMLR139.** [Primary paper](https://proceedings.mlr.press/v139/chamberlain21a/chamberlain21a.pdf), §§3.1–3.3, equations(1)–(8), and§4.

**Verified source claim.** GRAND treats graph networks as discretized diffusion. Its nonlinear node-state equation uses attention-dependent diffusivity; it distinguishes constant, state-dependent and rewired variants. For the normalized nonnegative setting, the paper derives a maximum/minimum principle and discusses explicit versus implicit integration. The explicit Euler update is a weighted state mixture under its step-size condition; implicit discretization changes the numerical computation. These claims concern the stated graph dynamics, not arbitrary neural layers.

**Our transfer and limit.** Borrow conservative flux and explicit numerical accounting. Our graph nodes are64 fixed source-memory anchors inside one point's forward, not an observed population graph. We add a fidelity term and monotone pseudo-Huber flux, freeze query gates during each six-step unroll, and derive our own global Hessian/step bounds. GRAND's reported graph results, rewiring advantages and continuous-time well-posedness do not establish source-neighbor quality or finite-step deployment identity here.

## 2. GraphiT: Encoding Graph Structure in Transformers

**Grégoire Mialon, Dexiong Chen, Margot Selosse, Julien Mairal. 2021. arXiv preprint2106.05667v1.** [Primary paper](https://arxiv.org/pdf/2106.05667), §§3–4, equations(1)–(6). The authors' [publication list](https://dexiong.me/publications/) identifies this as a preprint; no conference venue is invented.

**Verified source claim.** GraphiT combines node features with graph-structure encodings. Its equation(5) multiplies exponentiated content attention by a nonnegative graph kernel and row-normalizes the result. Equation(2) defines a diffusion kernel exp(−βL); equation(3) gives a finite random-walk kernel. It also considers local substructure features. The paper explicitly discusses difficulties transferring absolute Laplacian-eigenvector coordinates across graphs.

**Our transfer and limit.** Giving A2 log-g bias is equivalent, for coefficient one, to multiplying ordinary exponential attention by g before normalization. The learned β permits other uses, including ignoring the bias. Our clamped affinity/gate matrix with zero diagonal is not asserted to be GraphiT's positive-definite diffusion kernel; self-bias is defined separately. No Laplacian coordinates, enumerated paths or source graph dataset are imported. The paper motivates a graph-informed attention control, not a claim that this particular two-block control exhausts transformers.

## 3. Do Transformers Really Perform Bad for Graph Representation?

**Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He, Yanming Shen, Tie-Yan Liu. 2021. Advances in Neural Information Processing Systems34.** [Primary paper](https://papers.nips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf),§3.1, especially equation(6).

**Verified source claim.** Graphormer supplies centrality, spatial and edge encodings to a transformer. Its spatial encoding adds a learned scalar indexed by a graph relation, demonstrated with shortest-path distance, to query-key attention logits. This permits all-node attention to use structural information. Its expressivity arguments and graph prediction results depend on the specified encodings and model classes.

**Our transfer and limit.** Attention should not be denied the relationships used by diffusion. We supply the same conditional g as a logit bias. We do not compute shortest paths, add a source-population graph or import the paper's graph-expressivity result. Our fixed small memory and pointwise basemap task differ materially. Attention's extra directed mixing, trainable graph-bias coefficients and active arithmetic remain explicit control advantages.

## 4. Diffusion maps

**Ronald R. Coifman, Stéphane Lafon. 2006. Applied and Computational Harmonic Analysis21(1),5–30. DOI10.1016/j.acha.2006.04.006.** [Primary paper](https://www.math.ucdavis.edu/~strohmer/courses/270/diffusion_maps.pdf), §§2.1–2.4,3.1–3.4 and AppendixB.

**Verified source claim.** The paper builds Markov operators from nonnegative symmetric kernels and relates their spectral coordinates to diffusion distance. Propagation time changes represented scale. Its α-normalization distinguishes density-dependent operators from the α=1 manifold heat-kernel limit, under the paper's smooth-manifold, sampling/kernel and limiting assumptions. Those are not properties of every finite affinity matrix.

**Our transfer and limit.** The source kernel is a declared geometry prior, with normalization and finite scale exposed. Our64 farthest-first anchors, median bandwidth, kernel floor and maximum-degree normalization do not satisfy a claimed continuum convergence scheme or density correction. We compute no spectrum, eigenbasis, Nyström extension or diffusion-distance target. Equal spectra under relation permutation do not preserve anchor alignment. The existing0035 note already covers the original method; this proposal does not duplicate it.

## Own claims and frozen campaign dependencies

The energy Hessian bound, simplex/range invariance, conditional-input bound, exact finite VJP, linear-folding identity, nonlinear64-slot witness, permutation intervention and arbitrarily-close-ineligible-neighbor construction are **our derivations** in [round3-math.md](round3-math.md). The tiny scalar receipt tests particular formulas, not paper theorems, source distributions or full-network quality.

The interpretation also uses the frozen P2 [round-two revised mechanism](../p2-anchor-attention/round2-revised.md) and [closure](../../reviews/p2-anchor-attention/round2-closure.md), P3 [round-two proposal](../p3-unrolled-placement/round2-proposal.md), [revision](../p3-unrolled-placement/round2-revised.md) and [closure](../../reviews/p3-unrolled-placement/round2-closure.md), the [navigation contract](../../navigation-contract.md), [comparison contract](../../comparison-contract.md), and [04:06 evidence update](../../evidence/context-update-0406.md). These are campaign specifications/evidence, not primary research papers. No developing third-round peer or review was read.

The [round-two scientific recipe](round2-training-recipe.json), hash`5a78760d14606bf5607fb3ea6292ba5a7aa4b586951f503a0f6654adf91fd795`, binds inherited source metadata and training semantics. Referenced arrays were not rehashed or loaded. This proposal declares a new bounded memory producer and explicit model/exposure overrides; it does not imply an executable adapter or current runtime qualification.
