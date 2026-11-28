# P1 round 2 primary-source reading record

Read independently for the second mechanism on2026-10-30. These four method papers materially extend the round-1 bibliography; the first two official implementations were inspected read-only. No repository was cloned or executed, no package installed, and no corpus or checkpoint was loaded. All proposed basemap transfers below remain hypotheses. Equations, controls and failure constructions in the accompanying math document are our derivations, not claims that these papers studied this basemap task.

## 1. Adaptive Neural Trees: transformers along conditional paths

**Ryutaro Tanno, Kai Arulkumaran, Daniel C. Alexander, Antonio Criminisi, Aditya V. Nori. “Adaptive Neural Trees.” ICML2019, PMLR97:6166–6175.** [Proceedings paper and PDF](https://proceedings.mlr.press/v97/tanno19a/tanno19a.pdf); [official implementation](https://github.com/rtanno21609/AdaptiveNeuralTrees).

Inspected method§3.1–3.2, equation1, and training§4.1–4.3. Nodes route transformed inputs, edges transform representations, and leaves predict. Their probabilistic path weights form a mixture; greedy single-path evaluation is a separate inference choice. Growth compares splitting, deepening and keeping a node, followed by refinement. The reported setting is supervised prediction. It does not certify source-neighbor eligibility or global chart compatibility.

**Transfer used:** nonlinear edge composition and shared prefixes. **Transfer rejected:** calling a soft mixture trained over many paths automatically equivalent to a hard served path. Our initial routes are fixed and hard throughout, and prefix outputs are named views rather than incompatible coordinate predictions averaged together. No architecture-search sweep is budgeted.

**Code audit, separate source:** [models.py](https://raw.githubusercontent.com/rtanno21609/AdaptiveNeuralTrees/master/models.py). Inspected `Tree`, depth-first/breadth-first traversal and routing-output handling. The visible traversal loops evaluate allocated tree structure; setting a hard routing output does not by itself establish a one-path FLOP implementation. We therefore specify selected-node dispatch and require a future measured kernel/parity pilot. This is a caution about reproducing the paper's intended computation, not a claim that the research code is invalid for its training purpose. The URL is a moving branch; a future implementation must pin a commit, and no runtime result is inferred from this source inspection.

## 2. Fast Feedforward Networks: active work is not resident capacity

**Peter Belcak and Roger Wattenhofer. “Fast Feedforward Networks.” arXiv:2308.14711, v2.** [Versioned HTML](https://arxiv.org/html/2308.14711v2); [PDF](https://arxiv.org/pdf/2308.14711); [official implementation](https://github.com/pbelcak/fastfeedforward).

Inspected the construction, Algorithm1, training/inference distinction and fragmentation experiments. Internal binary decisions select a leaf feedforward block. Training mixtures can touch the whole tree; hard inference follows one path. The method separates large resident capacity from small active work. Greater depth also reduces examples per region and, at fixed total width, the width available to each leaf. The entropy term is a hardening device, not a guarantee of balanced hard assignments.

**Transfer used:** separate resident/active counts and audit fragmentation. **Transfer rejected:** importing a layer's reported speedup as complete basemap insertion latency. Our inherited root and data movement remain charged. Its leaf-only computation is not our composed-prefix mechanism.

**Code audit, separate source:** [fff.py](https://raw.githubusercontent.com/pbelcak/fastfeedforward/main/fastfeedforward/fff.py). Inspected `training_forward` and `eval_forward`: the former builds mixtures and leaf outputs, whereas the latter follows selected nodes and gathers leaf parameters. A hard-training flag is not sufficient to assume sparse training cost. The scalar/path loop also motivates measuring actual dispatch rather than quoting asymptotic dense operations. We did not reuse code or claim byte-for-byte training/evaluation parity. A future runner must pin a commit and test its chosen implementation directly.

## 3. Geometric multiresolution analysis: a strong additive comparator

**William K. Allard, Guangliang Chen, Mauro Maggioni. “Multi-Scale Geometric Methods for Data Sets II: Geometric Multi-Resolution Analysis.” Applied and Computational Harmonic Analysis32(3),435–462,2012; arXiv:1105.4924.** [Primary manuscript](https://arxiv.org/pdf/1105.4924).

Inspected§2's nested cells, local covariance/PCA affine approximations and difference operators;§2.4's regularity assumptions;§2.5's spectral error accounting; and§3's implementation discussion. Its guarantees concern ambient reconstruction under geometric regularity and appropriate partitions. The implementation discussion distinguishes convenient partitions from constructions satisfying the stated geometric conditions. A tree alone does not supply those conditions.

**Transfer used:** coarse approximation plus shared multiscale detail is a credible mechanism even without nonlinear composition; this motivates Hadd as an indispensable control. **Transfer rejected:** equating small local reconstruction error with useful source-top15 ranks after projection to3D, assuming the source data lie on a smooth3D manifold, or treating our axis-median tree as a qualified GMRA construction. No GMRA error rate is claimed for the proposal.

## 4. Deep approximation theory: target composition is an assumption

**Hrushikesh Mhaskar, Qianli Liao, Tomaso Poggio. “When and Why Are Deep Networks Better than Shallow Ones?” AAAI2017.** [Primary proceedings PDF](https://cdn.aaai.org/ojs/10913/10913-13-14441-1-2-20201228.pdf).

Inspected definitions of the smoothness/compositional classes, Theorems1–2 and their remarks. The favorable deep approximation bound is for target functions composed of low-dimensional constituents with the network matching that structure; regularity and constants matter. It is not a universal theorem that any deeper binary tree is efficient.

**Transfer used:** a reason to state what composition the architecture assumes and to distinguish that from data partitioning. **Transfer rejected:** applying the low-arity rate to our128-input edge functions, to arbitrary source embeddings, or to the nonconvex map-training trajectory. A useful empirical compositional prior remains possible even when those theorem assumptions cannot be established.

## Shared task evidence and contracts

Read the complete [round2 brief](../../round2-brief.md), [comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md), [capacity theory](../../capacity-theory.md), and [04:06 evidence update](../../evidence/context-update-0406.md), alongside P1's own frozen round1 revision and review. These local records establish the task/measurement constraints and current population-bound evidence; they are not external proofs of this proposal. No other researcher's unpublished round2 draft or developing review was consulted.

The relevant inherited lessons are explicit in the proposal: source coverage and geometry have separate denominators; complete input/state/producer provenance matters; raw cross-frame displacement is invalid without a common display frame; a local head cannot fix excluded source neighbors; and more internal dimensions do not prove better displayed geometry. The new3D parent is a matched common control across this screen, not an uncharged candidate advantage over a2D comparator.

## What the literature does not settle

- Whether a composed prefix head beats an additive prefix model or dense conditioned head on the exact same local source objective.
- Whether a learned split improves hard unseen coverage at matched actual window payload, rather than just reducing its soft edge loss.
- Whether source-space nested windows correspond to an intuitive spatial zoom on the root display.
- Whether a97k-parameter sparse head saves meaningful complete placement time when a3.55M-parameter root is still evaluated.
- Whether training exposure, router geometry or the3D packing limit dominates the remaining failures at much denser references.

These are the empirical reasons for the bounded three-arm discriminator, strict hard-routing and exposure qualification, and the conditional follow-up. They are not gaps filled by citing a successful model from another task.
