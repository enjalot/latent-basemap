# P1 round 3: checked primary-source ledger

Checked 2026-10-30. The proposal's scalar-gradient, coupling bound, sampler expectation, cost arithmetic and crossing-lines counterexample are our derivations, not reported basemap results from these papers. Primary PDFs were read at the sections identified below. No paper's empirical result is transferred to OpenAlex. The campaign [literature map](../../literature-map.md) and repository research index were checked; no canonical KB note is added by this submission, and the existing Adaptive Neural Trees note is not duplicated.

## S1. Mixtures of Probabilistic Principal Component Analysers

**Michael E. Tipping and Christopher M. Bishop. 1999. Neural Computation 11(2):443–482.** [Author's primary PDF](https://www.miketipping.com/papers/met-mppca.pdf). This is the author's June 26, 2006 retypeset version of the 1999 article, not a 2006 method.

**Checked:** introduction; §§3–4, equations 19–24; §5.2 and Figure 3; Appendix C. The paper derives a Gaussian latent-variable PCA mixture with posterior responsibilities and responsibility-weighted covariance updates. Its likelihood includes within-subspace distance and noise terms; reconstruction-only assignment is different. Figure 3 illustrates nonlocal regions from reconstruction-based clustering. We borrow weighted local subspaces as an interpretable capacity probe, not its likelihood or convergence guarantee. Our neural responsibilities are trained with external graph/contrastive objectives, so calling this loop MPPCA or EM would be inaccurate. The most consequential transfer limit is that low reconstruction error alone does not identify local source windows.

## S2. Spectral Clustering with Graph Neural Networks for Graph Pooling

**Filippo Maria Bianchi, Daniele Grattarola and Cesare Alippi. 2020. ICML, PMLR 119:874–883.** [Publisher record](https://proceedings.mlr.press/v119/bianchi20a.html), [primary PDF](https://proceedings.mlr.press/v119/bianchi20a/bianchi20a.pdf).

**Checked:** §§2–4, equations 1 and 5–8; §4.1. MinCutPool learns soft node assignments from graph message-passing features, using a normalized trace-ratio cut loss and an orthogonality regularizer, optionally jointly with a task loss. The paper discusses uniform and single-cluster degeneracies and permits soft-constraint violations when trading against the task. Our loss is instead fixed-edge expected disagreement with independent point-balance estimation. Our deployed router is pointwise and receives no arrival graph. This paper supports the idea of task-informed soft partitions, not hard coverage guarantees, equivalence of the objectives, or a justification for excluding inconvenient source edges during training.

## S3. SpectralNet: Spectral Clustering using Deep Neural Networks

**Uri Shaham, Kelly Stanton, Henry Li, Boaz Nadler, Ronen Basri and Yuval Kluger. 2018. ICLR.** [Conference primary PDF](https://openreview.net/pdf?id=HJ_aoCyRZ), [arXiv primary version](https://arxiv.org/pdf/1801.01587).

**Checked:** §3.1 equations 1–4; §3.3 Algorithm 1 and out-of-sample rule. SpectralNet learns a feedforward spectral embedding using alternating orthogonalization and gradient batches. Its final orthogonalizing layer is frozen at deployment; k-means centroids then supply unseen-point assignments. The paper also learns affinities with a Siamese network. This is a concrete precedent for learning a reusable internal geometry rather than recomputing a layout on each arrival batch. Our code/tree has neither its orthogonality constraint nor its spectral-eigenspace claim, and our persistent tree replaces nearest-centroid assignment. The source-pair information remains additional training information even when no graph is needed at serving.

## S4. Representation Learning with Contrastive Predictive Coding

**Aaron van den Oord, Yazhe Li and Oriol Vinyals. 2018. arXiv:1807.03748; version 2, January 2019.** [Primary PDF](https://arxiv.org/pdf/1807.03748), [version/provenance record](https://arxiv.org/abs/1807.03748). This is cited as an arXiv paper, not assigned an unverified conference venue.

**Checked:** §§2.2–2.3, equations 2–5 and the subsequent information bound. The categorical contrastive loss discriminates one conditional positive against marginal negatives using positive scores. We reuse only the log-softmax form. Our positives are fixed weighted source edges and our negatives are anchor-specific complements excluding source positives/families. Therefore the paper's marginal-negative density-ratio and mutual-information statements are not asserted for our sampler. The exact finite sampling objective is written independently in the proposal.

## S5. Existing conditional-computation source, retained rather than reintroduced

**Ryutaro Tanno, Kai Arulkumaran, Daniel C. Alexander, Antonio Criminisi and Aditya Nori. 2019. Adaptive Neural Trees. ICML, PMLR 97:6166–6175.** [Primary publisher record](https://proceedings.mlr.press/v97/tanno19a.html), [primary PDF](https://proceedings.mlr.press/v97/tanno19a/tanno19a.pdf).

The previously checked [literature capsule](literature-capsule.md) and [round-two source ledger](round2-sources.md) remain the detailed source records. This round does not borrow tree-growth rules or empirical speed claims from ANT. It uses a fixed topology and source-frame scalar probe feedback; the additive head is held identical across its two arms. R2's composition question and R3's geometry-feedback question remain distinct.

## Shared context and non-paper evidence

- [Round-three brief](../../round3-brief.md), [comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md) and [capacity theory](../../capacity-theory.md): frame, role, denominator, capacity and allocation requirements.
- [05:42 evidence update](../../evidence/context-update-0542.md): current campaign findings; neither that update nor our reading of it authorizes source/corpus/model work.
- [R1 revised proposal](round1-revised.md) and [clarification](round1-clarification.md): learned32 versus PCA32 concerns learned features; the 1.25h matched learned2 contrast is a selected deeper primary question, not an incidental diagnostic.
- [R2 revised proposal](round2-revised.md), [response](round2-response.md) and [expanded exact fixture](round2-revision-checks.py): fixed-window conditional-capacity question, required compiled Hadd serving costs, source-positive/negative measures and explicit empty-draw semantics.

No other developing round-three proposal or review was read. No empirical assertion about this new model appears in the source ledger; every predicted transfer remains a falsifiable hypothesis.
