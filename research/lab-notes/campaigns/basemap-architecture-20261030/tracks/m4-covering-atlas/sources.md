# M4 primary-source ledger, round 1

Read on 2026-10-30. This is an independent research submission. These are architectural precedents and mathematical cautions, not evidence of unseen MONET/OpenAlex basemap quality. Equation and section references refer to the linked versions. No paper's topological assumptions are asserted for either corpus.

## 1. Chart autoencoders

Stefan Schonsheck, Jie Chen and Rongjie Lai. **Chart Auto-Encoders for Manifold Structured Data**. [Primary preprint](https://arxiv.org/pdf/1912.10094).

**Read:** §2 model, §3 Theorems 1–2, Appendix A proof of Theorem 1 and constructive approximation argument. The architecture combines local encoders/decoders and chart selection. The approximation result assumes a compact manifold, regularity and sufficiently dense sampling; existence of a construction is not a claim about optimizer recovery or neighbor recall.

**Adaptation:** keep discrete chart identity in the address instead of averaging chart coordinates. **Caution:** the proof's argument for encoder injectivity from reconstruction error below reach is not justified by the stated pairwise-distance argument. Our explicit circle-fold counterexample in `math.md` rejects that inference; it does not claim to refute every conclusion about the topology of the encoder's image. Reconstruction alone is not a non-folding certificate. No global/homeomorphic guarantee is imported.

## 2. Gauge equivariance with known geometry

Taco S. Cohen, Maurice Weiler, Berkay Kicanaoglu and Max Welling. **Gauge Equivariant Convolutional Networks and the Icosahedral CNN**. ICML 2019. [Official proceedings PDF](https://proceedings.mlr.press/v97/cohen19d/cohen19d.pdf).

**Read:** §§2.1–2.3, frame changes, parallel transport and the kernel transformation constraint; Figure 2's path dependence. The work constructs equivariant operations on a supplied manifold and frame system. It does not infer a trustworthy atlas from arbitrary high-dimensional embeddings.

**Adaptation:** when chart gauges change, conjugate transition maps and transform vector features consistently. The minimal proposal uses scalar pointwise heads and explicit transitions; it is not a gauge-equivariant CNN. **Limit:** tangent transport between different base points can have curvature holonomy. That is distinct from a coordinate transition between two representations of the same point, whose warranted cocycle must agree. Penalizing all graph-cycle products as identity would conflate these objects.

## 3. Vector diffusion maps

Amit Singer and Hau-Tieng Wu. **Vector Diffusion Maps and the Connection Laplacian**. Communications on Pure and Applied Mathematics, 2012. [Primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC3886882/); [author PDF](https://web.math.princeton.edu/~amits/publications/VDMrevision_final.pdf).

**Read:** §2, especially Eq. 2.5's orthogonal alignment; §3's block operator; Theorem 5.3 and Appendix B's local asymptotics. Local PCA frames and orthogonal alignments build a matrix-valued diffusion operator related, under manifold/sampling assumptions, to a connection Laplacian.

**Adaptation:** training-only frame diagnostics can reveal incompatible local orientation and unsupported overlaps. **Limit:** the spectral embedding depends on the dataset and is not our pointwise insertion API. Orthogonal alignment of tangent frames is not an invertible coordinate chart map, and orthogonal operators do not by themselves provide good 2D source-neighbor recall. We propose no corpus-wide eigensolve in the 48-hour program.

## 4. A counterweight: topological obstruction

Joshua Batson, C. Grace Haaf, Yonatan Kahn and Daniel A. Roberts. **Topological Obstructions to Autoencoding**. [Primary full text, version 2](https://arxiv.org/html/2102.08380v2).

**Read:** §4's circle examples, §8's latent-dimension discussion and Appendix C. Continuous low-dimensional encoders/decoders can force reconstruction defects; sampling and optimization affect their location. The work concerns autoencoding and anomaly detection.

**Adaptation:** motivate retaining a discrete local address when a single continuous chart is poorly suited to the source. **Limit:** this is not a lower bound on B15/B250 recall of a finite corpus. Neither a finite point cloud's apparent topology nor a successful synthetic circle example establishes a need for multiple charts on MONET/OpenAlex. A 4D open region still cannot become a 2D/3D manifold through a finite open cover. The proposal therefore treats “covering space” as a possible mathematical model, not an asserted data property.

## 5. Generative atlases and overlap dependence

Jakob Stolberg-Larsen and Stefan Sommer. **Atlas Generative Models and Geodesic Interpolation**. [Primary full text](https://arxiv.org/html/2102.00264v2).

**Read:** §3, Definition 1, chart/partition construction; Algorithm 1's cross-chart graph; Appendix A's shared-layer and parameter-matched comparisons. The construction uses a hybrid discrete/continuous latent representation. Its path method connects different chart representations of common data points. It explicitly does not guarantee exact encoder–decoder inverses.

**Adaptation:** preserve the chart label and report cross-chart overlap as a measured resource. **Limit:** a geodesic/path query is not Euclidean ranking in one displayed chart. The reported reconstruction behavior is not monotonically improved by more charts, and limited overlap can make cross-chart paths poor. Our primary ranking never uses graph shortest paths or hidden distances. The paper supports architecture design, not the proposed serving-quality claim.

## 6. Finite local proxies and their limitations

Ryan A. Robinett, Lorenzo Orecchia and Samantha J. Riesenfeld. **Manifold learning and optimization using tangent space proxies**. 2025. [Primary full text](https://arxiv.org/html/2501.12678v1).

**Read:** §3's atlas graph, §5.1's quadratic charts and Eq. 10, Appendix G.2's injectivity conditions. Quadratic local manifold models support optimization without repeated ambient manifold access. Approximate chart transitions need not obey exact composition; local validity requires more than an adjacency graph.

**Adaptation:** a small learned transition or local proxy is plausible at overlap scale. **Limit:** successful examples on constructed geometry do not establish reusable 2D/3D maps of large unseen embedding populations. We avoid decoding an ambient proxy and claiming the result is a true source record. Transition validity is tested on held-out points in actual overlaps and guarded by their declared membership.

## 7. Recent quantitative atlas consistency

Eduardo Paluzo-Hidalgo and Yuichi Ike. **Learning Tangent Bundles and Characteristic Classes with Autoencoder Atlases**. 2026 preprint (arXiv entry February 26; manuscript displays August 24). [Primary full text](https://arxiv.org/html/2602.22873v1).

**Read:** §3.1 Definitions 3.1 and 3.5, Proposition 3.7, Lemma 3.10; §4's C⁰/C¹ errors and Jacobian non-degeneracy; §7's discussion of bounds. With the specified injectivity and exact reconstruction hypotheses, transitions formed by encoder–decoder composition obey inverse/cocycle identities. Approximate conclusions require derivative control and evaluation on the relevant domains, including intermediate points.

**Adaptation:** evaluate both value and Jacobian errors, distinguish disconnected overlap components, and expose the assumptions of decoder-mediated transitions. **Limit:** finite average reconstruction/transition error is not a certificate of orientability, a vector bundle or a characteristic class. The ambitious branch does not claim those properties. Signs from sparse sampled Jacobians are diagnostics, not proof of a topological invariant.

## 8. Very recent variational atlas selection

Arno Coomans, Merlin Nimier-David, Eugene d'Eon and Boris Bonev. **Variational Atlas Autoencoders and Self-Supervised Chart Selection**. October 24, 2026 preprint. [Primary full text, version 1](https://arxiv.org/html/2610.33577v1).

**Read:** §3.1 Eqs. 4 and 7, §3.2 encoding/sampling cost, §3.3 Eqs. 8–9, Appendix C Eq. 18. The model has a discrete chart variable, local continuous codes and encoder-based chart evidence. Portal-based transition constraints match distributions. The authors explicitly distinguish that constraint from pointwise invertibility; a later pointwise roundtrip loss is optional.

**Adaptation:** the ambitious model can return multiple discrete/continuous hypotheses without averaging their coordinates. **Limit:** chart selection in the paper evaluates all chart encoders; cheap single-decoder sampling does not imply cheap insertion. Generative image quality is not source-neighbor basemap quality. The minimal model uses a fixed router and analytically invertible small transitions to isolate the mechanism before adding learned selection. The source is six days old at this session, so there is no claim of mature independent validation.

## 9. Recent atlas representation and official code

Ryan A. Robinett, Sophia A. Madejski, Kyle Ruark, Samantha J. Riesenfeld and Lorenzo Orecchia. **Atlas-based Manifold Representations for Interpretable Riemannian Machine Learning**. 2025 preprint; listed as AISTATS 2026 on the [author publication page](https://orecchia.net/publication/rmrro-aistats26/). [Primary full text](https://arxiv.org/html/2510.17772v1).

**Read:** §§2.1–2.3, domain/transition discrepancy and local quadratic fitting; §3 and supplementary C.4. The data structure makes chart domains and transitions explicit rather than treating a local embedding as a complete atlas. Theoretical guarantees retain manifold/sampling assumptions.

**Official implementation inspected, not executed:** [repository](https://github.com/RiesenfeldGroup/atlas_graph_learning), [atlas_general.py](https://raw.githubusercontent.com/RiesenfeldGroup/atlas_graph_learning/main/atlas_general.py). Read `chart_to_fun`, `xi_chart_to_ambient`, `ingest_ambient_point`, `transition_map`, and persistence functions. Insertion identifies a chart and local coordinate; transitions pass through ambient reconstruction and reinsertion. Some paths use a mesh/graph and are not a fixed neural pointwise serving recipe. The inspected `main` URL is mutable; an implementation experiment must pin a commit before reusing code. No package was installed and no repository scripts or data were run.

## Local evidence ledger

Read the complete shared [brief](../../brief.md) and `/home/enjalot/code/latent-labs/AGENTS.md`. Read the required goal amendment, hierarchy plan, check-in review, batch2 main/atlas/window/seam/insertion reports, overview-chart and native3D-detail reports, design-space round2 report/depth review, evaluation guide, universality plan and metric review. Read the latest October 30/29 sections of `logs/topics/basemap.md`. Read the model implementation and relevant construction/training/inference sections of the trainer in `/home/enjalot/code/latent-basemap/` without modifying runtime code.

The round1 measured-evidence table uses batch2's **2026-10-30T02:40:24.265451+00:00** snapshot. Reports are live; the submission records that snapshot rather than pretending its measurements are final for the campaign. Logs/results supersede earlier plans. No protected numerical reserve, source corpus, checkpoint tensors or other researchers' drafts were inspected.

No corpus evaluation was run for this proposal. The only computation is the standard-library synthetic/algebraic fixture linked from `math.md`; all wall-time/model-size figures for future training remain forecasts.
