# Adaptive grids and zoom-conditioned basemaps

**Literature review and mathematical synthesis — October 19, 2026**

The most useful lesson from particle simulation is to **partition computation without cutting the interactions that define the problem**. Cell ownership, interaction support, numerical resolution, and display visibility are separate objects. Our hierarchy currently couples several of them. More levels can make smaller neighborhoods easier to arrange, but those gains need shared boundary context and a coherent relation to the coarse map.

For the requested single-network direction, the strongest candidate is a shared projector **f(x, z)**: the original embedding x and an explicit scale z determine one position. A coarse map supplies the reference frame; learned residuals introduce detail at finer scales. Training can use adaptive patches and graph halos while the deployed model remains a feed-forward function. Fixed zoom levels are a reasonable first representation. Their number can be estimated from occupancy and then calibrated against distortion; density alone cannot determine the number needed for a recall target.

This is a research synthesis, not a validated replacement for the current method. The mathematical constructions below are proposed adaptations unless explicitly identified as paper results or existing local evidence. Experiment design and implementation remain subsequent work.

**Reading route:** [current evidence](#1-what-the-latest-experiments-establish), [physics methods](#3-what-transfers-from-particle-and-grid-methods), [single-network parameterization](#5-a-single-network-that-incorporates-zoom), [estimating levels](#6-how-many-levels-and-where-to-put-them), and [priorities](#8-priorities-for-the-next-design-discussion).

The companion [source record](2026-10-19-adaptive-grids-source-audit.json) identifies the reviewed sources, passage locations, downloaded-source hashes, local evidence, and limits of the analogies.

## 1. What the latest experiments establish

The relevant endpoint is the completed October 18–19 transfer campaign, including its final 64-region and stronger-parent comparisons. Earlier plans and preliminary results do not supersede that endpoint. The [completed campaign guide](../../guides/plan-hierarchy-transfer.md), [dated notebook](../../logs/process/2026-10-18_hierarchy-transfer.md), and [final reconciliation](2026-10-19-hierarchy-final-results-synthesis.json) are the local sources for this section.

**B15, B250, and B2000 are retrieval budgets:** recall of the original-space nearest 15 neighbors among 15, 250, or 2,000 map candidates. They are not camera magnifications, network depths, or measured spatial bandwidths.

| Existing observation | Implication for this review |
| --- | --- |
| On fresh queries, hierarchy B15 gains over flat413 replicate in all 16 main cases, +2.46–5.33 percentage points, and all eight million-reference cases, +1.53–3.24 points. No complete candidate passes every frozen requirement: 70 fail and six remain unresolved. | Local hierarchy has a repeatable signal, with material fidelity and cohort tradeoffs. A single zoom-aware network has not yet been tested by these results. |
| At one million references, refitting 64 rather than 16 regions improves B15 in all eight cases, +1.27–3.21 points. Restricting routes without refitting does not reproduce the gain. | Smaller fitted contexts matter. Simply hiding more points is not an adequate explanation. |
| The intermediate view improves B250 at one million references but loses in seven intervals on the main panel. | A useful level depends on reference population and candidate budget. |
| Targeted secondary reference membership improves broader-budget recovery but loses B15 in all eight main cases. | Recovering excluded truth can also introduce competitors. Copying candidates is different from coupling training across a boundary. |
| Translation repair has no clear general gain; pointwise seam repair loses B2000 against the whole map in all 16 cases. | Boundary smoothness is not itself the objective. A smoothing repair can remove useful detail. |
| With the final stronger parent, OpenAlex 2D at one million references has 66.904% eligible source-neighbor mass, 8.258% B15 recovery, 58.646% eligible-but-missed mass, and 33.096% excluded mass. | Boundary exclusion is substantial, but within-view ranking accounts for more of the loss in this example. A seam-only fix cannot recover all misses. |
| The final stronger-parent hierarchy beats flat563 at wide B15 in all eight cases, but its B15 differences against the previous hierarchy all have intervals crossing zero. Broad wide intervals also cross zero. | More parent training has not established more finest-scale fidelity. Crossing intervals do not establish equivalence. |

These are the campaign's reported, separately audited comparisons, not a new pooled analysis. Later depth studies use exposed development queries. The retained OpenAlex 2M-neural/4M-refined construction still outperforms important hierarchy comparisons and has a different training history.

### What the implementation actually does

The inspected [partition and fit adapter](../../../latent-basemap/experiments/hierarchy_transfer/layout.py) splits parent coordinates along their highest-variance axis, using balanced binary splits. A training window adds a halo equal to half its core size, selected by distance to the core center in parent coordinates. Local layouts are independently fitted and aligned. [Routing](../../../latent-basemap/experiments/hierarchy_transfer/zoom_neighbors.py) uses source-neighbor votes; [nested routing](../../../latent-basemap/experiments/hierarchy_transfer/depth_resolution_math.py) constrains the fine route to its selected ancestor.

Therefore, **the current method already has halos**. The missing question is whether those halos cover the important source-graph interactions and participate in a shared optimization. A fixed number of points near a parent-space center is not an interaction-completeness guarantee.

**Source-graph halos and coordinated updates have also already been tested.** In the earlier October 18 MONET campaign, equal-size source halos retained 98.29%/99.69% of parent affinity in the two inspected regions, compared with 89.33%/91.24% for geometric halos. The core-only fits kept halo coordinates fixed and retained original affinity weights. No halo mode passed its subsequent screen. Full-parent context repaired some isolated-child losses but did not establish an advantage over matched whole-map updates; repeated coordinated sweeps also failed. A graph partition reduced cut affinity by 17.22% overall without producing a passing map contrast. [Completed earlier campaign and dated results](../../guides/plan-hierarchical-relayout.md).

Thus graph completeness is an implementation property to preserve, not an untested promise of better maps. Jointly learning a scale-conditioned function is a distinct hypothesis. Any benefit would have to exceed these existing negative controls rather than relabel them as missing prior work.

The [seam solver](../../../latent-basemap/experiments/hierarchy_transfer/seam_math.py) smooths parent-relative displacement r:

$$
r_{\mathrm{new}}=(I+\lambda L_{\mathrm{seam}})^{-1}r_{\mathrm{stitched}},
\qquad y_{\mathrm{new}}=y_{\mathrm{parent}}+r_{\mathrm{new}}.
$$

For a Laplacian eigenmode with eigenvalue μ, this multiplies its amplitude by 1/(1+λμ). Thus the implemented repair is a low-pass filter on residual displacement. This algebra explains why it can reduce a seam objective while suppressing local separation; it does not establish the cause of the observed recall losses.

The current fit-and-insert hierarchy is also a different computational object from f(x, z). Its results identify geometric opportunities and failure modes, not the achievable accuracy of an amortized neural projector.

## 2. Distinguish five problems before borrowing a solution

Let T(q) be the weighted source-neighbor truth, normalized to mass one. Let V(q, z) be the references eligible at scale z, and let the retrieved top-B set be a subset of V. Define coverage C and recall R using the same truth:

$$
C(q,z)=\sum_{j\in T(q)\cap V(q,z)}w_{qj},
\qquad
R_B(q,z)=\sum_{j\in T(q)\cap \operatorname{topB}(q,z)}w_{qj}.
$$

Then:

$$
1-R_B=(1-C)+(C-R_B).
$$

This exact decomposition, already used by the campaign, is the first diagnostic. It separates exclusion from ranking loss without claiming to identify the cause of either.

| Problem | Observable symptom | Relevant technique |
| --- | --- | --- |
| Excluded neighbors | True neighbors fall outside the route, view, or sampled interaction set | Graph halos, cross-cell interaction lists, multi-cell candidate search |
| Inconsistent coordinates | Overlapping fits predict different positions for the same record | Shared decoder, common frame, overlap agreement, joint optimization |
| Rough derivatives | Coordinates remain continuous but movement or gradients change sharply at a boundary | Smoother basis functions, finite-support averaging, derivative-aware transitions |
| Inconsistent units | Scaling an aligned patch changes insertion or loss dynamics | Dimensionless distances, explicit bandwidths, compatible transfer operators |
| Within-view distortion | Eligible true neighbors lose to false neighbors in map rank | More representative support, expressive residuals, local ranking losses, global and local repulsion |

Ghost particles directly address missing interactions. They do not automatically fix incompatible local maps. Smooth interpolation addresses discontinuities. It does not automatically improve neighborhood rankings.

There are also three different meanings of “more room”:

1. **More screen area:** camera zoom separates marks in pixels.
2. **More representational freedom:** f(x, z) may change relative positions as z changes.
3. **More model capacity:** additional features, residual functions, or parameters can represent a more complex mapping.

A uniform translation, rotation, or positive scaling leaves Euclidean neighbor rankings unchanged. Camera magnification alone therefore cannot improve B15 for a fixed candidate population. It can improve readability and change which points are visible. Scale-dependent relayout adds a different capability.

## 3. What transfers from particle and grid methods

### 3.1 Cell lists and ghost particles: preserve interactions across ownership boundaries

LAMMPS builds neighbor lists across owned and ghost atoms. Its neighbor cutoff includes a skin beyond the force cutoff; rebuilding is typically triggered when an atom moves half that skin. Forward communication refreshes ghost state, and reverse communication accumulates contributions back to owners. The interaction list is not limited to the owner's cell. [Neighbor-list documentation](https://docs.lammps.org/Developer_par_neigh.html), [communication documentation](https://docs.lammps.org/Developer_par_comm.html).

**Adaptation to basemaps.** Keep a source-space graph G=(V,E) that is independent of the 2D/3D batching partition. For a core set C_r, define a graph halo:

$$
H_r=\{j\notin C_r:\exists i\in C_r,\ (i,j)\in E\}.
$$

An exact one-hop halo covers the stored edges incident to the core; it cannot recover true neighbors absent from the stored graph. Weighted truncation can bound memory, but must report the omitted edge mass. A geometric halo in the parent map is an acceleration heuristic, not a substitute for this check.

With one shared network, a ghost row has the same x, identity, and fθ(x,z) as its owner. Losses across the boundary backpropagate through both endpoint evaluations into the same parameters. There is no independent ghost coordinate to stitch afterward.

If overlapping batches duplicate an edge, assign it a unique owner or use weights αᵣᵢⱼ with:

$$
\sum_{r:(i,j)\text{ appears in }r}\alpha_{rij}=1.
$$

This preserves the intended edge weight. Duplicating halo rows without this accounting silently changes the objective. Oversampling boundary edges is possible, but it should be an explicit objective choice or use an importance correction.

Two neighborhoods are needed: **source-graph neighbors** supply attractive relationships, while **current map neighbors** reveal false-neighbor collisions and useful repulsive samples. A skin/rebuild rule is useful for a changing map-space index. It is unnecessary for a frozen source graph whose embeddings do not change.

The analogy breaks where physical distance ceases to identify all important interactions. Source neighbors can lie in distant map cells, especially when the map is wrong. No fixed stencil of adjacent 2D tiles can guarantee that it finds them.

For interactions genuinely defined in grid coordinates, the corresponding search is concrete:

- On a uniform grid with side h and radius r, inspect a conservative stencil extending ceil(r/h) cells in each coordinate direction, including corners, then reject cells and points using distance bounds.
- On an adaptive tree, traverse every leaf whose bounding box intersects the interaction ball, regardless of parent ownership or refinement level. A sibling-only search is incomplete.
- For k-nearest rather than fixed-radius search, expand the search until the smallest lower bound for any unvisited cell exceeds the current kth distance. That certificate is valid only in the metric used by the bounds.

These are geometric search deductions, not a new source-neighbor guarantee for projected coordinates. Approximate source search still needs its own accuracy assessment. Uniform-grid near-linear work assumes controlled occupancy and interaction counts; no grid makes an arbitrarily dense all-pairs neighborhood cheap.

### 3.2 Particle-mesh, TreePM, and fast multipole methods: keep far-field context

GADGET-2 combines short-range tree calculations with a mesh/Fourier treatment of long-range gravity. Adaptive fast multipole methods similarly distinguish nearby interactions from distant aggregated contributions, including nonuniform particle distributions. These methods change the cost of evaluating interactions while retaining controlled far-field approximations. [Springel, 2005](https://arxiv.org/abs/astro-ph/0505010), [Carrier, Greengard and Rokhlin, 1988](https://math.nyu.edu/~greengar/cgr_88.pdf).

FIt-SNE is the direct dimensionality-reduction connection: it interpolates repulsive interactions onto a grid, evaluates convolutions with FFTs, and interpolates back. It does not independently lay out each grid cell. [Linderman et al., preprint](https://arxiv.org/html/1712.09005v1), [existing FIt-SNE note](../markdowns/0272-fit-sne.md).

**Adaptation.** Local neighborhoods should receive high-resolution treatment while broad repulsive context remains present. For a neural training objective, a practical analogue is local positive edges, current-map hard negatives, and a global negative sample. A particle-mesh teacher is another possible training-time component.

Three boundaries matter:

- A near/far split must match the actual kernel. Gravity's formulas do not directly apply to UMAP or t-SNE.
- Sparse attractive edges are local in source space; repulsion is evaluated in output space. They need different search structures.
- Changing a negative-sampling distribution can change the effective objective. A global sample is not automatically equivalent to a normalized all-pairs force.

This direction primarily improves computation and interaction coverage. It does not itself create a better scale-dependent embedding or solve neural capacity limits.

### 3.3 Adaptive mesh refinement: refine an error, reconcile the interfaces

Berger and Colella's AMR uses nested resolution, interpolation for fine-grid boundary data, and corrections that reconcile coarse and fine fluxes. RAMSES combines cell refinement with density-dependent particle resolution and rules that enforce a gradual change between neighboring resolutions. These are concrete examples of making refinement compatible across interfaces. [Berger and Colella, 1989](https://blogs.cuit.columbia.edu/cr2940/files/2018/12/A113.pdf), [Teyssier, 2002](https://arxiv.org/abs/astro-ph/0111367).

**Adaptation.** Define what passes between levels before selecting a quadtree:

| Numerical-grid object | Possible basemap counterpart |
| --- | --- |
| Coarse solution | Broad-scale coordinates or features |
| Prolongation | Initialize fine features or coordinates from coarse ones |
| Restriction | Aggregate fine coordinates/features back to a coarse description |
| Interface consistency | Preserve coarse moments and source relationships across fine patches |
| Error indicator | Eligible-neighbor ranking error, discarded edge mass, transition error |
| Refinement budget | Decoder evaluations, graph edges, features, memory, and training work |

There is no conserved physical flux in the present basemap objective. “Refluxing for embeddings” must therefore mean an explicitly defined consistency operation; importing the name supplies no conservation theorem.

A precise graph alternative is available. For a symmetric nonnegative affinity graph, let L be its Laplacian and P map coarse values to fine nodes. Set:

$$
L_c=P^\top L P.
$$

For any coarse coordinate vector u, the equality

$$
u^\top L_cu=(Pu)^\top L(Pu)
$$

holds by construction. If P reproduces constants, P1=1, constants remain null modes. This gives a principled coarse quadratic energy that includes cross-patch edges, unlike independently normalizing isolated subgraphs.

The guarantee is limited to that quadratic energy on the represented subspace. It does not preserve t-SNE's normalization, UMAP's sampled objective, repulsion, or nearest-neighbor rank. With soft P, a positive-semidefinite L_c is not automatically an ordinary graph Laplacian with nonpositive off-diagonal entries; that property needs checking before interpreting it as a new affinity graph.

Diffusion wavelets offer a related graph-native hierarchy: powers of a diffusion operator define increasingly coarse representations. This ties scale to propagation through source relationships, rather than rectangular output cells. [Coifman and Maggioni, 2006](https://www.sciencedirect.com/science/article/pii/S106352030600056X).

### 3.4 Overlapping domain decomposition: local corrections need global communication

The partition-of-unity finite element method combines local approximation spaces using overlapping functions that sum to one. Multilevel FBPINNs combine windowed subdomain networks across several resolutions; their PDE tests show why a coarse level helps communication when there are many subdomains. The latter uses separate local network parameters, so it is an architectural analogy rather than the requested shared decoder. [Melenk and Babuška, 1996](https://www.sam.math.ethz.ch/sam_reports/reports_final/reports1996/1996-01_fp.pdf), [Dolean et al., 2024; reviewed preprint v2](https://arxiv.org/html/2306.05486v2).

For overlapping patch predictions f_r in a common frame, a possible assembly is:

$$
f(x,z)=\sum_r w_r(x,z)f_r(x,z),\quad
w_r\geq0,\quad \sum_r w_r=1.
$$

If the component functions and weights are continuous and the normalized weights are well-defined everywhere, the result is continuous. But even a smooth weight can produce a steep transition:

$$
\nabla f=\sum_r w_r\nabla f_r+\sum_r f_r\nabla w_r.
$$

For two patches, the second term includes (f₁−f₂)∇w₁. Large disagreement between charts or a narrow overlap can therefore create a large derivative. **Smooth blending weights do not replace agreement between the functions being blended.**

A suitable adaptation would jointly learn residuals in a shared frame, penalize overlap disagreement where appropriate, and retain a coarse channel. It would not average independently rotated layouts after fitting. Aggressive agreement everywhere can erase the desired finer layout; agreement should concern the same scale and compatible overlap, while cross-scale constraints preserve only selected coarse properties.

This differs from the campaign's static parent/local blends and secondary candidate copies. Their negative results constrain those constructions, not all jointly trained overlap methods.

POUnets and hierarchical POUnets make the connection to learnable partitions more explicit: learned soft partitions localize polynomial approximations, with hierarchical training in the latter. They are useful references for separating **where capacity is allocated** from **which basis represents the local function**. Their approximation results concern their specified function classes, not arbitrary high-dimensional neighbor preservation. [Lee et al., 2021](https://arxiv.org/html/2101.11256v1), [Trask et al., 2022](https://proceedings.mlr.press/v190/trask22a.html).

### 3.5 GIMP and APIC: crossing a cell should not destroy information

GIMP directly addresses cell-crossing noise in the material point method. It averages grid basis functions over a particle's finite support, producing smoother particle-grid transfer than point sampling in the demonstrated settings. [Bardenhagen and Kober, 2004](https://file.techscience.com/uploads/attached/file/20191105/20191105070956_93493.pdf).

A representative transfer weight has the form:

$$
S_{ap}=\frac{1}{V_p}\int \chi_p(u)N_a(u)\,du.
$$

Here χ_p describes particle support and N_a is a grid basis function. The useful analogy is a point with a footprint or neighborhood participating in several basis functions, rather than abruptly changing its whole representation at one cell boundary.

APIC addresses a different transfer loss. It carries a local affine velocity description per particle and constructs transfers that preserve affine fields and angular momentum under its assumptions. [Jiang et al., 2015](https://doi.org/10.1145/2766996), [author PDF](https://media.disneyanimation.com/uploads/production/publication_asset/104/asset/apic-aselle-final.pdf).

**Adaptation.** If coordinates or features must pass through a grid, check reproduction of constants and local affine functions:

$$
\sum_a w_a(u)=1,\qquad \sum_a w_a(u)c_a=u.
$$

For g(u)=Au+b, these identities imply Σₐwₐ(u)g(cₐ)=g(u). This is a useful consistency condition: the interpolation itself should not distort a translation or linear field.

This does not require storing a full Jacobian per corpus point. A shared decoder with local coordinates can represent affine behavior implicitly. Nor does it justify preserving every local rotation or physical momentum in an embedding. APIC supplies transfer design principles, not a basemap objective.

GIMP-like smoothing also has a cost: a footprint that is too broad can blur true local differences. Measure both boundary behavior and within-view ranks.

### 3.6 Smoothed particle hydrodynamics: adapt support without a hard cell boundary

SPH uses kernel neighborhoods with a smoothing length tied to resolution and density. Consistent variable-smoothing-length formulations account for the dependence of the kernel on that length; the conservation properties depend on the complete formulation. [Price, 2012](https://arxiv.org/abs/1012.1885).

**Adaptation.** Source-space neighborhood radius or a learned smooth support can replace a fixed-width parent-coordinate halo. For a locally m-dimensional distribution, a heuristic kth-neighbor radius is:

$$
h_k(x)\approx\left[\frac{k}{N\,\rho(x)\,v_m}\right]^{1/m},
$$

where ρ is probability density in that metric and v_m is unit-ball volume. This requires a locally regular distribution and a meaningful dimension estimate. It is not a formula using 2D map density to recover high-dimensional neighbors.

If radii differ between endpoints, an interaction policy must say how both supports contribute. A union of directed neighborhoods retains either endpoint's selected edges; a mutual-neighbor intersection discards some of them. Either can define an objective, but the latter would change the current source-neighbor preservation task.

Learned bandwidths also need to be differentiated consistently or explicitly frozen. Silently dropping their derivatives changes the optimization problem. Physical energy conservation is not the desired guarantee here; a well-defined loss is.

## 4. Neural literature closest to the requested representation

| Source | Useful mechanism | Limit for latent-basemap |
| --- | --- | --- |
| [FiLM — Perez et al., AAAI 2018](https://arxiv.org/abs/1709.07871) | A condition controls feature-wise scales and offsets inside a shared network. | Conditioning on zoom is our adaptation; the paper does not study map fidelity. |
| [LIIF — Chen, Liu and Wang, CVPR 2021](https://arxiv.org/abs/2012.09161) | A shared local decoder, weighted neighboring predictions, and query-cell size as an input. Its local ensemble explicitly addresses nearest-code boundary discontinuity. | Its output is image intensity on an existing coordinate domain, not a learned layout of an embedding space. |
| [mip-NeRF — Barron et al., ICCV 2021](https://arxiv.org/abs/2103.13415) | Represents a spatial footprint using integrated positional encoding, letting one network model scale-dependent signals. | Footprint averaging filters a signal; it does not create missing nearest-neighbor structure. |
| [BACON — Lindell et al., CVPR 2022](https://arxiv.org/abs/2112.04645) | Analytically controlled frequency bandwidth and outputs at several scales. | Fourier bandwidth in a coordinate domain is not automatically semantic scale in a high-dimensional source graph. |
| [Instant NGP — Müller et al., SIGGRAPH 2022](https://arxiv.org/abs/2201.05989) | Trainable features at multiple grid resolutions feed a small shared network. | Standard interpolation is continuous but not generally continuously differentiable. Hash collisions and the choice of indexing coordinates matter. |
| [ACORN — Martel et al., SIGGRAPH 2021](https://arxiv.org/html/2105.02788v1) | Optimizes a multiscale block allocation using error and resource constraints; a coordinate encoder generates features for a lightweight decoder. | Section 7 explicitly reports no enforced cross-block continuity and occasional boundary artifacts. Adaptive allocation alone does not solve seams. |
| [Perplexity-free Parametric t-SNE — Crecchi et al., ESANN 2020](https://arxiv.org/html/2010.01359v1) | Combines source affinities at multiple perplexities in a neural dimensionality-reduction objective. | Produces one mapping from combined scales, rather than a zoom-conditioned family of mappings. |
| [Multiscale mesh GNN — Perera and Agrawal, 2024 preprint](https://arxiv.org/abs/2402.08863) | Coarse-to-fine graph processing with AMR and skip connections for mesh simulation. | A graph-dependent predictor is not the same deployment contract as independent f(x,z) inference. |
| [Multi-Scale Geometric Autoencoder — Zhan et al., 2025 preprint](https://arxiv.org/html/2509.24168v1) | Separates global encoder constraints from local decoder geometry constraints. | The stated geometric assumptions and relatively low-dimensional manifold tasks need examination before applying them to these embedding spaces. It is not an established zoom solution. |

The most direct combination is **FiLM-style scale conditioning plus shared residual detail**, with LIIF and partition-of-unity methods informing any optional local feature interpolation. BACON motivates explicit scale bands. AMR and ACORN motivate allocating those bands according to error and cost.

Instant NGP's appendix is particularly relevant to seams: smoother interpolation is possible, but the paper reports a reconstruction-quality tradeoff. Higher smoothness is therefore a design choice, not an unconditional improvement. [Paper, appendix A](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf).

Existing [HSNE](../markdowns/0278-hierarchical-sne.md), [HUMAP](../markdowns/0279-humap.md), and [multiscale-SNE](../markdowns/0280-multiscale-sne-similarities.md) notes remain relevant. Their affinity hierarchies or mixtures should not be equated with geometric ownership or copied reference membership; the [earlier distinction](2026-10-19-hierarchy-overlap-distinction.json) still applies.

## 5. A single network that incorporates zoom

### 5.1 Give scale a meaning before giving it an embedding

Use:

$$
f_\theta:\mathbb R^D\times[0,z_{\max}]\longrightarrow\mathbb R^d,
\qquad d\in\{2,3\}.
$$

For a fixed source representation, a record has one output at each z, independent of the batch, selected tile, or camera pan. The high-dimensional x remains an input at every scale. A scalar z can be the log of an inverse world-space footprint; a fixed sequence z₀,…,z_L then has an interpretable spacing.

Camera position selects which part of this coordinate system to display. It should not silently change f. If a future design conditions on a focus point as well, that is a distinct, view-dependent map contract.

Do not equate z with B. B is how many map neighbors we retrieve; the same z must be evaluated over several B values and reference populations. Likewise, source affinity bandwidth, grid resolution, network hidden depth, and zoom level are distinct parameters.

A network using only a coarse coordinate y₀ cannot separate two inputs that have exactly the same y₀: a deterministic function receives the same input. Passing x or a sufficiently informative source representation alongside grid features avoids making that collision irreversible. This is an architectural necessity, independent of the chosen training loss.

### 5.2 Two useful parameterizations

**Direct conditioning** is the simplest baseline:

$$
h=E_\theta(x),\qquad
\widetilde h_k=\gamma_k(z)\odot h_k+\beta_k(z),\qquad
y=f_\theta(x,z).
$$

The encoder, conditioning module, and decoder form one trained model. A real-valued scale code or a small basis over log-scale permits ordered scale behavior. An arbitrary categorical ID alone expresses no relation between levels. Direct conditioning is cheap but leaves the model free to ignore z or move the broad map unnecessarily.

**A nested residual parameterization** makes the hierarchy explicit:

$$
f_\theta(x,z)=b_\theta(x)+
\sum_{\ell=1}^{L}a_\ell(z)\,s_\ell\,
D_\theta(E_\theta(x),e_\ell).
$$

Here:

- bθ is the coarse branch.
- Dθ is one shared residual decoder, reused for all levels.
- eℓ describes level ℓ, such as its log footprint and a small learned code.
- sℓ gives the residual's coordinate units.
- aℓ(z) activates that level over a specified interval.

These are resolution residuals, not independently fitted per-cell networks. The model has one parameter set and one deterministic forward computation. L counts detail bands; it need not equal MLP depth or the number of batching partitions.

~~~mermaid
flowchart LR
  X["Source embedding x"] --> E["Shared encoder"]
  X --> C["Coarse branch"]
  E --> D["Shared detail decoder"]
  K["Level codes"] --> D
  D --> S["Sum activated residuals"]
  Z["Zoom z"] --> A["Scale activations"]
  A --> S
  C --> S
  S --> Y["One position at this zoom"]
~~~

For fixed levels, require aℓ(zₖ)=0 when k<ℓ and aℓ(zₖ)=1 when k≥ℓ. A smooth transition can use t=(z−zℓ₋₁)/(zℓ−zℓ₋₁), clipped to [0,1], and:

$$
a_\ell(z)=6t^5-15t^4+10t^3.
$$

This activation has zero first and second derivatives at the endpoints. It smooths the scale path if the component functions are smooth; it does not force smoothness in x when the underlying network uses nonsmooth activations.

At z₀ all detail terms are exactly zero. That preserves the *form* of a coarse branch, not its learned values during joint training. Keeping a particular existing coarse map requires freezing that branch or anchoring it with an explicit training constraint.

Cumulative residuals can drift and can cancel one another. Their learned amplitudes and scale-specific losses matter. We should not require sℓ to shrink geometrically before knowing how much expansion dense neighborhoods need.

A dense implementation evaluates all L detail terms. Weight sharing reduces parameter duplication, not necessarily computation. Fixed levels permit caching or evaluating only active terms; neither removes the need to measure latency.

### 5.3 Separate finer detail from wholesale movement of the parent

One possible constraint is to make a detail field approximately zero-mean over coarse source neighborhoods. With training-point masses M and coarse basis P, require:

$$
P^\top M\Delta_\ell\approx0.
$$

If exact training-sample projection is desired and P has independent columns:

$$
Q=I-P(P^\top MP)^{-1}P^\top M,\qquad
\Delta_\ell=Q\widetilde\Delta_\ell.
$$

This removes the represented coarse component. It does not make the output globally isometric, preserve ranks, or guarantee the same moments for unseen data. Repeated coarse aggregation can also suppress useful large-scale corrections.

For the single-network contract, a training regularizer is simpler than applying a graph-dependent projection to every new query. The projection formula explains the constraint; it is not a recommendation to introduce a new inference-time solve. The choice between approximate moment preservation and a frozen coarse branch remains open.

Likewise, keeping every child inside a hard parent bounding box can reintroduce the crowding we want to relieve. Bounded residuals offer stability but also impose a capacity ceiling. A soft scale-aware penalty is a more flexible hypothesis than exact containment.

### 5.4 A suitable training objective must couple the cells

A general objective can be written as:

$$
\mathcal L=
\sum_\ell\pi_\ell\left[
\mathcal L_{\mathrm{neighbors}}(f_\theta(\cdot,z_\ell);G_\ell)
+\lambda_g\mathcal L_{\mathrm{broad},\ell}
\right]
+\lambda_c\mathcal L_{\mathrm{coarse}}
+\lambda_z\mathcal L_{\mathrm{transition}}.
$$

This is a framework for selecting an objective, not a fully specified loss:

- Gℓ can encode scale-dependent source relationships, but it must retain appropriate cross-cell edges. Changing Gℓ does not change the fixed source15 evaluation truth.
- Neighbor fidelity requires control of false neighbors as well as attraction. Pulling every positive edge together admits collapse unless countered by repulsion or another separation constraint.
- Patch sampling needs a known weighting relative to the corpus. Uniform sampling remains the empirical local baseline; density or error-based oversampling changes the objective unless corrected.
- Scale weights πℓ determine which views receive capacity. Equal numbers of batches per level and equal numbers of edges per level are different policies.
- Coarse consistency should constrain broad structure without forcing every scale to imitate the parent pointwise.

For transitions, one candidate penalty is the integral of squared curvature in scale:

$$
\mathcal L_{\mathrm{transition}}=
\mathbb E_x\int
\left\|\frac{\partial^2 f_\theta(x,z)}{\partial z^2}\right\|^2dz.
$$

It favors a smooth trajectory but does not guarantee monotone recall. A constant map is also perfectly smooth in z, so transition regularization must coexist with actual per-scale fidelity objectives.

A screen-space movement constraint must include magnification. For
u(z)=m(z)[fθ(x,z)−c(z)], the derivative contains m′(f−c), m∂zf, and −mc′. A fixed world-coordinate movement cap can therefore produce very different pixel motion at different zooms.

**Distillation is a training option, not the target definition.** Existing local maps can supply multiscale teachers or initialization. A student can learn their seams, exclusions, and insertion errors. A graph-based fidelity objective and independent unseen-point evaluation remain necessary. There should be no query-time neighbor search or iterative conditional placement in the proposed f(x,z) inference contract.

### 5.5 When local learned features might be worth adding

If a pure shared MLP cannot represent enough detail, augment it with continuous multiresolution features:

$$
f_\theta(x,z)=F_\theta\big(E_\theta(x),\,\Phi(u(x),z),\,z\big).
$$

The low-dimensional address u(x) could be a coarse coordinate or a learned address. Φ may interpolate a grid or soft local codes. The original source representation must remain available to distinguish points sharing an address.

This is one trained network plus a learned feature field, with a different parameter and storage budget from a pure MLP. Nearest-cell lookup, hard top-k gate changes, or independent cell normalization can recreate discontinuities. Normalized overlapping bases, shared vertex features, and jointly trained overlap constraints are relevant repairs.

A tensor-product grid on the original hundreds of embedding dimensions is impractical: multilinear interpolation uses 2ᴰ corners. Hashing compresses storage but does not remove that interpolation combinatorics. Low-dimensional addressing or meshfree source-dependent weights are necessary.

ACORN-style adaptation decides where to spend features; BACON-style bands decide which frequencies can appear. Neither is interchangeable with learning the source geometry. These are second-stage capacity options after understanding the shared f(x,z) baseline.

## 6. How many levels and where to put them

### 6.1 An occupancy estimate gives a starting range

Assume a hierarchy with b equally populated children per parent, N visible records at the root, and an empirically acceptable finest-view occupancy m*. After D refinements:

$$
n_D\approx N/b^D,\qquad
D_{\mathrm{occupancy}}=
\max\left(0,\left\lceil\log_b(N/m_*)\right\rceil\right).
$$

There are D+1 levels including the root. This is a planning calculation under balanced occupancy, not a fidelity theorem. In particular, m* is an input to be measured, not a constant supplied by physics.

**Illustration only, with m*=16,384 references per finest view:**

| Root population N | Children b | Refinements D | Levels including root | Mean finest occupancy N/bᴰ |
| ---: | ---: | ---: | ---: | ---: |
| 262,144 | 4 | 2 | 3 | 16,384 |
| 1,000,000 | 4 | 3 | 4 | 15,625 |
| 125,000,000 | 4 | 7 | 8 | 7,629 |
| 125,000,000 | 8 | 5 | 6 | 3,815 |

These numbers do **not** mean that eight levels will preserve a target fraction of OpenAlex neighbors. They show the logarithmic occupancy range. A branch factor of eight is natural for an isotropic 3D octree, but a balanced hierarchy in 3D need not use eight children. The existing 16→64 experiment does not determine the best branching factor.

For nonuniform regions, replace N/bᴰ with measured or predicted cell mass. Estimate N·p(cell) from a representative training sample, track upper occupancy quantiles, and include sampling uncertainty in rare or concentrated regions. An average can conceal the cells that need the most room.

Training support occupancy and corpus occupancy must be distinguished. A comfortable number of training anchors per region can still induce a crowded reference view after full-corpus projection.

### 6.2 Screen-density estimates answer a different question

Suppose the root viewport contains locally uniform projected density ρ₀ points per pixel² at its initial scale. Magnifying lengths by 2ᶻ while keeping the viewport's pixel size fixed gives approximately:

$$
\rho_{\mathrm{screen}}(z)\approx\rho_0\,2^{-2z}.
$$

If each visible mark occupies area A_g and the chosen occupancy allowance is η:

$$
z_{\mathrm{display}}\gtrsim
\max\left(0,\frac12\log_2\frac{\rho_0A_g}{\eta}\right).
$$

This estimates legibility under a simple local density model. Clustering, transparency, label placement, changing geometry, and occlusion require actual screen measurements. For 3D rendered onto a screen, projected area remains a 2D quantity; using a cubic volume formula would answer a different question.

Camera zoom already provides this area change. Extra learned levels are useful only if the layout itself needs to change, or if the representation must expose different detail.

### 6.3 Density cannot determine the geometric difficulty

Two regions with the same occupancy may have very different source graphs: one may be a nearly planar sheet, another a mixture of overlapping branches. The same number of points can therefore require different representational capacity and suffer different seam losses.

A refinement decision should consider a vector of measurements:

$$
\eta_r=
\big(
\text{occupancy},
\text{eligible-neighbor rank loss},
\text{discarded edge mass},
\text{cross-scale drift},
\text{support uncertainty}
\big).
$$

No universal weighting of these terms is currently established. Refining a region with high excluded-edge mass may make that exclusion worse unless the halo policy changes. Refining an already well-ranked dense region may merely spend compute. Increasing network capacity is a different response from increasing the number of spatial cells.

For a locally regular m-dimensional source distribution, the earlier radius heuristic gives h∝N⁻¹/ᵐ at fixed k. This is not the same exponent as 2D display density. Intrinsic-dimension estimates in the current campaign are descriptive and depend on representation and family exclusions; they should not be inserted into a capacity law as certified manifold dimensions.

### 6.4 Choose scale spacing using error and cost

Logarithmic spacing is a sensible initial parameterization because a constant step changes spatial scale by a constant ratio. It is not necessarily optimal. Fixed levels may need closer spacing where neighbors rearrange rapidly and wider spacing where the map changes little.

If a sufficiently smooth target path has
∥∂²f/∂z²∥≤M on an interval of width Δz, linear interpolation between its endpoints has positional error bounded by:

$$
\epsilon_{\mathrm{interp}}\leq M(\Delta z)^2/8.
$$

Thus Δz≤√(8ε/M) is a mathematical spacing rule **if a reliable curvature bound is available**. Sampled curvature estimates do not certify the bound between samples, and a coordinate-error bound is not a recall guarantee.

For a fixed query/reference population, if every point's position is perturbed by at most ε, each pairwise distance changes by at most 2ε. A gap greater than 4ε between the Bth and (B+1)th distances is sufficient to preserve that top-B set. Small or tied distance gaps make rankings sensitive even when trajectories look smooth. This explains why transition assessment needs both motion and rank information.

Learnable knots can be ordered by positive increments, for example zℓ=zℓ₋₁+δ_min+softplus(tℓ). The total scale range should also be fixed or normalized; otherwise the network can rescale the scale axis rather than solve the intended interpolation problem. Fixed, interpretable knots are easier to assess initially.

An eventual allocation objective could minimize measured scale-dependent distortion plus cost, subject to broad-view and transition constraints:

$$
\min_{\theta,\{z_\ell\},\{c_\ell\}}
\sum_\ell \pi_\ell E_\ell+\lambda\,\mathrm{Cost}(\theta,\{c_\ell\}).
$$

Here cℓ represents capacity assigned to a level. The useful practical quantity is marginal error reduction per added cost. It must be estimated; there is no reviewed theorem that determines it from corpus size alone.

### 6.5 Normalize retrieval comparisons before choosing levels

B=250 is a different relative search budget in 262,144 and one million references. Keeping the global fraction B/N constant would turn 250 into about 954 at one million. Inside a routed view, B/|V(q,z)| is another relevant fraction, and view sizes can differ by query.

Neither fraction replaces absolute-budget evaluation. Report all three: fixed B, global fraction, and eligible-view fraction, alongside coverage C. Otherwise a level can appear better because the candidate problem changed. The campaign's population-dependent intermediate-level results make this distinction consequential.

### 6.6 Count the cost of extra layers

Caching all positions costs 4Nd(L+1) bytes in FP32. For 125 million records, eight 2D coordinate levels alone cost 8.0 decimal GB, approximately 7.45 GiB, before identities, search indices, features, or training artifacts.

A shared network can compute selected points on demand, but still needs a way to discover what is visible. A coarse index may miss points whose fine residual moves them into the viewport. Conservative displacement envelopes or per-level indices are possible remedies, with their own storage and update costs.

Halos also become expensive as patches shrink. For a uniform d-dimensional cube of side H with a geometric halo of thickness t, the expanded/core volume ratio is:

$$
(1+2t/H)^d.
$$

This is a geometric estimate, not a source-graph halo bound. Graph halo size depends on cut edges and shared neighbors, and can be much larger than geometric intuition suggests. Fixed 50% context is a budget choice; it is not automatically enough at every level.

A source graph is also a resource commitment. At 125 million records, 30 directed neighbors per record with one 32-bit index and one FP32 weight consume 30 decimal GB before row offsets or other metadata. The proposed training graph can instead live on a sampled support or streamed training population; its coverage limitations then remain part of the problem. A single-network inference contract does not require storing a full-corpus source graph.

## 7. What should and should not carry over

| Technique | Best role here | Main unresolved issue |
| --- | --- | --- |
| Source-graph halos and shared endpoint gradients | Prevent batching partitions from deleting relationships | Stored graph accuracy, halo memory, edge accounting |
| Shared scale-conditioned residual network | Produce one reusable mapping at each fixed zoom | Generalization and attainable fidelity at matched capacity |
| Coarse correction and graph-compatible restriction | Retain broad context while detail changes | Which coarse properties can be constrained without erasing detail |
| Smooth basis functions and overlap agreement | Reduce coordinate and derivative discontinuities | Smoothing can hurt separation; continuous coordinates can still reorder neighbors |
| Density/error-based refinement | Allocate resources where they improve the objective | A useful error indicator and an honest full cost model |
| TreePM/FMM/FFT analogues | Accelerate broad interactions or teacher optimization | Kernel-specific error and objective equivalence |
| Meshfree adaptive support | Avoid arbitrary geometric cutoffs | Density and bandwidth estimation in the actual source metric |

Several tempting shortcuts remain unsupported:

- More levels do not by themselves resolve exclusions, and cannot prove arbitrary source-neighbor preservation in 2D/3D.
- More context at inference does not necessarily improve a fixed retrieval budget.
- Smooth or bijective output-coordinate deformation cannot recover information discarded by its input representation.
- A higher-order interpolation basis can reduce boundary roughness while reducing detail.
- A multiscale loss producing one static map is different from a family f(x,z).
- A graph network that needs its neighbors during inference is different from a pointwise feed-forward projector.
- Physics conservation laws and PDE convergence bounds do not automatically apply to a sampled embedding objective.

The classic t-SNE crowding discussion remains relevant: accommodating source neighborhoods in low dimensions is a geometric problem in addition to a numerical one. Additional scale-dependent layouts may expose different useful compromises; they do not eliminate the dimensionality mismatch. [van der Maaten and Hinton, 2008, §3](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf).

## 8. Priorities for the next design discussion

**First priority: decouple interaction support from cell ownership.** The present center-distance halos should be understood in terms of retained source edges and their weights. Training context, reference eligibility, and output interpolation should have separate definitions. This is the most direct lesson from particle methods and the least dependent on a particular neural architecture.

This is a correctness and diagnosis priority. Existing graph-halo, reduced-cut, and coordinated-sweep failures already rule out assuming that better interaction coverage alone will improve the tested map recipe.

**Second priority: make fixed-scale f(x,z) the target interface.** Direct scale conditioning supplies a simple comparator; a shared nested residual decoder expresses the desired hierarchy more explicitly. Both preserve source information in the input and avoid query-time coordinate optimization.

**Third priority: keep a coarse channel while learning fine detail jointly.** Multilevel domain decomposition suggests why local work alone is insufficient. The useful constraint is compatible coarse behavior, not exact imitation of every parent coordinate at every level.

**Fourth priority: estimate level count from occupancy, then revise using measured error.** The logarithmic calculation supplies a starting range. It cannot choose m*, the best scale spacing, or the required model capacity. Population-dependent B curves, edge coverage, and transition margins are the missing calibration.

**Later capacity options:** continuous local feature grids, learned partitions, bandwidth-limited residuals, and graph-based teachers. They are promising if the shared-network baseline exposes a representational bottleneck, but each adds a new mechanism that can recreate seams or complicate unseen-point inference.

Before designing experiments, the remaining decisions are:

1. Does a fixed z denote one global map across all camera positions? This review assumes yes.
2. Is the coarse map allowed to improve, or must it reproduce an incumbent exactly?
3. Which notion of fidelity should determine capacity allocation: fixed-budget source15 recovery, broader geometry, screen legibility, or an explicitly weighted combination?
4. Will spatial partitions be used only during training and indexing, or will learned local features be part of the deployed network?
5. What acceptable occupancy and distortion can be established from existing development evidence without treating exposed results as fresh confirmation?

These decisions determine the experiment family. The literature supports the mechanisms above; it does not yet select their hyperparameters or demonstrate a single-network solution for the full corpus.

## 9. Source scope and reading order

This was a focused primary-source search through October 19, 2026, covering molecular-dynamics neighbor exchange, adaptive meshes, particle-grid transfer, overlapping approximation, multiscale graph methods, and scale-conditioned neural representations. It is not a systematic review or a claim that no equivalent zoom-conditioned embedding model exists.

For the shortest useful reading sequence:

1. **LAMMPS neighbor lists and communication** for ownership versus interaction support.
2. **GIMP** for a concrete analysis of cell-crossing artifacts.
3. **Multilevel FBPINNs, §§2.1–2.2** for overlapping local functions plus coarse communication.
4. **LIIF, §3, and FiLM, §2** for shared decoding, boundary transitions, and conditioning.
5. **Berger–Colella and RAMSES, numerical methods** for compatible refinement and occupancy.
6. **Perplexity-free Parametric t-SNE** for the distinction between a multiscale affinity objective and a zoom-dependent output.
7. **BACON, Instant NGP appendix A, and ACORN §3** for capacity, bandwidth, smoothness, and adaptive allocation.

The [source record](2026-10-19-adaptive-grids-source-audit.json) gives full bibliographic metadata and reading locations for the main and supporting sources. Paper-specific claims are linked where used; equations and architecture proposals identified as adaptations are not attributed as published basemap results.
