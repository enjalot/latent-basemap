# P3 round two primary-source reading record

Read during the independent second-round session on2026-10-30. The four main sources below materially extend the first-round learned-optimizer/implicit-layer bibliography. This is a claim-level record: a method's successful use elsewhere does not establish basemap quality, source coverage or canonical serving. No paper's empirical benchmark is imported as a current campaign measurement.

## 1. Majorization: the relevant inherited ingredient

Jan de Leeuw and Patrick Mair. **Multidimensional Scaling Using Majorization: SMACOF in R.** Journal of Statistical Software31(3),2009. [Article and official PDF](https://www.jstatsoft.org/article/view/v031i03), [DOI](https://doi.org/10.18637/jss.v031.i03).

Read the official PDF, especially §2 equations1–2 (majorizer conditions and descent sandwich), §3.1 equations4 and10–14 (stress decomposition/Cauchy–Schwarz/Guttman transform), and §3.2 constrained configurations. A local [PDF](round2-source-smacof2009.pdf) and [text extraction](round2-source-smacof2009.txt) are hashed with this submission.

**Used:** construct an explicit touching quadratic upper bound, then minimize it to obtain an inexpensive update. **Not transferred:** the original full-configuration algorithm, its convergence claims, or its empirical layouts as evidence for a finite learned insertion network. The fixed learned centers, source-conditioned weights, smoothed ranges, warm prior and damping used here require the separate proof in round2-math. Descent is of that chosen stress only.

## 2. Convergence: distinguish an energy sequence from stable configurations

Jan de Leeuw. **Convergence of SMACOF.** arXiv2407.12945v1, submitted2024-07-17; a working manuscript. [Versioned full text](https://arxiv.org/html/2407.12945v1), [record](https://arxiv.org/abs/2407.12945).

Read §3's Guttman map, §4's rotation/convergence issue, §5's derivative–Hessian relation and local spectral conditions, and §6's principal-component modification and assumptions. The author revisits inadequacies in older convergence reasoning. **Used:** audit the distinction between descending stress, state convergence and a local Jacobian below1. **Not transferred:** a global convergence theorem for our six-step multilevel field. Our fixed centers/prior remove some gauge freedom, but the explicit symmetric counterexample retains unstable/reflected branches. The source's local assumptions are not automatically met by learned centers or zero-residual points. Our derivative and failure witness are derived directly for the proposed update, including smoothing and damping.

## 3. Static out-of-sample placement is a serious control

Yoshua Bengio, Jean-François Paiement, Pascal Vincent, Olivier Delalleau, Nicolas Le Roux and Marie Ouimet. **Out-of-Sample Extensions for LLE, Isomap, MDS, Eigenmaps, and Spectral Clustering.** NeurIPS2003 proceedings, published2004. [Official paper](https://papers.nips.cc/paper/2461-out-of-sample-extensions-for-lle-isomap-mds-eigenmaps-and-spectral-clustering.pdf).

Read §2–4: Proposition1/equations8–12 for the eigenfunction/Nyström extension, Proposition3's reconstruction interpretation, equation14's distance kernel, equation15/Corollary1's Landmark-Isomap connection, and equation16's LLE extension. **Used:** a fixed-reference mapping can be a static formula, so “landmark placement” by itself is no justification for an iterative head. **Limit:** those extensions can need kernel evaluations or graph-derived distances involving reference data. Their reconstruction statements do not certify nearest-neighbor preservation or our128-prototype source fingerprint. The squared-range subtraction/linear ridge collapse in round2-math is elementary algebra for a tempting alternative; the present range-stress head deliberately tests a different, nonlinear operation.

## 4. Fixed-reference insertion and multiscale affinities: relevant precedent, different bill

Pavlin G. Poličar, Martin Stražar and Blaž Zupan. **openTSNE: A Modular Python Library for t-SNE Dimensionality Reduction and Embedding.** Journal of Statistical Software109(3),2024. [Official article](https://www.jstatsoft.org/article/view/v109i03), [authors' PDF](https://file.biolab.si/papers/2024-Policar-JSS.pdf), [DOI](https://doi.org/10.18637/jss.v109.i03).

Read §2.3's new-point/fixed-reference formulation, §2.4's multiscale affinities and initialization, and §4.3's transform workflow. Also inspected the official [TSNEEmbedding.transform API](https://opentsne.readthedocs.io/en/latest/api/index.html), whose documented default is250 iterations and whose new points do not interact with one another.

**Used:** independent insertion against a frozen reference configuration is meaningful, and affinity scale affects what that field emphasizes. **Not transferred:** the full reference memory, source-neighbor affinity construction, solver work or reported quality into a fixed128-prototype/six-step network. The paper discusses a force-balance difficulty for fixed references; it does not justify assuming that an internal objective aligns with our source-top15 utility. Future code use would require a pinned version; mutable API documentation is context, not the serving specification.

## Identified sources not used as proof

The de Silva–Tenenbaum2004 sparse multidimensional scaling/landmark report was located at a Stanford course mirror, but downloading its full text failed in this session. I do **not** count it as a deeply read source or attribute an unverified theorem to it; the inspected Bengio paper supplies the relevant static-extension formula.

The2026 preprint *On Out-of-sample Embedding in UMAP* by Islam and Fleischer, [arXiv2606.04451v1](https://arxiv.org/html/2606.04451v1), was inspected for its new-point force equations and reported insertion failure mode. It is context only. Its setting is not the current campaign, and no proposal parameter, guarantee or superiority claim depends on it.

## Claim-to-evidence boundary

| Claim in this submission | Evidence |
|---|---|
| A touching quadratic majorizer decreases its own field energy | Direct proof in round2-math, inspired by source1; synthetic algebra check |
| Legal six-step states remain bounded | Direct triangle-inequality bound with explicit β/location/warm constraints |
| A small residual need not mean a stable branch | Direct Hessian/Jacobian calculation and source-valid counterexample; source2 motivates the audit |
| Landmark mechanisms can collapse to static extensions | Direct squared-range algebra; source3 supplies the relevant method context |
| The field beats a strong static head on source retrieval | **Unknown;** four prospective fits and exact heldout scoring required |
|128 prototypes cover OpenAlex/MONET detail | **Unknown;** no corpus arrays were opened, and the fingerprint has a constructive blind subspace |
| Runtime forward/backward and release bytes match the formulas | **Unknown;** future implementation qualification is mandatory |
| Internal scales define usable spatial zoom | **Not claimed;** only global F is specified |

The [04:06 public campaign update](../../evidence/context-update-0406.md), [comparison contract](../../comparison-contract.md) and [navigation contract](../../navigation-contract.md) were read separately from the literature. They determine the native3D baseline context, metric scopes and product interface, rather than proving the proposed mechanism.
