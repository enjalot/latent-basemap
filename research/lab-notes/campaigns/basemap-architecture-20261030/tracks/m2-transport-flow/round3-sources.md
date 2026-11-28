# M2 round 3: primary-source and evidence ledger

Read October 30, 2026 for bounded overlap of learned residual-code views. Paper claims below are separate from our proposed basemap transfer. No cited ANN result is a displayed-map result. The research index and existing literature markdowns were searched for SOAR, spill trees, multi-probe and CoveringLSH; no matching canonical note was found at this reading. No duplicate literature note is created by this submission.

## 1. Spill trees: the direct reference-side precedent

**Ting Liu, Andrew W. Moore, Alexander Gray and Ke Yang. “An Investigation of Practical Approximate Nearest Neighbor Algorithms.” Advances in Neural Information Processing Systems17, NIPS2004.** This author order follows the PDF title page; the official abstract metadata lists Ke Yang before Alexander G. Gray. [Official paper PDF](https://papers.neurips.cc/paper/2666-an-investigation-of-practical-approximate-nearest-neighbor-algorithms.pdf), [conference metadata](https://proceedings.neurips.cc/paper/2004/hash/1102a326d5f7c9e04fc3c89d0ede88c9-Abstract.html).

**Read:** §§2.1–2.2,3.1–3.3 and4, especially equations3–4 and the hybrid-tree condition. Near a separating hyperplane the tree assigns records to both children, while a query may descend one side. The overlap protects neighbors closer than the boundary buffer at that split. Uncontrolled overlap can prevent useful size reduction; the hybrid falls back to nonoverlapping splits if a child exceeds a fraction rho of its parent, usually.7, and backtracks at those nodes. Thus its practical method does not promise one searched leaf and bounded duplication simultaneously for every input. Its evaluation measures distance-error/speed tradeoffs, not a source-top15 displayed-neighbor objective.

**Our transfer:** reference-side overlap can improve one selected view without a cross-view candidate union. Our finite prefix registry, one auxiliary slot, frozen threshold and learned coordinate head differ from that tree. We derive the additional cell-crowding restriction rather than importing its local buffer argument as an unconditional guarantee.

**Primary expanded exposition:** Ting Liu, *Fast Nonparametric Machine Learning Algorithms for High-dimensional Massive Data and Applications*, PhD thesis, Carnegie Mellon University, CMU-CS-06-124, March2006. [Author-hosted thesis](https://www.cs.cmu.edu/~tingliu/thesis/tingliu_thesis.pdf), §§5.2–5.3, printed pp57–60. This explicitly states the neighbor-distance-versus-buffer implication and explains hybrid backtracking. The thesis was read before recovering the official conference PDF. Its expanded argument corroborates the method; it is not a separate performance replication.

## 2. Query-side multiprobing is a different serving operation

**Qin Lv, William Josephson, Zhe Wang, Moses Charikar and Kai Li. “Multi-Probe LSH: Efficient Indexing for High-Dimensional Similarity Search.” VLDB2007, pp950–961.** [VLDB primary PDF](https://vldb.org/conf/2007/papers/research/p950-lv.pdf).

**Read:** §3's Euclidean p-stable hash, §§4.1–4.5's perturbation construction, score approximation and heap enumeration, and the experimental scope. The method ranks neighboring hash-bucket perturbations using the query's position relative to bucket boundaries. Its Gaussian likelihood approximation motivates a sum of squared boundary-distance scores; shift/expand operations generate a promising sequence without enumerating every perturbation. Multiple buckets provide candidates that are ranked in the underlying similarity space. This trades probes against stored hash tables. The source does not prove that a fixed two-probe budget captures every neighbor, and its near-adjacent-bucket approximation is not a deterministic covering theorem.

**Our transfer:** boundary distance can order alternatives, but our maximum-facet score, learned prefix cells and reference-side assignment are new constructions. Query-side probe unions are separately costed diagnostics. The eligibility-transpose relation in our math note is our derivation, not a claim made by this paper. No LSH speedup number is transferred to the atlas.

## 3. SOAR: the decisive stronger simple comparator

**Philip Sun, David Simcha, Dave Dopson, Ruiqi Guo and Sanjiv Kumar. “SOAR: Improved Indexing for Approximate Nearest Neighbor Search.” Advances in Neural Information Processing Systems36, NeurIPS2023.** [Official conference record](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0973524e02a712af33325d0688ae6f49-Abstract-Conference.html), [primary full text](https://arxiv.org/html/2404.00774v1). The arXiv upload is2024; that does not change the conference year.

**Read:** §§2.2,3.1–3.5, Theorem3.1 and AppendixA.1. For fixed VQ residual r and uniform spherical query directions, weighting squared inner-product error by |cos(theta)|^lambda yields an assignment objective proportional to ||r'||²+lambda||proj_r(r')||². Nearest-secondary assignment is lambda0; lambda>0 penalizes correlated residual directions. This is the mathematical foundation of control O, not a source-neighborhood theorem.

**Our transfer:** O applies the criterion to two-stage prefix sums with lambda1 and our frozen boundary activation. It has the same incidence cap as T. The identity needs fixed residuals, not optimal primary assignments; the unestablished part is its spherical query model and connection to our source/display objective. The single-view source-pair decoder is outside that result. We do not import index-wide overhead or throughput into our accounting.

## 4. A genuine covering guarantee has explicit metric and work requirements

**Rasmus Pagh. “Locality-sensitive Hashing without False Negatives.” Proceedings of the Twenty-Seventh Annual ACM-SIAM Symposium on Discrete Algorithms, SODA2016, pp1–9.** [Author primary PDF](https://www.rasmuspagh.net/papers/coveringLSH.pdf), [author-institution publication record](https://researcher.itu.dk/en/publications/locality-sensitive-hashing-without-false-negatives/), DOI10.1137/1.9781611974331.ch1. The later journal title includes “CoveringLSH”; the theorem numbering used here is the nine-page conference version.

**Read:** §3, Definition3.1, Lemma3.2, Theorem3.1 and its proof, and §3.1's cost discussion. In Hamming space, an r-covering family masks all possible error sets of size at most r. The basic construction indexes at most2^(r+1)-1 masks by nonzero vectors in F2^(r+1). The at-most-r erroneous positions span a subspace of dimension at most r, leaving a nonzero orthogonal vector that gives a collision. Under independent random coordinate labels, the expected number of collisions at Hamming distance d is less than2^(r+1-d). The zero-false-negative property concerns processing the covering family, with candidate verification and its work accounted.

**Our transfer/limit:** a discrete address does not automatically make source neighbors Hamming-close. Nor is the covering family a two-membership policy. This source prevents conflating a heuristic finite probe order with a covering certificate. A covering-based future design would need a justified address metric, many memberships/probes and full payload accounting; it is deferred.

## 5. Frozen local evidence and contracts used

| Evidence | Exact role in this proposal |
| --- | --- |
| [Round-three brief](../../round3-brief.md), [comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md) | One complete contrast, inherited information, named-view API, full-reference budgets, mechanism versus application decisions and alternative allocation. |
| [Window-resolution analysis](../../window-resolution.md) | Payload and local support depend on actual chart masses and query selection, not just nominal address count. Our overlap/query-weighted expression is derived in math §6. |
| [Round-two M2 revision](round2-revised.md) and [response](round2-response.md) | Frozen parents, residual subtraction/promotion, exact assets, supported prefix rule, kernel, graph sampling and root-utility distinction. R3 uses two of the three books and changes membership/training tasks explicitly. |
| [Frozen M4 round-two revision](../m4-covering-atlas/round2-revised.md) and [its independent review](../../reviews/m4-covering-atlas/round2-review.md) | One whole selected view versus oracle/candidate union; complete source tie set and independently specified map-boundary tie lotteries. Our two-view formulas are restated and checked. |
| [Published design-space round-two report](../../../basemap-design-space/round2/report.md), E11 continuation | More IVF probes already improve compact high-dimensional candidate recovery without modifying native display coordinates. This limits novelty and interpretation, not our one-view hypothesis. |
| [04:06 evidence update](../../evidence/context-update-0406.md) | Existing dimension/density results remain different population/arithmetic scopes; this2D mechanism study does not replace a future matched3D or density test. |
| [Coordinator overlap bound](../../atlas-overlap-bound.md) | Pending-audit conceptual same-population strict-distance argument, explicitly inapplicable as a heldout Q/R ceiling. Our eligibility obstruction does not rely on it. |

No developing third-round peer proposal or reviewer draft was read. All new constructions—normalized prefix-facet ranking, finite crowding condition, junction and load witnesses, common-activation O comparator, clipped union law application, state accounting and experiment decision rules—are our proposed transfer or derivation. They remain open to adversarial review. No primary source is treated as evidence that a learned16D representation or low-dimensional decoder preserves source neighbors.
