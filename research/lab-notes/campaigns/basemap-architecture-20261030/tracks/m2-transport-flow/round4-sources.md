# M2 R4 primary-source ledger

Read October 30,2026. This ledger distinguishes original source results, proposed transfer and our derivations. No quoted passages are reproduced. The main paper summaries below are deliberately brief; source-neighbor utility, code-state budgets and persistence claims belong to the proposed experiment and must be tested separately.

## 1. Fixed-tree pruning: principal foundation

**Philip A. Chou, Tom Lookabaugh, Robert M. Gray. “Optimal Pruning with Applications to Tree-Structured Source Coding and Modeling.” IEEE Transactions on Information Theory 35(2),299–315, March 1989. DOI10.1109/18.32124.** [Publisher identifier](https://doi.org/10.1109/18.32124); [author-uploaded full paper, Robert Gray](https://www.researchgate.net/publication/3077363_Optimal_pruning_with_applications_to_tree-structured_source_coding_and_modeling).

**Verified source result:** SectionsII–IV formulate finite-tree pruning through monotonic affine functionals. The generalized BFOS construction enumerates nested subtrees on the lower convex hull of the operational tradeoff. It need not provide every constrained operating point; time sharing can matter. SectionIV also gives MINCOST, a bottom-up recurrence minimizing one fixed additive/Lagrangian objective in linear time in tree size. General finite branching is allowed. The paper explicitly distinguishes computational savings from potentially larger memory. Its empirical speech-coding results concern distortion/rate, not retrieval.

**Read:** pp300–304, including tree-function definitions, convex-hull scope, pruning recurrence and complexity; conclusion and appendix convex-hull lemmas. Publisher access was JavaScript-gated; the author-uploaded paper text was available and inspected. The scan says March 1989; the hosting page's April label is not used as the publication month.

**Our transfer:** freeze a residual-code candidate tree and minimize a leaf-additive source-edge/collision/work/state objective. The paper does not supply our three hard-budget optimum, prefix support rule or basemap claim. We therefore use the explicit finite grid and fallback, and derive its limitations rather than claiming generalized BFOS settles them.

## 2. Rate, distortion and practical codes remain different quantities

**Philip A. Chou, Tom Lookabaugh, Robert M. Gray. “Entropy-Constrained Vector Quantization.” IEEE Transactions on Acoustics, Speech, and Signal Processing 37(1),31–42, January 1989. DOI10.1109/29.17498.** [Primary paper on Stanford's course archive](https://web.stanford.edu/class/ee398a/handouts/papers/Chou%20-%20EC%20VQ.pdf).

**Verified source result:** The design alternates length-biased assignment, code-length/probability updates and reproduction updates to decrease a rate/distortion Lagrangian. Figure3 uses ideal lengths−log2 p; actual prefix coding is discussed separately. Decrease of the objective does not guarantee a global quantizer optimum. The paper distinguishes the operational tradeoff from its convex hull and states stationary/ergodic assumptions when relating empirical distributions to a source law.

**Read:** §§II–III, pp32–35, equations1–5 and Figure3. The first-page OCR misreads volume37 as31; subsequent page headers and publication identity establish37.

**Our transfer/limit:** a smaller reconstruction residual or expected address length cannot be substituted for source-neighbor coverage. We use ordinary residual SSE as a strong alternative final-selection objective over shared candidates, without claiming our finite-tree D rule is the paper's unrestricted ECVQ algorithm. Our deployed uint16 leaf ID is not an entropy-coded bitstream.

## 3. Modern learned variable residual depth: relevant, but deferred

**Yunkee Chae, Woosung Choi, Yuhta Takida, Junghyun Koo, Yukara Ikemiya, Zhi Zhong, Kin Wai Cheuk, Marco A. Martínez-Ramírez, Kyogu Lee, Wei-Hsiang Liao, Yuki Mitsufuji. “VRVQ: Variable Bitrate Residual Vector Quantization for Audio Compression.” arXiv2410.06016v2, October 12,2024.** [Primary version read](https://arxiv.org/html/2410.06016v2). The [official Sony implementation/citation](https://github.com/SonyResearch/VRVQ/blob/main/README.md) lists the later ICASSP2025 publication as **“Variable Bitrate Residual Vector Quantization for Audio Coding,”** pp1–5, DOI10.1109/ICASSP49660.2025.10889508. The following summary is bound to v2, not an assertion that all later details are identical.

**Verified source result:** A learned importance map produces a monotone prefix mask over residual quantizers, trained with a smooth straight-through surrogate and rate/distortion loss. In v2 the maximum is8 codebooks, with 1,024 entries each. Evaluation includes3 bits/frame for the chosen depth, about.258kbps at 86 frames/second; it does not use an entropy coder. This overhead reduces low-rate benefits.

**Read:** §§2.2,3.1–3.3,4.1 and 5, equations2–10. Structured prefix dropout and frame-dependent variable depth are distinguished explicitly.

**Our transfer/limit:** a learned stop network is scientifically possible, but audio reconstruction and temporally contextual importance do not establish persistent pointwise basemap routing. Our release-known prefix-free frontier avoids per-record stop signaling and needs no neural stopper. Importing VRVQ would require a separately qualified pointwise information path, its state/compute and the same source-coverage controls; it is unfunded here.

## 4. Existing campaign evidence and binding contracts

These are existing project evidence/contracts, not external theorem sources or results of this research session:

- [06:45 evidence refresh](../../evidence/context-update-0645.md) and its immutable snapshot manifest: fitted support versus insertion anchors, filtering versus insertion versus geometry, and source-specific uncertainty. The proposal uses only the stated paired results and does not combine unrelated intervals.
- [Navigation contract](../../navigation-contract.md): point-selected named views, explicit unsupported region selection, separate population revisions and canonical coordinates.
- [Selection policy](../../selection-policy.md), [admission/resource contract](../../admission-and-budget.md), [precision note](../../precision-and-scope.md) and [learning record](../../learning-record-template.md): complete comparisons, resource ownership, conditional intervals, separate mechanism/application/promotion decisions.
- Own frozen [R2 revised](round2-revised.md): exact parent and role dependencies, anchored Lloyd recipe, canonical numerical route. R4 changes B/L and stopping only as explicitly specified and fits its new books.
- Own frozen [R3 revised](round3-revised.md): exact base masks, source/display arithmetic, registered scorer hashes and budget/tie ordering. No R3 head or auxiliary membership is imported into R4.

## 5. What is newly derived here

The complete-frontier Kraft calculation; exact K/W/S split changes; leaf-additive internal-edge formulation; the constrained finite-candidate allocation recipe; the unsupported-Pareto witness; equal-resource distortion/source-cut separation; selected-query/reference payload formula; conditional N/K lower illustration; adversarial insertion overload; and release-dependent persistence proof are our derivations in [round4-math.md](round4-math.md). They have explicit finite/distribution/arithmetic assumptions and supply no corpus effect forecast. Tiny scalar checks verify selected algebra, not a future implementation's correctness or latency.

No developing peer R4 proposal or reviewer draft was read. No empirical result for these M2 architectures is reported.
