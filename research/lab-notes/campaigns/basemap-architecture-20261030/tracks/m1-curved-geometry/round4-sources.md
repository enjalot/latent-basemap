# M1 round 4 primary-source and evidence ledger

Read October 30, 2026. Source results below are separate from our rank-count, product-factor and window derivations. No paper supplies a basemap-specific margin distribution or fidelity guarantee. No new canonical KB article is proposed: existing `research/markdowns/0039-random-projection.md` and `0074-what-projections-preserve.md` already discuss Johnson–Lindenstrauss. The track preserves that literature rather than creating a duplicate note.

## Exponential-map distortion and its domain

Ramsay Dyer, Gert Vegter and Mathijs Wintraecken. **Riemannian simplices and triangulations.** Geometriae Dedicata 179:91–138, 2015. [Primary open-access article](https://link.springer.com/article/10.1007/s10711-015-0069-5), DOI 10.1007/s10711-015-0069-5.

Read section 3.2, Lemmas 8–9, and section 3.3/equation 14. The comparison statement bounds the radial/transverse differential of exp under sectional-curvature and radius assumptions, using sin or sinh comparison functions. Section 3.3 integrates differential bounds along a segment to control distances. The paper's main triangulation results involve additional simplex-quality, convexity and injectivity hypotheses; we do not import them.

Our transfer specializes to complete constant-negative-curvature space, where the exact transverse factor is sinh(√c r)/(√c r). We derive the E16×H16 factor-separated lower bound and require radii for every competing reference. This is a bound before 3D projection. It does not establish useful neighbors, source-to-hidden distortion or a chart-radius distribution on MONET/OpenAlex.

## Margins require a valid Lipschitz bound

Yusuke Tsuzuku, Issei Sato and Masashi Sugiyama. **Lipschitz-Margin Training: Scalable Certification of Perturbation Invariance for Deep Neural Networks.** NeurIPS 2018. [Primary paper](https://proceedings.neurips.cc/paper/2018/file/485843481a7edacbfce101ecb1e4d2a8-Paper.pdf), [proceedings entry](https://papers.nips.cc/paper_files/paper/2018/hash/485843481a7edacbfce101ecb1e4d2a8-Abstract.html).

Read section 3's threat model and section 4.1/Propositions 1–2. With an upper bound L_F on the Euclidean Lipschitz constant of vector logits, a prediction margin supplies radius margin/(√2L_F); the final-linear-layer variant uses pairwise weight differences. Section 4.2 trains to enlarge that margin.

We use the separation between a decision margin and sensitivity, not the classification objective or empirical defense results. Our prototype-cell conditions are derived directly and concern persistent window membership. A stable selected chart need not be the useful chart, and no valid small source→hidden Lipschitz constant is given by ordinary pair training. No Lipschitz-margin training fit is added.

## Finite dimensionality reduction is not a 3D guarantee

Sanjoy Dasgupta and Anupam Gupta. **An Elementary Proof of a Theorem of Johnson and Lindenstrauss.** Random Structures & Algorithms 22(1):60–65, 2003; online publication November 2002. [Author-hosted primary paper](https://cseweb.ucsd.edu/~dasgupta/papers/jl.pdf), [publisher metadata](https://onlinelibrary.wiley.com/doi/abs/10.1002/rsa.10073), DOI 10.1002/rsa.10073.

Read Theorem 2.1, Lemma 2.2 and the proof on pages 61–62. For a fixed finite n-point Euclidean set and ε∈(0,1), the theorem gives existence of a map preserving squared distances within 1±ε when k≥4log(n)/(ε²/2−ε³/3), with a randomized polynomial-time construction. The displayed dimension is sufficient, not necessary.

We translate the squared-distance condition into a required neighbor margin and calculate its stated bound only as a non-applicability check for 3D. It supplies neither a bound for the actual learned head nor a guarantee for arbitrary unseen arrivals. A large sufficient k cannot prove that a specific finite population needs that many dimensions. No random-projection baseline or fit is purchased by this round.

## Bounded residual maps and their reference metric

Jens Behrmann, Will Grathwohl, Ricky T. Q. Chen, David Duvenaud and Joern-Henrik Jacobsen. **Invertible Residual Networks.** ICML 2019, PMLR 97:573–582. [Primary paper](https://proceedings.mlr.press/v97/behrmann19a/behrmann19a.pdf).

Rechecked section 2/Theorem 1, Algorithm 1, Lemma 2 and section 2.1. Contractive residual branches give invertibility and forward/inverse Lipschitz bounds; a finite power-iteration estimate can underestimate the required norm. Our round-three Gram audit and two-block constants are a specific construction based on that principle.

The present transfer is a finite competitor-count condition, with post-fit upper norm certificates used to tighten m and M. Its reference metric is the unchanged producer code u. This cannot be promoted to source-neighbor preservation without an additional source-to-u relation. Separate matrix norm products can remain loose when residual terms cancel, and a poor certificate does not imply a poor map.

## Numerical representations are part of the statement

Gal Mishne, Zhengchao Wan, Yusu Wang and Sheng Yang. **The Numerical Stability of Hyperbolic Representation Learning.** ICML 2023, PMLR 202. [Primary paper](https://proceedings.mlr.press/v202/mishne23a/mishne23a.pdf).

The round-one reading of sections 3–4.1, Theorem 4.2 and Remarks 4.1–4.3 remains the numerical basis: coordinate conventions and finite precision change the usable range of hyperbolic representations. We retain the tangent-input primitive and distinguish represented coordinates from an ideal manifold computation. The new FP32 tie counterexample is our elementary construction, not a reported paper result. A small synthetic/native tolerance check is not a uniform forward-error certificate for every future record.

## Frozen campaign evidence and independent work

Read [round4-brief.md](../../round4-brief.md), [context-update-0645.md](../../evidence/context-update-0645.md), [selection-policy.md](../../selection-policy.md), [admission-and-budget.md](../../admission-and-budget.md), [precision-and-scope.md](../../precision-and-scope.md), [learning-record-template.md](../../learning-record-template.md), the comparison/navigation contracts, and our frozen first/third-round specifications and reviews. The recent native studies separate larger fitted support, denser insertion anchors, filtering and newly fitted local geometry. Those results are not measurements of any M1 architecture.

Our independent contributions are the all-competitor interval rank test with fractional lower/upper bounds; the E/H contribution-weighted chart bound; the distinction between general metric gaps and exact all-prototype Euclidean cell radii; the finite-head residual condition; a bounded saved-output audit; and the revised allocation ordering. The [synthetic receipt](round4-checks-results.json) records a subsecond CPU reference exercise, not corpus prevalence, native qualification or a new trained-model result. No developing fourth-round peer work or review was read.
