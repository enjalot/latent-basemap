# Literature capsule: multiple maps t-SNE

**Paper:** *Visualizing non-metric similarities in multiple maps*. **Authors:** Laurens van der Maaten and Geoffrey Hinton. **Year/venue:** 2012, *Machine Learning* 87, 33–55; first published online December 17, 2011. **DOI:** 10.1007/s10994-011-5273-4. [Publisher record](https://link.springer.com/article/10.1007/s10994-011-5273-4); [primary author-hosted PDF](https://www.cs.toronto.edu/~hinton/absps/multimaps.pdf).

**Paper summary**

Multiple maps t-SNE fits several coordinate configurations to a supplied matrix of pairwise similarities. Every object has a location in every map and nonnegative importance weights that sum to one across maps. Its model affinity is

`q_ij = Z^(-1) sum_m pi_im pi_jm / (1 + ||y_im−y_jm||²)`,

where Z sums the numerator over all distinct ordered object pairs. The objective minimizes `KL(P||Q)` over both coordinates and importance weights. A pair can therefore receive strong affinity from one map despite separation elsewhere; the weights belong to individual objects, not whole maps.

The word-association visualization embeds 5,019 stimulus words in 40 two-dimensional maps using 2,000 gradient iterations. A separate comparison uses the 1,000 most frequent words. At k=1, three maps preserve more than half of the nearest-neighbor relations, while every reported aspect-maps comparator remains below 0.5. Crucially, this preservation metric ranks the **aggregated q_ij**, rather than neighbors in one selected coordinate view. The result supports complementary affinity representations of these fitted objects. It establishes neither unseen-record projection nor an automatic single-view decision rule. [Paper, §§3–4.3 and Fig. 3](https://www.cs.toronto.edu/~hinton/absps/multimaps.pdf).

**Our proposed transfer and its limits**

Our [round 2 proposal](round2-proposal.md) keeps a persistent 2D overview and three named, parametric 3D views within each fixed window. A new record's canonical input supplies its coordinates and a frozen utility regressor chooses one complete scene before loading. All references in that scene use the same view; neither coordinates nor cross-map affinities are averaged. Every view retains the same membership, so the experiment cannot improve its apparent recall by hiding difficult records.

This is a proposed extension, not the paper's demonstrated method. We must measure the actual selector against a fixed view, an independent bank and a matched wide single map. Oracle selection and candidate union are separate diagnostics. A favorable aggregate representation can still have no useful single-view choice, and the winning view can depend on reference density or information missing from the selector. Frozen functions establish persistent placement; they do not establish source-neighbor fidelity, seamless camera transitions, or a covering-space interpretation.

Checked against the primary paper and publisher record on October 30, 2026. Numerical claims above come from the paper's text; no values were estimated from plot pixels. No corpus, checkpoint or GPU work was performed, and frozen round 1/2 artifacts were preserved.
