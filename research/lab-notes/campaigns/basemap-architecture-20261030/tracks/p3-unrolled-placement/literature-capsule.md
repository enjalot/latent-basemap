# SMACOF: a descending stress objective is not a neighborhood guarantee

**Reference:** Jan de Leeuw and Patrick Mair (2009), *Multidimensional Scaling Using Majorization: SMACOF in R*. **Journal of Statistical Software**, 31(3), 1–30. [Primary article and PDF](https://www.jstatsoft.org/article/view/v031i03). DOI: [10.18637/jss.v031.i03](https://doi.org/10.18637/jss.v031.i03).

## Method and verified convergence statement

SMACOF minimizes weighted raw stress `σ(X)=Σ_(i<j) w_ij(δ_ij−||x_i−x_j||)²` over an n×p Euclidean configuration (equation4). Dissimilarity and weight matrices are symmetric, nonnegative and zero on the diagonal; the paper assumes a connected, or irreducible, weight graph. Let V be its weighted graph Laplacian. At configuration Z, construct B(Z) with off-diagonal entries `−w_ij δ_ij/d_ij(Z)` and diagonal entries making every row sum zero. A zero fitted distance uses ratio zero. Cauchy–Schwarz supplies a quadratic upper bound that equals stress at Z (equations11–12). Minimizing that bound gives the Guttman update `X_new=V†B(Z)Z`, with the pseudoinverse fixing translation through centering (equations13–14).

The verified inequality is `σ(X_new)≤Q(X_new|Z)≤Q(Z|Z)=σ(Z)`. Nonnegative stress therefore has a convergent, nonincreasing sequence of values. This does not alone establish convergence of configurations, uniqueness, a global minimum, or preservation of nearest neighbors. Rotations can leave every fitted distance unchanged. The paper also discusses linear convergence; this capsule does not promote that discussion into an unconditional rate bound. Local configuration convergence requires additional regularity and stability analysis. In particular, numerical stress stopping and a fixed iteration limit are different stopping rules, neither a certificate of source-neighbor fidelity.

## Transfer to our learned landmark field

Our [second-round proposal](round2-proposal.md) moves one35D state against128 fixed learned locations, rather than jointly optimizing an MDS configuration. Source-to-prototype ranges and affinities are inputs. A warm-state quadratic prior and smoothed ranges yield a separate majorizer, derived in [round2-math.md](round2-math.md). Exactly six damped updates traverse nested16/64/128 landmark sets; full finite differentiation trains the resulting pointwise map, whose last three coordinates are displayed.

Each update decreases **its own level's energy** in exact arithmetic. Changing level changes the objective. The state-radius bound does not imply contraction: our source-valid synthetic example decreases energy while reversing a correct near/far ordering. A zero-residual saddle can amplify warm-state perturbations. This is neither converged SMACOF nor a theorem that source neighbors survive projection. The empirical test is heldout displayed-coordinate retrieval against an information-matched static decoder, with the fixed source memory and every correction charged.

**Reading audit:** Checked the primary PDF's §2, equations1–2, and §3.1, equations4 and11–14. The convergence caveat is also informed by Jan de Leeuw's [*Convergence of SMACOF*, arXiv2407.12945v1 (2024)](https://arxiv.org/html/2407.12945v1), which treats rotational indeterminacy and local derivative conditions. No corpus, checkpoint or GPU work was performed for this capsule.
