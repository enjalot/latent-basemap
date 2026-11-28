# M3 round 4 preserved clarification

October30,2026. The recommendation remains **defer hierarchy GPU fits**. The selected D0 analysis has zero GPU-stage hours and zero fits. The frozen [proposal](round4-proposal.md), [math](round4-math.md), [sources](round4-sources.md), [recipe](round4-recipe.json), fixtures and manifest remain unchanged. This clarification narrows one statement about transfer assumptions; it does not alter the concrete balanced64-to8 candidate, the half-step control, the source-valid failure, the costs or any earlier-round recipe.

The independent review's optional strengthening is accepted. In the original math note, Section4 says loss of orthonormal columns changes the eigenvalue bounds “used in the two-trial rule.” That wording overstates the safeguard's dependence on orthonormality. The following derivation supersedes that implication.

For any **full-column-rank P with tied restriction P^T**, let H be the fine Hessian satisfying I≤H≤3I, C=P^T H P, r=P^T G, e=C^−1r and d=−Pe. Then C is SPD, and

`D = r^T C^−1r = e^T C e = d^T H d >= ||d||²`,

`G^T d = -D`.

Consequently

`E(z+alpha d) <= E(z)-alpha D+(3/2)alpha²D`.

The same positivity cap and at most one halving satisfy the registered Armijo condition with constant1/4: the second alpha is at most1/2. **Neither this descent argument nor the two-trial bound requires orthonormal columns.** If d=0 the correction is skipped; a zero feasible alpha yields no correction.

Orthonormality is needed for the particular numerical statement **I≤C≤3I**. Without it, the correct bound is

`P^T P <= C <= 3 P^T P`.

Thus the conditioning of C can also reflect a poorly conditioned basis. This concerns the stability of the represented coarse solve, not failure of the exact-arithmetic descent proof. Rank loss still makes C singular. Untied restriction still admits the preserved ascent counterexample.

Mass preservation also extends to a full-rank tied P that contains the constant vector. If 1=P c and H1=1, then

`1^T d = 1^T H d = c^T P^T H(-Pe) = -c^T C e = -c^T r = -1^T G = 0`,

provided z,p have equal mass. If the constant direction is absent, this proof does not apply. None of these extensions makes an unguarded correction nonnegative; the preserved source-valid example still requires a nearly zero step. No learned transfer or different coarse basis is introduced into the actual candidate.

The stronger flat step and deferred hierarchy decision survive. The concrete candidate uses the same frozen orthonormal group indicator P, with I≤C≤3I, at most seven edge passes as originally specified, same-information F7/A2 comparisons, and unchanged serving API. Production FP32 behavior, differentiating the selected finite branch, complete memory/latency, useful source geometry and coarse residual capture remain unqualified. A valid internal descent statement supplies none of those results.
