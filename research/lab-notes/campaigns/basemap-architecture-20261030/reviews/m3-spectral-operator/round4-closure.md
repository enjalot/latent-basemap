# M3 round 4 clarification closure

**R4-1 is closed. The accepted outcome remains analysis complete, hierarchy fits deferred.** I read the preserved [clarification](../../tracks/m3-spectral-operator/round4-revised.md) and [response](../../tracks/m3-spectral-operator/round4-response.md) against the frozen [review](round4-review.md). Exact inputs and preservation checks are in the [closure manifest](round4-closure-manifest.json).

The clarification supplies the actual stronger argument: with full-column-rank P and tied restriction, C=PᵀHP is SPD and

`D=rᵀC⁻¹r=eᵀCe=dᵀHd≥||d||²`, with `Gᵀd=−D`.

This proves the same3-smoothness bound and Armijo acceptance after at most one halving, independently of orthonormality. The coefficient-system spectral statement is correctly generalized to `PᵀP≼C≼3PᵀP`. A poorly conditioned basis can harm numerical conditioning while leaving the exact correction invariant under an invertible basis change.

The added mass argument is also correct. If1=Pc and H1=1, then `1ᵀd=1ᵀHd=−cᵀCe=−cᵀr=−1ᵀG=0` when z and p have equal mass. Rank deficiency, untied restriction and absent constant direction retain their respective limitations. None of this removes the positivity cap or the demonstrated nearly inert feasible step.

The actual balanced orthonormal64-to8 basis, eta1/2 fine steps, candidate/F7/A2 controls, source producer, serving API, primitive counts and selected zero-GPU/zero-fit D0 card are unchanged. No new experiment is needed for this algebraic clarification, and no prior recipe is amended. The original proposal/math and all review artifacts remain preserved.

There are no remaining design objections to the bounded analysis. Production arithmetic and gradients, training memory/runtime, useful source geometry and any future hierarchy-fit comparison remain unqualified and unselected. Retain the stronger flat-step result and the constrained-correction failure; do not turn them into a corpus-performance or deployment claim. R2/R3/R1 retain their previously stated alternative questions and separate admission requirements.

Completed before the10:40:17UTC deadline using document/hash checks only for this closure; no GPU, corpus/model load, new graph or active-campaign change occurred.
