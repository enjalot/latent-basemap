# F4 design critique

**Yes: this is a useful practical comparison despite the scaling and optimizer coupling.** It asks whether one shared function can retain the bank's local detail under the same owner-event exposure, at two parameter budgets. It does not isolate capacity as the sole cause of a difference. The corrected [proposal](/home/enjalot/code/latent-labs/research/campaigns/basemap-seams-20261105/experiments/F4-proposal.md), SHA `18eb55bfd4e81b623141787941abf1ac5690f8fbdc998eaea4d6f0061b8a636f`, is scientifically coherent as a prospective design. No fit or prefix is admitted by this review.

The counts are correct. For the biased MLP1792→w→w→d,
`P(w,d)=w²+(1794+d)w+d`.

| Output | Width128 | Sixteen-head bank | Width1281 | Wide minus bank |
| --- | ---: | ---: | ---: | ---: |
| 2D | 246,274 | 3,940,384 | 3,941,639 | +0.03185% |
| 3D | 246,403 | 3,942,448 | 3,942,921 | +0.01200% |

Sixteen streams ×16,384 steps give262,144 owner packs. Each contains256 seven-slot records, yielding **469,762,048 packed input-row occurrences**,67,108,864 positive pairs and335,544,320 negative pairs. Counting each anchor again for every pair would instead give805,306,368 pair-endpoint incidences. Neither count is distinct row/family exposure.

The shared map is genuinely owner-independent: frozen overview plus one constant-scale residual. Merely sharing `LocalBank.heads` would still multiply the residual by owner radius. The proposal correctly keeps that radius in the loss alone. Its common scale is a legitimate frozen convention, while the disclosed `fixed_scale/r_j` gain means equal owner weighting does not equalize gradient influence. Output-weight scaling corrects the final-layer fan-in convention; it does not guarantee identical nonlinear initial functions or exact residual variance across widths. The proposed training-only variance descriptor is sufficient for that limited claim.

The mixed-owner update is also coherent. Every flat parameter receives16,384 shared steps, while every bank parameter receives16,384 steps from its own owner. The flat parameter sees sixteen streams at each step; averaging before shared clipping/Adam changes gradient interference and adaptation. That is part of the shared-function recipe. **No extra serial-optimizer arm is necessary** to answer whether this practical replacement works. A failure would not identify insufficient capacity separately from scaling or shared optimization.

The two widths answer different questions. Narrow-flat success would demonstrate useful sharing with one-sixteenth of the bank's resident decoder capacity. Wide-flat success alone would demonstrate a storage/active-compute tradeoff. Width1281 activates roughly sixteen times one local head's parameters; it is not a latency match. The same owner-only training events add no explicit cross-owner relation objective, so global weakness could also reflect relative-placement constraints rather than an inability to represent a useful global map.

Four wording ambiguities were corrected before outcomes: the packed-occurrence convention; unequal gradient influence; **raw common-frame L1** as the primary restricted incumbent with aligned L1 secondary; and global retrieval changing both competitors and reachable targets. Keep the proposed same-owner/cross-owner recovery split for attribution. Native local ranks must not silently stand in for the common-coordinate ranks.

Only the ordinary final recipe freeze remains: flat initialization seed/hidden-layer law, source-specific scale binding, fixed owner/reduction order, and named paired comparisons. Keep the original frozen feature/root arithmetic. If a conclusion concerns serving cost, include matched-boundary placement measurements or limit it to quality and stored parameters. These are definitions and claim boundaries, not a request for another control matrix.

Complete R2/F3/S2 evidence still determines whether to spend the time. No partial R2 outcomes were inspected. The eight actual narrow/wide prefixes must price the mixed-owner computation and all consumers; there is no measured full F4 cost yet. Preserve the full horizon, original populations and current tranche limits. This comparison neither demonstrates learned multiscale sharing nor supports promotion or family rejection.

Exact findings and historical proposal hashes are in [the JSON review](F4-design-critique-v1.json). Incremental measured CPU, including publication, is recorded once in [the accounting record](/data2/latent-basemap-research/seams-20261105/accounting/F4-design-critique-v1.json); no GPU work occurred. Model/tool/startup and final accounting-tail overhead are unmetered.
