# Independent adversarial review instructions

The owner requests deep architectural research, independent adversarial review and a real researcher revision. Read the [common research brief](brief.md) and the assigned frozen proposal before reviewing. Review one track only initially; do not use other researchers' proposals as a substitute for independent reasoning. The [coordinator mathematical checks](coordinator-math.md) are hypotheses/checks you may challenge, not required conclusions.

This is a literature/design review. Do not use a GPU, load trained models or corpus data, inspect protected outcomes, change a campaign queue or spawn children. Follow the common brief's one-thread, low-priority CPU limits for any tiny synthetic verification. Own only `reviews/<assigned-track>/`. Preserve each round's files.

## Required review

Write `round1-review.md`, citing the reviewed proposal revision and source files. Produce a response that a researcher can act on:

1. State the actual computational proposal and its strongest plausible mechanism in plain language. Identify its map contract, all inference inputs and persistent state. Distinguish pointwise global output from named charts and updated layouts.
2. Independently read the primary sources supporting the crucial claims. Check at least two central claims against equations/assumptions in those sources. Record exact sections, URLs and the difference between the paper's result and the proposed adaptation. Identify secondary citations or sources you could not verify.
3. Check the main mathematics. Re-derive a key expression or give a small counterexample. Inspect dimension changes, normalization, gradients, inverse claims, graph extension, gauge/frame consistency and stability as relevant. A theorem about a different information setting is not a guarantee here.
4. Check tensor shapes, parameter counts, frozen state, training and inference complexity. Include support search, chart payload, preprocessing and construction. Label wall-time estimates as forecasts. Distinguish equal parameters, equal successful updates, equal distinct points/pairs and equal GPU time.
5. Test whether the architecture actually addresses a measured failure, rather than introducing another name for the existing MLP, a new loss, lookup table, smaller eligible population or transductive refit. Such changes can be valuable when explicitly tested; concealed changes cannot support the stated claim.
6. Audit the future experiment card: minimum meaningful controls, truth/role discipline, exposure and denominator, fixed-routing versus fixed-geometry comparison, collision/tail/seam metrics, uncertainty and null interpretation. Identify the smallest experiment that distinguishes the claim from its strongest simpler explanation.
7. Give severity-ranked objections with stable IDs (`R1`, `R2`, ...), concrete repair and the evidence that would close each objection. Separate a mathematical blocker, an invalid comparison, an implementation risk, a cost risk and an unresolved empirical assumption. Do not label an empirical unknown fatal merely because it is untested.
8. Recommend **repair then test**, **test the minimal form**, **defer pending prerequisite**, or **reject the specified mechanism**, with a reason. Family rejection needs a family-wide argument. Identify which useful part survives even if the main proposal fails.

Also provide a short handoff to the coordinator: strongest insight, most serious objection, minimum discriminating future test, and whether the proposed GPU costs fit a portfolio whose **entire budget is 48 GPU-stage hours**. The reviewer does not authorize execution or independently allocate all 48 hours.

## Researcher response and second check

The researcher will receive your review and write a preserved revision plus a response table with each objection marked accepted/repaired, rebutted with evidence, or unresolved. In a subsequent turn, inspect the actual changes and write `round1-closure.md`; do not accept a label without the change. Report remaining blockers and what the future numerical experiment can and cannot establish.

Further research rounds are expected during the eight-hour session. They may explore a different architecture within the same track, a discriminating synthetic construction, a source audit or a cross-track combination after first-round independence ends. Keep iteration history readable; more citations or document length alone are not progress.
