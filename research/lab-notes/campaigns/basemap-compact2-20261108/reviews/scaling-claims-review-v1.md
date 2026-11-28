# Independent claims review: complete scaling ladder

Reviewed 2026-11-07 12:09 PM EST. **Decision: substantive claims supported; two wording amendments required before final disposition.** This is a claims-only review and does not affect the already admitted pair round.

Read `experiments/scaling-interpretation.md` against the saved scalar tables in `scaling-learning.md` and `reconstruction-learning.md`, with the previously reviewed selection record as context. Also read only the saved undefined-denominator scalar fields in both `summaries/ladder/{openalex,monet}/summary.json` files. No implementation, protected data, underlying arrays, fits or numerical recomputation were inspected or performed. This review checks interpretation of the supplied summaries, not execution correctness.

The selected and baseline B15, selected retention/B2000 and gap-closure intervals agree with the scaling table. P16_U16 is correctly described as the registered aggregate score winner on exposed development data, with no claim of universal or statistically established superiority. The close P16_U4 score and its higher MONET 4M B15 point are visible. Conditional pointwise family-bootstrap intervals do not correct this selection, address seed variation or supply independent confirmation.

The adjacent comparisons support the stated mixed pattern. P16_U16 minus P16_U4 true-B15 intervals cross zero in all four source/tier cells. At U4, P16 minus P4 has positive lower bounds for both B15 and retention in both MONET tiers, with the OpenAlex contrasts unresolved. At U16, both point changes are positive in all four cells, while both lower bounds are positive together only at 2M references. The complete table also preserves actual losses: for example, P4_U16 minus P4_U4 loses OpenAlex B15 at both reference tiers, and P16_U16 minus P16_U4 loses OpenAlex B2000 at both tiers. These are not a uniform-success result.

The reported small baseline-relative B15 gap closures support “does not close most of the gap.” Paired bootstrap ratios are the registered estimand; a ratio interval is not a causal decomposition or a ratio of separately computed confidence limits. The saved `gaps[<arm>-l64-global-<tier>].baseline_gap_closed.undefined_bootstrap_denominators` scalar is zero for every reported fine/global cell in both source summaries, supporting the statement that no denominator was nonpositive. No ratios or bootstrap samples were recomputed.

The fine-head MSE entries agree with the reconstruction table. The much larger decrease in all-A error than in development error supports a descriptive generalization-gap observation under this recipe. The text correctly separates original-conditioned diagnostic MSE from learned-routing product quality, acknowledges row weighting versus the parent-sum fitting objective, and avoids an irreducible-noise or unique-cause claim. The large relative vector-error summaries and low route-correct-query B15 do not identify routing causally because reference routing can still differ. Product source-neighbor independence is a supplied request-contract claim, not independently rerun here.

Required text amendments:

1. Before the first quality table, explicitly identify **fine level 64, global view, development panel**, and say recovery/retention percentages use fixed mass 15. The companion learning page has this scope, but the interpretation should stand alone.
2. Bound the capacity-versus-length conclusion to the observed ladder. Replace “Longer training is therefore not a substitute for capacity” with “Longer training did not erase the observed width advantages in this ladder,” or equivalent. Describe diminishing returns as an observed pattern, especially at the largest width; unresolved final-step intervals do not establish equivalence, a plateau or a formal capacity-by-horizon interaction. The existing statement that length also stretches the cosine schedule should remain.

No changes to numerical records, selection or the admitted continuation recipe are requested. This review does not consider or authorize an adaptive launch.

## Final disposition after precision edits

2026-11-07 12:10 PM EST. **PASS.** The interpretation now states fine level 64/global/development scope and distinguishes target-mass-15 percentages from gap-closure percentages. It bounds the width-versus-length conclusion to this ladder and labels diminishing returns as descriptive, without an equivalence or formal plateau claim. The saved zero undefined-denominator counts were read directly as scalar metadata, as recorded above. No further scientific wording correction is required. This final claims disposition supersedes the initial conditional wording decision; it grants no additional experiment admission.
