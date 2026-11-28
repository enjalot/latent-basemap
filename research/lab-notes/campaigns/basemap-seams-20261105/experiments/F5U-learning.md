# F5U: the broad-budget loss is in outside-owner target recovery

**Complete and independently adopted by the manager.** The consumer author wrote the interpretation; the manager separately reviewed the source before execution and audited the completed claims against saved results. This is exploratory evidence, not confirmation. [Independent adoption](../reviews/F5U-manager-scientific-adoption-v2.json).

F5U explains the observed CHILD-versus-PARENT tradeoff without changing a map, target, rank, fit, or query. Across both sources and reference tiers, fine child conditioning improves recovery inside the query's native 64-way owner and reduces how much of that recovery is lost when search expands globally. Its global 1% deficit comes instead from recovering fewer targets outside that owner.

The word “foreign” below means outside the query's frozen native owner. It does not mean an irrelevant source neighbor or a training negative.

## What was tested

The complete roster pairs owned and global views of CHILD_SHARED128, the frozen parent-only SHARED128, and the corrected native TEACHER at levels 16 and 64, with 2M and 4M clean references. It contains 48 saved profiles, 24 paired-view cells, all six original budget labels, and 58 paired contrast records. All 6,656 exposed query rows per source are retained by role and native-support membership; the uncertainty population is the original 4,096 development families.

For each query, let Ro be owned-view recovery, Go the recovery of owned targets in global search, and Gf global recovery of outside-owner targets. Then global recovery Rg = Go + Gf, and expansion loss L = Ro − Go. The exact visibility accounting is Rg − Ro = Gf − L. With owned target mass O and outside-owner target mass F, total missed mass is (O − Ro) + L + (F − Gf). These ten registered components separate missing owned targets, expansion losses, and still-missed outside-owner targets. Source-target mass and map ties retain their original fractional weights and full denominator of 15.

These are paired views of the same coordinates. The nominal budget law is the same; actual clipping is retained. At OpenAlex fine level, the 1% owned budget is clipped for 750 of all 6,656 rows at each tier. This is not an assertion that actual owned/global candidate counts always match.

## What changed in the observed recovery

At the 1% budget, the paired CHILD−PARENT changes are:

| Source / references | Owned recovery Δ | Expansion loss Δ | Global owned-target recovery Δ | Outside-owner target recovery Δ | Total global recovery Δ |
|---|---:|---:|---:|---:|---:|
| OpenAlex 2M | +0.710 pp | −2.718 pp | +3.428 pp | −9.118 pp | −5.690 pp |
| OpenAlex 4M | +0.723 pp | −2.682 pp | +3.405 pp | −9.438 pp | −6.034 pp |
| MONET 2M | +0.410 pp | −1.919 pp | +2.329 pp | −6.715 pp | −4.386 pp |
| MONET 4M | +0.339 pp | −1.745 pp | +2.083 pp | −6.951 pp | −4.868 pp |

Each displayed component direction is resolved by its registered pointwise paired 95% interval. For example, OpenAlex 2M global owned-target recovery increases by 3.428 pp [3.169, 3.687], while outside-owner recovery falls by 9.118 pp [8.665, 9.567] in magnitude. MONET 2M has the corresponding +2.329 pp [2.072, 2.591] and −6.715 pp [−7.157, −6.281].

It would therefore be incorrect to say that more foreign competition destroys the local gain. The measured expansion penalty becomes smaller. The larger change is the lost recovery of source-neighbor targets belonging to other owners. This localizes the observed loss; it does not identify the training process that caused it.

At CHILD fine 1%, the remaining global missed mass is mostly outside-owner truth. On OpenAlex, the 2M/4M decomposition is 0.451/0.396 pp missed before expansion inside the owner, 0.744/0.719 pp lost to expansion, and 49.093/47.552 pp outside-owner truth still missed. On MONET it is 0.086/0.063 pp, 0.308/0.278 pp, and 32.645/31.720 pp. The fixed owned/foreign target masses are identical across arms: conditioning did not change coverage.

At B15 and B2000, the gains in globally recovered owned targets outweigh the outside-owner loss, so the total global CHILD gain remains positive. The fine global B15 gains are +0.482/+0.324 pp on OpenAlex and +0.630/+0.452 pp on MONET at 2M/4M. At B2000 they are +5.470/+7.152 pp and +4.541/+5.951 pp. The budget dependence is substantive.

## What the teacher and coarse controls add

At fine 1%, CHILD's outside-owner recovery is numerically close to the native teacher's: 5.137% versus 5.049% on OpenAlex 2M, and 1.657% versus 1.641% on MONET 2M. The parent-only student recovers 14.255% and 8.372%, respectively. This is a descriptive resemblance, not an equivalence test or evidence that any accidental student distortion is desirable.

The native teacher itself has the same practical broad-view weakness: its fine global 1% recovery is 49.121%/50.695% on OpenAlex and 66.470%/67.397% on MONET at 2M/4M, below its own coarse counterpart. Better copying of that target is therefore not sufficient to establish more useful global fine detail. The native fine-minus-coarse 1% differences resolve negatively at both tiers/sources. Tight B15 is more qualified: OpenAlex's +0.140/+0.116 pp intervals cross zero; MONET's −0.424 pp at 2M is resolved, while its −0.116 pp at 4M remains unresolved. This is a 3D teacher result, not a statement about every fine map or dimension.

Coarse child-conditioning effects are much smaller and source-specific. OpenAlex B2000 improves at both tiers; MONET's 2M interval is unresolved and its 4M improvement is small. All four coarse 1% global changes remain unresolved. This is not a uniform improvement or deterioration of the whole map.

## What growth changes

For fine CHILD, moving from 2M to 4M lowers B15 by 0.373 pp [0.282, 0.464] on OpenAlex and 1.147 pp [1.004, 1.294] on MONET, and lowers fixed B2000 by 4.945 pp [4.565, 5.326] and 5.685 pp [5.270, 6.104]. Yet the proportional 1% budget gains 1.621 pp [1.294, 1.940] and 0.977 pp [0.715, 1.240]. Coarse CHILD has the same fixed-budget versus proportional-budget direction. These are direct paired density intervals, not comparisons of marginal intervals.

The level and density interaction records are retained in full. They modify how much target mass lies inside an owner and how a fixed map ranks the current reference population; they do not prove that a changed map moved or that greater support during fitting would have the same effect.

## Certainty, populations, and limits

All 24 saved partition identities agree within 2.23e−16. The 58 paired point summaries reconcile with their registered linear combinations. All primary recovery/mass resample entries are finite. Original undefined conditional recovery and unreachable inverse counts remain in the result; they were not silently removed.

The 8,192 draws are the original paired family draws, with the original sorted family order and sample-column identities. Their pointwise intervals describe these fixed maps on exposed development families. The follow-up was selected after F5T outcomes; these are conditional exploratory findings, not a new promotion family or causal mediation analysis.

All 4,096 development rows are outside the native 262,144 teacher support. The fitted-A subgroup contains 123 such native members on OpenAlex and 138 on MONET; those descriptive strata must not be pooled into unseen generalization. MONET retains its inherited preprocessing exposure caveat. The teacher's native relational support and the students' 2M target-training exposure are different quantities.

Density comparisons change exact truth identities as well as competition and proportional budgets. They do not show map movement: the fixed coordinates are reused. The accounting also says nothing about natural arrival frequencies, arbitrary zoom, learned hierarchy/routing, or a common model across datasets.

## What this changes for research

The observation sharpens the next question: can a useful fine teacher recover cross-owner source relations without giving up the stronger local ordering, or is a different partition/display construction needed? The already admitted F5W support comparison addresses part of that teacher question. F5U does not justify a new fit or a blanket rejection of child conditioning.

Absolute tight quality and tails remain limiting. Fine CHILD global 4M B15 recovery is only 0.918% on OpenAlex and 2.271% on MONET. The earlier F5T zero-recovery and inverse-tail limitations still apply. This diagnostic adds an explanation of a tradeoff, not a new usable-map result.

The three F5U producer receipts consumed 9.454363 CPU seconds and zero GPU-stage seconds. Preparation and interpretation accounting are separate actual rows; the 300-second admission ceiling was a conservative transfer forecast, not measured spending.

## Evidence

- [Frozen F5U registration](../registrations/F5U-v1.json)
- [OpenAlex decomposition](/data2/latent-basemap-research/seams-20261105/target-category/openalex/result.json)
- [MONET decomposition](/data2/latent-basemap-research/seams-20261105/target-category/monet/result.json)
- [Complete roster](/data2/latent-basemap-research/seams-20261105/target-category/complete/result.json)
- [F5T scientific review](../reviews/F5T-complete-scientific-review-v1.json)
