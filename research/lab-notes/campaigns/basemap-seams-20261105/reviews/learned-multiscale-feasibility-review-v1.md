# Learned multiscale sharing: feasibility and research value

A five-control **3D mechanism study with 2M student inputs and matched 2M/4M evaluation is worth a concrete costed proposal**. Existing artifacts do supply two genuinely different learned teacher functions. It is not yet a measured complete-path admission, and it should not displace S7. I recommend deferring the full 2D/3D expansion in this tranche. I do **not** recommend substituting the old 737,856-label/1M-reference experiment and presenting it as the current full-support comparison.

The useful question is whether conditioning one decoder on two learned levels preserves both target functions more efficiently than the four static/independent controls. That is narrower than demonstrating useful multiscale geometry, reliable unseen-point retrieval, or useful intermediate scales. A 3D-only registration can answer it honestly, as S5 answered a 3D-only question. Cheap scoring alone would not make it a worthwhile experiment.

Sources: [original five-control proposal](/home/enjalot/code/latent-labs/research/campaigns/basemap-universality-capacity/batch2/next-batch-proposal-2026-10-31.md), [program amendment](/home/enjalot/code/latent-labs/research/campaigns/basemap-architecture-20261030/program-amendment-20261031.md), [measured F4 findings](../experiments/F4-learning.md), [native teacher findings](/home/enjalot/code/latent-labs/research/campaigns/basemap-universality-capacity/batch2/finer-support.md), and [S7 cost reservation](/data2/latent-basemap-research/seams-20261105/reports/S7-admission-v1.json).

## Keep all five controls

| Arm | What it distinguishes |
| --- | --- |
| One static function used at both levels | Whether one output already suffices; it gets no level-specific output affine or normalization. |
| Two independent functions, each at the shared decoder's per-function width | Sharing/interference at comparable per-request capacity. |
| One decoder conditioned on a learned scale embedding | The proposed sharing mechanism. |
| A wider static function matched to the independent pair's total resident parameters | Whether aggregate capacity can replace level conditioning. |
| A narrower independent pair matched to the shared decoder's total resident parameters | Whether resident storage savings alone explain the comparison. |

Report exact active and resident counts, integer-width mismatch and measured work. Equal parameter counts do not equal compute. Preserve the original 32,768 **total balanced** updates and 16,384-total checkpoint: independent levels receive 16,384 and 8,192 updates respectively. Keep the same examples, level order and exposure law across arms. All five arms and both checkpoints matter; selecting the better output level would defeat the question.

A shared model that preserves both teachers as well as the independent pair at lower resident cost is evidence for compression/sharing in this recipe. If the independent models themselves cannot preserve the teachers, a shared-model failure cannot isolate harmful sharing. Neither result settles the technique family.

## Which teachers actually exist?

The exact strong native16 and native64 **3D** fits exist for both OpenAlex and MONET. Each used 262,144 native training-support points, 200 epochs, seed42 and its full-leaf negative pool. Their coordinate identities differ. The retained parent-frame records bind these exact fits, resolving the old proposal's parent-identity question. Proper rigid and positive-similarity frame choices both exist; one choice and a **single normalization across levels** still need to be frozen before new outcomes.

These are distinct learned functions, not two affine views of one function. They are not a pure scale intervention: chart partition, within-chart graphs, negative pools, optimizer work and coverage differ. F4 widths, O/OC/OCA, and the S5 anchor variants are not substitutes for these two resolution levels.

Retained coordinate/state files and coarse 737,856-row labels exist. This review checked their metadata and file presence, not array contents or large-file hashes. The inspected chain does not provide a complete fine-label bank on those same student IDs. Both levels' full 4M projection payloads were explicitly retired; retained 1M/query subsets and complete result summaries remain. Thus the old 4M quality summaries are evidence, but not reusable current projection caches. Reconstructing outputs from retained teachers is possible in principle and must carry its actual construction cost and current ID/arithmetic identity.

The old teacher quality is not a reason to presume a beneficial second scale. At 4M, native64 minus native16 B15 was only +0.078pp with an interval crossing zero on OpenAlex, while B2000 was −7.708pp [−9.036, −6.361]. These are the old population, query and owner-visibility definitions, not a comparison with current F4. They show why teacher fidelity and source usefulness must remain separate. Earlier broader-label students also improved over their predecessors while still substantially missing their teacher; fitting two targets is not a solved prerequisite.

## Three different scopes

| Scope | Student inputs / teacher fit support | Dimensions and reference tiers | Student profile cells |
| --- | --- | --- | ---: |
| Old SHARE proposal | 737,856 additional A1M inputs; 262,144 teacher-fit rows, total 1M information support | 3D; primary 1M | 40 |
| Useful scoped alternative | Exact existing 2M A student inputs; inherited 262,144-support teachers explicitly retained | 3D; matched 2M and 4M | 80 |
| Full current dimensional comparison | Exact 2M A student inputs; matched teachers must be specified | 2D and 3D; 2M and 4M | 160 |

Counts are five arms × two output levels × two checkpoints × two sources × reference tiers × dimensions. They precede teacher-fidelity work, teacher reference profiles and any separately required candidate view. Identical static coordinates may permit exact source-profile reuse if eligibility/truth also coincide; level-specific fidelity and all logical contrasts remain.

There is a material input distinction in the scoped alternative. Using all first 2M training inputs includes the 262,144 native-fit rows. Excluding those leaves only 1,737,856 student inputs. To claim **2M student inputs**, freeze how fitted-support targets are defined versus inserted-point targets, preserve their separate diagnostics, and use one declared teacher point-function policy. Training support is not expanded to 2M merely by querying a 262k teacher on 2M inputs. Reusing a current 2M trunk is another inherited information source and architecture choice, not an automatic identity match to the old projector. MONET PCA and unknown upstream encoder exposure remain disclosed; no protected roles are opened.

The full 2D/3D version additionally lacks an identified matched strong native64/262k **2D** teacher in this chain. Dropping z or substituting the older 65k-support fine2D fit silently changes the targets. Refitting teacher geometry at 2M would change the scientific question again, with new graphs, losses, negative populations and production costs.

## What the measured costs support

At the immutable S7 admission snapshot (2026-11-06 03:51:53 UTC), paid work plus all S7 task bounds, 1,800 CPU seconds of closeout and 180 seconds of publication/review reserve left **13,801.15 GPU seconds (3.834h)** and **67,358.97 CPU seconds (18.711h)**. Later metadata and any other commitments consume this dated headroom. This is not a fresh admission or permission to spend unused S7 bounds.

The old **4.478 GPU / 47.022 CPU hours** are prospective reservations, not measured lower bounds. They include ten 1,220-second fit envelopes, target construction and worker-count CPU multipliers. Their twenty scoring tasks would need to bundle both levels to cover forty logical cells; they cannot be read as twenty single-level profiles.

F4 actually used **2,138.742 GPU / 10,457.446 CPU seconds** across its 69 bound task receipts, excluding separately charged review metadata. Its eight fits/prefixes cost 2,020.607 GPU seconds; sixteen global 2M/4M profiles cost 5,526.775 CPU seconds. The 3D subset gives the following transparent **extrapolations, not new bounds**:

| Item | Illustrative cost | What is unresolved |
| --- | ---: | --- |
| Ten 3D fit units at 32,768 total updates | 1.81 GPUh using F4's mixed widths ×1.25; 2.46h if every unit costs the slowest observed 3D bank | New widths, batch size, objective and input/optimizer arithmetic are not F4. |
| Eighty 3D student profile cells | 9.80 CPUh using the eight actual F4 3D global scores ×10×1.25 | Teacher-neighbor fidelity, teacher profiles and other views are additional. |
| Eight current teacher/source-quality profiles | Roughly another 0.98 CPUh at the same profile rate | Teacher views and compatibility may differ; old 1M/4M results do not replace current 2M/4M evidence. |
| Extend coarse labels to 2M, construct fine2M labels and reconstruct all four 4M teacher projections | About 0.83 elapsed-stage hours under a linear transfer with ×1.25 | This is not measured new GPU/CPU accounting; loading, alignment, support-point semantics and fixed overhead can break linearity. |
| Full 160-cell 2D/3D student scoring | 19.19 CPUh with ×1.25, before training/fidelity/fixed paths | Already exceeds the dated CPU residual under this proxy; exact duplicate reuse could reduce it but cannot erase logical controls. |

Even exact reuse of both static arms would leave 128 unique source-profile cells in the full dimensional version: about 15.35 CPUh with the same multiplier, before its twenty fit units, missing 2D teacher, fidelity and fixed work. This is an extrapolation-based caution, not a mathematical impossibility result.

The teacher-construction illustration is grounded in saved observations: adding 541,248 coarse labels took 64.52/203.19 elapsed seconds; the four full4M teacher projections took 208.16/233.83 seconds on OpenAlex and 524.57/462.87 on MONET. The proposal would still need source reads, target-frame preparation, qualification, new student projections, both-level fidelity, uncertainty, finite boundaries, complete serving and archival/reporting work. These were part of the original comparison, not optional omissions.

For scale, the four old 262k native fits themselves took 214.55 elapsed seconds in total. Naively multiplying by 2M/262144 suggests about 0.46h for fitting alone, **not a bound**: graph construction, changed leaf sizes/negative work, source preparation and memory are unpriced. Current E1 3D 16-head banks used 796.23 GPU seconds including their prefixes, but they are different neural teachers and do not price a new native64 atlas. Neither number justifies calling new teacher production free.

The scoped 3D alternative therefore looks **plausible**, with approximately 2.64–3.29 GPUh in the fit-plus-target illustration and room for some fixed costs. CPU anchors also leave room, unlike the broad 160-cell proxy. The margin is not large enough to replace a complete measurement with optimistic scaling. Wall time must also preserve S7 and the original GPU-admission/numerical/report stops.

## Recommendation

Keep S7 and its complete consumers ahead of this work. S7 addresses the current map's missing cross-owner relational training more directly; F4 shows a shared function can be smoother while losing detail, and S5 shows freeing depth gives only limited, population-dependent recovery. A two-level approximation study asks a different, useful architectural question, but matching limited teachers does not repair that quality deficit by itself.

The **3D/2M/2M+4M five-control version** is the best scoped candidate if the manager wants a subsequent mechanism study. Do not reject it merely because it does not cover 2D. Before committing its full fits, the meaningful missing definitions are: exact two teacher point functions and common frame/normalization; exact 2M inputs and native-fit/inserted strata; all five widths/counts/init/loss/update laws; and the joint two-level fidelity/source-quality interpretation, views, uncertainty and complete measured costs. Those are scientific identity and feasibility questions, not a wrapper approval chain.

If those costs do not fit, or the intended claim requires already useful fine-level geometry rather than target approximation, **deferral is scientifically preferable to weakening the roster**. The result that would most increase this study's value is evidence that both fixed target levels provide distinct useful detail under the intended current views, with independent students able to preserve it. S7's outcome may instead strengthen the case for improving the target geometry/relational objective first. No new study, scope reduction, budget transfer or numerical admission is authorized by this advice.

Exact source, receipt and teacher metadata bindings and all arithmetic proxies are in the companion JSON. Only small metadata/source summaries and file presence were inspected; no arrays, models or protected outcomes were loaded. Actual metered review/publication CPU is charged once in the linked accounting record; model/tool/startup and final self-accounting overhead are unmetered, not zero.
