# Architecture research brief

## Objective and authority

The owner requests eight Astra researchers, four plausible approaches and four creative moonshots, each independently studying a different architecture for latent-basemap. Investigate literature and mathematics deeply, sketch implementable models, then submit each to an independent adversarial reviewer and revise it. Repeat useful research/review cycles over **02:40:17–10:40:17 UTC on October 30, 2026**. The final program has **48 GPU-stage hours total**, for future execution. No GPU work is authorized in this research session.

The motivating proposal is to put better higher-dimensional coarse placement inside the network, allowing better reusable windows and 2D/3D placement. Attention is explicitly in scope. Search broadly, while explaining the actual mechanism and assumptions rather than treating complexity as a benefit by itself.

## Current goal and evidence

The desired output remains useful persistent **2D/3D maps of large unseen populations from limited training support**. The owner reopened reusable windows on October 29. Distinguish:

- F: a frozen pointwise global map, independent of batch composition, insertion order and other corpus records;
- A: frozen named charts/windows, router and frame/transition rules, with their actual placement dependencies and state costs disclosed;
- T: arrival-batch optimization or updated geometry, a diagnostic with a different serving contract.

Higher-dimensional codes are architectural internals or diagnostics here. Do not replace the goal with compact retrieval, query-time source reranking or newly optimized layouts. Source graphs derived from existing embeddings are allowed as research/training information; no new semantic graph dataset or external corpus is requested.

Read these local sources yourself; logs and latest dated results supersede older planning:

1. `/home/enjalot/code/latent-labs/AGENTS.md`.
2. `research/campaigns/basemap-universality-capacity/goal-alignment-2026-10-29.md` and `batch2/hierarchy-plan.md` (later window amendment governs).
3. `research/campaigns/basemap-universality-capacity/checkin-review-2026-10-29.md`, `batch2/report.md`, `batch2/hierarchy-atlas-report.md`, `batch2/hierarchy-window-report.md`, `batch2/seam-report.md`, `batch2/insertion-performance.md`, and relevant newly completed reports.
4. `research/campaigns/basemap-design-space/round2/report.md` and `research/campaigns/basemap-design-space/depth-review.md`.
5. `guides/basemap-exploration-evaluation.md`, `guides/plan-basemap-universality-capacity-20261027.md`, and `research/reviews/2026-10-19-basemap-benchmark-metric-review.md`.
6. Current model code: `/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py` and relevant trainer code, read-only.
7. Latest `logs/topics/basemap.md`, especially October 30's crowding/objective diagnostic.

Important existing observations to verify and interpret:

- Width improves some unseen quality, while the 47.21M-parameter MONET prefix developed a 307-record exact collision group from distinct inputs with an all-zero final ReLU. Model capacity, activation/optimization failure and output dimension are different axes.
- Native small-body 4M-trained 3D improves MONET clean1M B15 by about 3.237 percentage points under matched full work. Dense-reference outcomes and OpenAlex evidence must retain their exact current status.
- First-batch MONET 4M/medium 2D B250 falls from about 62.8% at clean1M references to 6.725% at 69.7M clean references. Reuse source truth and population definitions correctly.
- Recent CPU-only fitted-window tests found d−1-kernel t-SNE much better in 32D than 2D, while the tested UMAP barely used extra dimensions. These are transductive, bounded OpenAlex panels, not new neural generalization evidence or a proven 2D impossibility theorem.
- Local teachers can have incompatible global frames/targets. Round 2 students approach coordinate-error floors while still producing poor source neighborhoods; averaging coordinates is not a solution by default.
- Previous expert/chart negatives concern a short specific recipe, not all chart architectures. New proposals must change a causal assumption or serving contract, not merely repeat the failed setup with more experts.
- Batch2 controls separate whole-map, unchanged-coordinate filtering, restricted insertion anchors and new local geometry. Full-source coverage can cap every window's recall. Report routing exclusion and within-window distortion separately.

## Required independent proposal

Own only your assigned track directory. Before your first submission, do not read other researchers' drafts. Write an original `round1-proposal.md` with supporting `sources.json` or `sources.md`, `math.md` and optional tiny CPU sketches. Preserve originals when revising; use round-specific files.

Each proposal must include:

1. A concrete architecture and inference API. Specify x/input width, hidden coordinate spaces, window/scale state, outputs, what is learned and what freezes, and whether arbitrary query batches change a point's location.
2. At least one minimal version and one more ambitious version. Give tensor shapes, parameter/state bytes, FLOP and asymptotic costs, and pseudocode sufficient to implement. Explain how higher-dimensional internal geometry actually affects 2D/3D output or window choice.
3. Primary-source literature with precise sections/equations where possible. Read the sources, not just search snippets. Distinguish the source's established result, your adaptation and assumptions. Prefer depth on 5–10 relevant primary works over a large citation list. Include relevant negative/countervailing results.
4. A mathematical account of the mechanism: objective, gradients or optimality/approximation conditions, stability and identifiability, plus an explicit counterexample or failure construction. Do not claim that hidden dimension removes all 2D neighborhood obstructions.
5. A comparison with our measured failure modes. Identify what this changes, what it leaves unresolved, and what would falsify the claimed improvement. Retain fitted/unseen distinctions and inherited encoder/PCA exposure.
6. A diagnostic sketch that can run on CPU if worthwhile: synthetic examples, algebraic parameter counts, derivative checks, batch/order invariance or a small counterexample. Label synthetic outcomes as such; do not imply a trained corpus result.
7. A future GPU experiment card with matched controls, meaningful unique supervision/work, direct source truth, candidate budgets/tails, seam/window coverage, full serving cost and scope of uncertainty. Propose a 1–3 hour initial test and a 3–6 hour deeper version where feasible; explain how it competes for a portfolio total of 48 GPU-stage hours. Forecasts are not measurements.
8. A strong adversarial case against your own idea, including the simplest baseline that might explain away its benefit, and a next discriminating comparison.

Do not select only a favorable B15 score. Use the existing evaluation framework to separate validity, mechanism, utility and promotion. A negative cheap screen only rejects the tested intervention at its tested depth. A tiny toy proves no corpus-level gain. Explain when the proposed 48-hour study would remain inconclusive.

## Research and compute discipline

Browse primary papers and official implementations. Tools and internet are available. Do not call CUDA, MPS or any GPU tool, load large trained heads, project corpus data, rebuild source neighbors, run training, inspect protected numerical reserves or modify current queues. No resource lease is needed for this literature/design work.

If running a small CPU sketch, explicitly use `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`; keep PyTorch on CPU with one thread if it is used. Use nice 19, at most one CPU worker per researcher, under 512 MiB memory, and short bounded jobs. Do not repeat the recent BLAS-oversubscription incident. Pure Python/NumPy arithmetic is usually enough. No large downloads, new datasets or package installs without a concrete need. Keep all new artifacts in your track; root disk only for these small documents/sketches.

Do not edit shared indexes, logs, numbered literature notes, runtime code, another track or reviewer files. The coordinator integrates and deduplicates sources later. Do not spawn your own subagents; the coordinator will create the independent reviewers after submissions.

When ready, send the coordinator the proposal path and a compact account of the mechanism, strongest objection and next test. Finish the research turn so a reviewer can inspect the frozen proposal. You will receive review feedback and another research turn. The overall eight-hour session continues even if your first proposal finishes early.

## Reviewer expectations

For revision and review freshness, also read the coordinator's [03:36 context update](evidence/context-update-0336.md), which separates the neural overview from the native atlas overview and records newly completed native3D detail evidence. It contains factual context only, not another researcher's proposal.

An adversarial reviewer independently checks primary sources, mathematics, hidden query-time dependencies, information leakage, uncounted state/work, target consistency and whether the experiments can discriminate the explanation. Write severity-ranked objections, an explicit counterexample when possible, corrections and the minimum useful experiment. Identify promising parts as well as failures. Demand a real response to objections rather than cosmetic edits. The researcher then revises and records accepted, rebutted and unresolved points.
