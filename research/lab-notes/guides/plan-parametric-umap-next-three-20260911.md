# Three experiments after the sharpening pilots

**2026-09-11, second literature pass. Proposals only; no training allocation or launch.**

I recommend **verified collision repair, refreshed error-directed replay, and a local-scale kernel**. The first is my strongest bet for a visibly sharper fresh map; the second addresses stable updates; the third tests a different aspect of geometric fidelity at low implementation cost. I would cap the tranche at **6 GPU hours**, including preparation, unsuccessful attempts and scoring. Expected occupancy is roughly 3.5–5.5 hours after implementation, conditional on measured admission throughput. CPU implementation and evaluation can make elapsed time longer.

The first two were reserved in our previous review, not newly discovered algorithms. This pass supplies direct diagnostics that strengthen their case. ScaleMAP is new to our library. None is a promised breakthrough, and none needs another corpus embedding pass or a 100M graph.

## Why these, given the failures?

The [completed sharpening tranche](../logs/process/2026-09-11_sharpening-execution.md) spent 4.684 GPU hours. Gentler finishing gave small recall gains with uncertain tail improvements. Derivative preservation reduced its own auxiliary error while substantially damaging recall and movement. Adaptive neighborhoods lost recall against both fixed controls. These reject the tested recipes, not their entire method families.

An additional [CPU diagnostic](../logs/process/2026-09-11_next-pilots-diagnostic.json), with [reproduction code](../logs/process/2026-09-11_next-pilots-diagnostic.py), found:

| Observation | What it supports—and what it does not |
| --- | --- |
| On 2,000 training queries from the 300K DINO draw, 1,096/30,000 map-neighbor pairs (3.65%) are outside both approximate encoder-k60 lists and more than 1.25 times both endpoints' k60 distance away in encoder space | A measurable population of severe geometric collisions. This is a deliberately stricter rule than merely missing k15; it is not a semantic label or a 100M prevalence estimate. |
| None of these 1,096 pairs falls inside the current fog band's distance range using a full-draw radius proxy | The existing mid-distance fog weighting need not emphasize the tightest collisions. Actual training uses a batch-dependent radius; sampling frequency and real gradients still need measurement. |
| The largest-moving 5% at 35K contains 91–94% of DINO's eventual worst-moving 1% at 140K; Jina gives 84.5–91.5% | Instability often becomes observable early. This is a posthoc comparison of exposed confirmation rows, not permission to replay those rows or proof that nearby unseen examples will improve. |
| DINO training local RMS radii have p5=.386, median=.803, p95=1.066: a 2.76× p95/p5 range | There is local-scale variation for a scale-aware objective to use. It is a property of this sampled representation; density, semantics and sampling frequency are not interchangeable. |

## 1. Repair verified false map-neighbors

**Suggested card011 · Highest conviction for fresh-map sharpness · 2 GPU-hour cap.**

[LocalMAP](https://arxiv.org/html/2412.15426v1) dynamically adjusts local attraction and resamples nearby non-neighbors. Our experiment borrows only the local-negative idea. It preserves the fixed positive graph and adds independent encoder-distance checks. It is not a LocalMAP reproduction or a repeat of the failed default ParamRepulsor/narrow-window trials.

**Question:** does spending a small part of the existing negative-pair budget on known geometric collisions improve held-out inspection-budget recall?

Start all three branches from the completed card010 fixed15 head, with uniformly reset optimizers, the same fixed15 graph and 300K inputs. Use 60K additional successful updates, explicit constant LR=1e-4, identical batch/precision/background sampler, and no anchors or replay. This is a fresh-map quality refinement; it makes no stable-update promise. Preserve the unmodified start as a zero-cost reference.

1. **Ordinary continuation:** current sampler and loss.
2. **Verified random negatives:** replace 5% of negative slots with encoder-verified non-neighbors sampled without conditioning on map proximity, matched to treatment source-pair and encoder-distance-ratio bins.
3. **Verified collision negatives:** replace the same 5% with pairs among the 15 nearest map points, outside both encoder-k60 lists and with normalized encoder L2 distance >1.25×max(d60_i,d60_j).

Use only training rows. Precompute exact pair distances in bounded blocks; the existing high-recall ANN graph supplies candidate exclusions/radii, with a new exact-search panel checking false admissions. Preserve every positive edge. Refresh both added pools at 0/20K/40K, identically charging projection/search work to both branches. Generate random-pair controls for each branch's matched strata without using validation errors. Freeze eligibility, matching bins and no-candidate behavior before training. Require at least 20K unique eligible pairs and 1K per old source; otherwise stop, rather than weaken the distance rule. Keep >=95% of negative slots on the existing background path and preserve total pair count and loss weighting. The new slots must inherit the same negative scaling in both controls; do not accidentally treat them as an uncorrected second loss.

**Critical canary:** the loss includes `4*tanh(BCE/4)`. On the diagnosed collisions its derivative multiplier has median .285 and p5 .105. Mining is therefore not the same as giving uncapped strong gradients. Measure actual pair-force norms, parameter-gradient contributions, batch fog coverage and duplicate exposure under the production loss. Keep the cap unchanged in this experiment; a cap change would require its own control. Require finite nonzero gradients, correct endpoint identities and exact off-path behavior. If the mined-pair effect is numerically absent, stop before the full branches.

**Success:** collision branch gains >=.015 B250 with positive paired 95% CI versus BOTH trained controls and the unmodified start; B2000 loss <=.005; no cohort loses >.01 at either budget. Also require at least 20% fewer severe geometric false joins on a separate diagnostic query panel and no >.005 continuity decline. The original shared reference remains the primary retrieval instrument. Report the full budget curve, thumbnail comparisons and cluster/bridge diagnostics; separating unrelated points cannot come at the expense of their genuine neighbors.

**Cost:** three continuations extrapolate to ~0.83 training hours from card010's ~60 updates/s. Allow ~1.1–1.7 GPU hours including bounded mining, checks and scoring, capped at 2h. These are estimates for modified code, not measured throughput. A winner earns a separately budgeted 2M test; a small-panel appearance improvement alone does not.

## 2. Refresh replay around emerging coordinate errors

**Suggested card012 · Moderate conviction for stable updates · 2.5 GPU-hour cap.**

[MIR](https://papers.neurips.cc/paper_files/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html) selects memories by anticipated loss increase after a virtual update. We would use observed coordinate error for cheaper retrospective selection, explicitly not exact MIR. The new temporal diagnostic is the reason to try this now: the damaging tail often announces itself before the update finishes.

**Question:** does encountering vulnerable old examples repeatedly generalize better than equally expensive uniform refresh?

Use DINO first: original T0, the unchanged 2.4M final graph, original active-anchor split/radius, constant LR=1e-4, replay weight .02 and 819 replay rows/step. Train TWO matched 140K-update branches. Use the same original OUT bank initially, and refresh at 35K/70K/105K:

1. **Uniform refresh:** choose a new 200K bank uniformly within fixed source quotas.
2. **Error-directed refresh:** 100K uniformly selected rows plus 100K sampled without replacement from the highest-error 20% within each source, excluding the uniform half. The eligible residual stratum is large enough after exclusions; stop if it is not. Rank native squared student–original-teacher displacement; don't align on candidate rows.

Use one fixed 1M old-content candidate pool: the initial 200K OUT rows plus 800K additional eligible rows, balanced across the five old sources. Exclude the final graph, original evaluation reference/queries, all movement-confirmation IDs and the newly reserved confirmation cohort. Both arms project/score the same pool at each refresh, even though the uniform arm ignores the ranking. Teacher targets come once from ORIGINAL T0 on the exact stored inputs. Bank size, refresh cadence, replay coefficient, successful-step dose and sampling streams stay matched. Persist selected IDs, target/content hashes and sampler state at each transition; a resumed stage must use the same bank version. This needs a genuine step-based resumable checkpoint, not the existing inference-only snapshots.

**Success:** error-directed unseen p99 <=.70×uniform-refresh with paired p99-difference CI below zero; fraction moving >.05 does not increase. Old-content losses versus frozen must stay <=.005 mean/<=.01 worst cohort at B250/B2000. Arriving recall may lose no more than .005 versus either uniform refresh or the original anchored comparator; B250 gain over frozen must have a positive paired CI. Own-bank improvement without a disjoint-query benefit is a failure.

Keep deployment stricter and separate: mean native movement <=.01 and p99<=.05 in the original frame, alongside all quality guards. Report aligned movement too, fitted only on original training anchors. A fitted alignment is operationally relevant only if deployed as that same fixed transform. Do not call a 30% research improvement deployable.

**Cost:** matched ordinary updates previously occupied ~0.70h/arm. Two arms plus six pool scans, target generation and checks are estimated at 1.7–2.3 GPU hours, capped at 2.5h. A 1M×1536 fp16 candidate pool is ~3.1 GB on disk; stream it, do not add it to the graph or pin another corpus on the GPU. The Jina temporal signal is encouraging, but an analogous language run is a conditional next test, not silently included here.

## 3. Preserve local scale inside the existing kernel

**Suggested card013 · Moderate-to-low conviction, cheapest new mechanism · 1.5 GPU-hour cap.**

[ScaleMAP, May 2026](https://arxiv.org/html/2605.30597v1), replaces pairwise squared map distance with `d²/(r_i*r_j)`. Its benchmarks use nonparametric optimization and usually four times UMAP's epochs; tiny per-pair overhead is not proof of faster time-to-quality. We propose a binary-graph adaptation with the current neural head, not the paper's exact weighted-graph method.

**Question:** can retaining local encoder scale improve geometric fidelity without changing neighbors or sacrificing retrieval?

Use card010's same 300K full-D draw, fixed15 graph, original fresh initialization, current loss settings and explicit constant LR=.001. Three branches, 60K successful updates each, snapshots at 20K/40K/60K:

1. **Baseline:** existing kernel.
2. **Actual radii:** `r_i = sqrt(mean_j d_HD(i,j)^2)` over the existing 15 directed neighbors, divided by training p95. Evaluate the kernel on `d²/(r_i*r_j)` for BOTH positive and negative pairs.
3. **Shuffled radii:** same exact per-source radius distributions, randomly permuted among training rows within each source. Same normalization and all other operations.

The shuffled arm distinguishes location-specific scale information from a generic change in force magnitude or source weighting. Binary RMS deliberately matches our existing graph semantics; it differs from ScaleMAP's fuzzy-weighted radii. Keep the actual coordinate-based fog weights and tanh loss cap unchanged and report their interaction. Use autodiff through rescaled distance, with detached input radii. Do not paste a hand-derived coordinate-force formula into the neural optimizer.

Before training, require finite positive radii, inspect tails, and pin a numerical floor of 1e-6 after normalization; stop if >.1% needs that floor. Endpoint swaps must preserve pair loss; radius=1 must reproduce the baseline loss/gradient; an independent scalar calculation must match both attraction and repulsion. Bind the full radius array to the run and resume identity. Inference remains the same pointwise head: no radius or neighbor search is needed to project new points.

**Success:** at matched time, increase held-out Spearman correlation between encoder local RMS radius and map local RMS radius by >=.10 versus baseline, with positive paired-query interval; also establish a positive difference versus shuffled radii. Compute radii from each space's own fixed-k neighbor distances against the original common reference, with tie/self rules fixed. Retain B250/B2000 within .005 of baseline and every cohort within .01; require continuity and severe false-join diagnostics within .005. Report encoder-radius deciles as well as source cohorts. A higher density correlation with worse retrieval is a tradeoff, not promotion.

This is explicitly a **scale-fidelity screen**. It may be useful for honest map interpretation without increasing FFR. Encoder local radius is not intrinsic dimension, semantic density or a guaranteed measure of corpus abundance. Recheck any winner on a natural-mixture training draw before treating a source-balanced pilot's density as a production target. No claim that 2D can faithfully encode all original geometry.

**Cost:** three fresh heads extrapolate to ~0.83 training hours. Radii and permutation use existing arrays. Estimate 0.9–1.4 GPU hours with admission/scoring, capped at 1.5h; a 30K and 60K baseline evaluation allows honest time-to-quality context. Do not give only the new method extra epochs if the matched-dose result is poor.

## Shared evaluation, sequencing and resource contract

Run **collision repair → refreshed replay → local scale**, keeping the three hypotheses isolated. Proposed caps sum to **6h**. Implementation is CPU work until an owner-approved card and production preflight exist. This proposal does not recycle the unused prior tranche automatically. GPU remains intentionally idle.

Retain original full-D encoder k15 truth, original common reference/query IDs, fixed B250/B2000 and all original cohorts. Report equal-cohort and natural pool-weighted aggregates. FFR remains our local name for recall at an inspection budget, not semantic accuracy or a literature-standard acronym. Use unrounded values, paired source-stratified query bootstrap, stored per-query arrays and provenance. Bootstrap intervals reflect query variation within a trained trajectory, not independent training replication.

The previous confirmation sets are now exposed development data. **Never mine them.** Before selecting a candidate for promotion, reserve fresh queries excluded from the union of every graph, replay/mining/neighbor-support pool, plus the original evaluation reference. Score only the selected candidate against its frozen controls on that confirmation. Register the proposed thresholds and test definitions before training; any post-diagnostic amendment stays explicitly exploratory. If the three experiments produce multiple candidates, select one on development results before spending the confirmation set.

For fresh-map pilots, compare both matched successful updates and measured equal-time snapshots; preprocessing counts toward end-to-end cost. No change to architecture, positive weights, precision, grouping/reuse or LR beyond the declared intervention. Verify effective loaded LR, actual constant-rate summaries, initialization hashes and exact successful-step counts. Keep scoring separate from training completion and reject incomplete, stale or nonfinite results. A valid failed scientific gate is an honestly completed experiment.

Use one heavy GPU job under both existing shared locks, measured aggregate VRAM <30 GB and host RSS <48 GiB, bounded threads and streaming. Admit from steady-state throughput after setup, with preparation/failed attempts charged. Stop at the per-card cap; don't shrink dose or relax gates after seeing quality. Local galleries use existing thumbnails. No new encoder pass, 100M projection or larger training rung is part of these pilots.

The [second-pass review record](../logs/process/2026-09-11_second-literature-pass.md) documents sources screened, alternatives deferred and limits of the new evidence.
