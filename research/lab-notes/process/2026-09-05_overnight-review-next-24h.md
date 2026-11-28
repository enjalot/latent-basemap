# Overnight basemap review and the next 24 GPU hours

**Machine:** gsv. **Reviewed:** 2026-09-05, approximately 11:15–11:30 UTC. **Status:** read-only research/queue review plus this note; no job starts, scheduling changes or messages to other agents. Current recommendations build on the [CLIP cost review](../../guides/plan-monet-clip-demo-cost.md).

## What changed the decision

The public demo now has a working large-pool projection and a measured path to the full MONET corpus. More projected points no longer require a meaningful training allocation. The next useful GPU hours should establish better visual quality, repeatability or adaptation to foreign imagery.

| Work | Previous allowance | Actual artifact |
| --- | --- | --- |
| Focused two-update MiniLM chain | 8h maximum including preparation/evaluation | 2.20h reported end-to-end, 00:02:45–02:14:42 UTC; S0 reused |
| 4M CLIP x4 champion | 4–6h training | **12,479s = 3.47h**, 675,550 updates |
| 2M CLIP 3D twin | Additional overnight work | **6,028s = 1.67h**, same training graph as 2D |
| 19,344,847-row projection | 15–60min allowance, explicitly unmeasured | **33.5s 2D, 32.4s 3D** |
| 103,816,750-row projection | Outside the previous local-pool budget | **200.7s / 215.9s / 200.9s** through 2M-2D / 2M-3D / 4M-2D |
| Full MONET CLIP complement | Separate download plan | 84,471,903 additional vectors local; full corpus coherent |

My earlier projection allowance was too conservative by roughly 27–111× for the numeric transform/write phase. It combined engineering uncertainty with runtime. Keep these separate from now on: **training hours, projection seconds/minutes, viewer/thumbnail/I/O elapsed time**. The eight-hour text slot was a maximum with readiness contingency, not eight hours of necessary training. The old CLIP training reference was also unusually slow in its later epochs; the clean new 4M timing is the better forecasting basis.

Verified a live pool pack manifest at `http://gsv.local:8802/chunks/monet-clip-basemap-pool-20260905a-512-stream/manifest.json`, the staging frontend at `http://gsv.local:5302/`, and the article at `http://gsv.local:5194/series-00-decision` (HTTP 200). The full-corpus coordinate artifacts are complete; this review did not verify a finished 104M thumbnail viewer. The complement thumbnail download remains active, and the viewer agent is working on streaming/LOD and interaction. Those are delivery tasks largely outside the training budget.

## Quality evidence worth using

Uniform persisted v2 rescoring is now available for 130 maps in `gsv:/data/latent-basemap/sandbox/d2-rescore-20260905.json`. Use these values instead of yesterday's legacy numbers:

| Model | Training rows | Output dimensions | Own-map v2 FFR |
| --- | ---: | ---: | ---: |
| MONET CLIP | 2,008,321 | 2 | 0.6895 |
| MONET CLIP | 2,008,321 | 3 | 0.7405 |
| MONET CLIP | 4,000,000 | 2 | 0.7120 |
| MONET SigLIP2 raw | 2,008,321 | 2 | 0.7711 |

The same-graph 2M comparison makes 3D a promising visual-quality lever. Do not directly rank 2M-3D against 4M-2D as a clean experiment: both dimensionality and training population change. Likewise, own-map scores at different N or in different encoder spaces have different reference populations and are not the same exam.

The common held-out 4M gate passed: internal score **0.5814 → 0.5870**, reception into each model's training map **0.6637 → 0.6923**, on 6,000 queries from a 200K test set outside the entire nested 4M draw. That is a modest internal gain (+0.0056), and a useful operational reception gain (+0.0286). It supports retaining 4M, but does not imply another doubling will produce the same increment.

The two-step text experiment persisted and reloaded MS0→MS1→MS2. It reports OOD gains +0.1226 and +0.0906 over frozen MS0, mean T0 movement 0.00995 of a fixed reference radius, and final holdout/active anchor displacement ratio 1.4591. This is concrete single-seed continuation evidence. The scoreboard does not contain every gate from the original broad plan: for example, the first update lacks an active/holdout split, and fresh-fit-relative reception and autonomous-trigger validation remain absent. Say the recorded focused checks passed, rather than that all proposed service validation is complete.

## Corrections that affect the next decision

1. **4M pool membership is still defined by the old 2M draw.** `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/fullcorpus_reception.py` builds `is_member` from random-2m IDs for every head. Its 4M report therefore labels ~1.992M training rows as pool-held-out. Define true 4M membership from its `pool_pos.npy`/IDs and rescore. The external 84.47M complement remains outside training; its result is still useful. The separate 4M regression gate uses a correctly held-out population and is not invalidated by this bug.
2. **Keep acceptance-neighborhood size explicit.** Full-corpus reception measures whether 15 high-dimensional neighbors in a reference training map fall inside a low-dimensional neighborhood containing 0.1% of that reference (about 2,008 versus 4,000 candidates). It does not say the 15 nearest 2D neighbors are 96% correct or that all 104M rows were individually scored. For a stronger 2M-vs-4M model comparison, score both heads against one common reference ID set and candidate budget, alongside the operational per-training-map score. The internal gate also includes self in both neighborhoods; its paired delta remains informative, but it is not the standard self-excluding v2 instrument. Repair and label this in the next evaluation receipt.
3. **British Library is a useful boundary probe, not yet proof that adaptation fixes it.** Under the 2M-2D model, BL reception is 0.5461 versus a pool-thumbnail control of 0.6358. Covers/embellishments are worse than medium pages/plates. But identical thumbnail processing does not establish that the thumbnail effect cancels across corpora; resolution, content, crop and encoder mismatch can interact. The stored-vector check reached cosine ~0.918, not identity. A small paired-original/thumbnail check would help attribute that difference; until then label the shared-thumbnail-pipeline comparison, not a pure corpus causal effect.
4. **Concentration is a diagnostic, not automatic collapse.** The reported BL mass in the top 1% of grid cells is 98.4% in 2D. A specialized corpus can correctly occupy little of a diverse map. Check within-BL neighborhood preservation, distinct examples and direct BL-trained/mixed-map reference behavior. The 3D scorer's occupancy function uses only x/y, ignoring z, so its “3D sink” score is a 2D marginal. Fix it before comparing volumetric concentration. The later disc cap at 2,000 also needs a versioned metric receipt before cross-head comparison.
5. **Longer-chain gain ratios confound chain age with corpus difficulty.** The draft proposes new code, non-English and domain corpora, and stops when consecutive gains decline. A difficult third corpus can have low gain even without prior updates. Retain fixed evaluation cohorts/truth, compare each cohort pre/post its own update, and add at least one branch from MS0 on the same final cumulative population/graph with the same final-step budget. Report this as a control for initialization/history, with different total historical compute explicit. A reverse-order or replicated matched-shift stream is a stronger later test. Verify the same MiniLM encoder/preprocessing for every tranche; D384 alone does not establish compatibility. CA in the text substrates refers to Community Archive tweets, not MONET Common Catalog; the draft/process log's naming should be corrected at its source.
6. **The UMAP noise experiment has a narrow role.** Current code runs two independent multithreaded `random_state=None` fits, not fixed-seed pairs. It measures run-to-run UMAP variation and includes all stochastic stages, not only optimizer noise. It is not a replicate of the neural chain. A single observed difference is not a statistical upper bound on noise, so subtracting it from a growth trajectory does not establish the claimed lower bound on causal growth movement. Report the comparison descriptively. [UMAP's reproducibility documentation](https://umap-learn.readthedocs.io/en/latest/reproducibility.html) explains the multithreading/reproducibility tradeoff.

These corrections do not undo the fast projection or the practical demo. They determine which stronger research statements are ready and which next experiments can answer them.

## Slated work at the review snapshot

- **Done:** 2M-2D/3D models, 4M-2D model and its gate, full-corpus projections for all three, BL encoding plus 2M-2D/3D scoring, focused text chain, D2 v2 rescore.
- **Active CPU/I/O:** thumbnail complement download; a 300K UMAP noise-floor canary; viewer streaming and UX work. The proposed 6.4M noise pair should depend on the canary estimate, not silently occupy a day of CPU/RAM.
- **Planned cleanup:** D3 disjoint probe reception and A5 complete provenance/receipts. Terminal notes say they are in preparation; this review did not find a final receipt certifying them complete.
- **Next intended GPU research:** longer text chain, with a draft for three further updates and ~3h estimate. The card remains a draft with unresolved tranche choices; no full longer-chain run artifact was present at inspection. Record actual dispatch/start separately from a terminal input or intended queue item.
- **Deferred:** BL-through-4M scoring after repeated CPU stalls, wider Jina flagship, full baseline campaign, NeoMME bridge. BL's 4M coordinates were produced in 3s; the unresolved part is scoring, not another embedding/training requirement.
- **Background filler:** Jina embedding drain (temporarily capped during validation). The GPU snapshot was idle at 0% / 930 MiB; the machine was doing CPU/I/O work, not a long image training job. A standing drain service is not proof that a useful next GPU experiment is executing.

## Recommended conditional 24-hour allocation

These are slot caps based on measured 3.47h 4M training and ~42-minute text updates, not promises that every new harness will be ready. CPU preparation can overlap. Do not automatically consume slack after a clear result.

| Maximum GPU allocation | Work | Decision it buys |
| ---: | --- | --- |
| **2h** | Correct membership/self-exclusion and common-reference evaluation; BL diagnostic canary and compatible-input checks; accelerate expensive truth searches in bounded batches | Which current result/model should be trusted and promoted? Much of this block is CPU work and may leave GPU time unused |
| **4h** | Extend text chain with frozen metrics and one matched-corpus/history control, using persisted MS2 | Can the deployed text state tolerate more arrivals; is a low gain attributable to history or the new cohort? |
| **4h** | One **4M CLIP 3D** x4 model, same 4M draw/graph and evaluation population | Does 3D's 2M quality improvement survive at 4M and improve the actual viewer? Estimate ~3.5h training |
| **4h** | One seed replicate of the image candidate chosen by common held-out quality plus navigation; reuse graph | Is the chosen demo model's gain stable enough to promote? |
| **6h** | Focused **image adaptation pilot** on MONET→British Library: frozen control, a small BL-only/direct reference if needed, one anchored update, withheld BL and MONET evaluation | Can adaptation recover useful foreign-image neighborhoods while preserving the existing map? This is currently unproven on images |
| **4h** | Reserve for a failed diagnostic, matched comparison, or extending the winning arm | Spend after results identify the bottleneck; otherwise release to useful backlog |
| **24h** | **Maximum** | No need to spend all of it to have a public preview |

For the BL pilot, freeze λ/config, image IDs, old-map anchors and holdouts before training; use source-normalized manifests and checkpoint/frame reloads. Require an improvement on held-out BL internal neighborhoods or reception **and** bounded old-MONET drift/quality loss. Moving BL points outward in the visualization alone does not pass. Report that one image update is one-step evidence; the longer text chain does not transfer its validation to images. If the canary says the input geometry already lacks the needed distinctions, stop and investigate the encoder/reference rather than forcing a bridge.

If the priority is **best-looking preview tomorrow**, keep 4M-3D plus one replicate, and route the saved hours to viewer/search/thumbnail work. If it is **the most distinctive research story**, favor the image-adaptation pilot plus the controlled longer text chain. If the present 20M viewer is already convincing, these are stronger reasons to spend GPU than increasing the image training population immediately.

A single 8M x4 image model is plausibly ~7h of training by linear extrapolation, plus graph/evaluation and canaries. It fits the day, but currently buys an unmeasured incremental quality gain; it does not unlock additional point count. I would run it only if corrected held-out/source diagnostics show a coverage problem that 4M-3D fails to solve. Likewise, postpone the roughly 16h remaining SigLIP2 encoding unless a matched user-facing comparison shows CLIP semantics are the limiting factor. Keep the Jina flagship separate from this image-preview decision.

## Receipt links

- Training: `gsv:/data/latent-basemap/sandbox/monet-random-clip-4m/champion-bs16k/summary.json`, `gsv:/data/latent-basemap/sandbox/monet-random-clip-2m-3d/champion-bs16k/summary.json`.
- Clean held-out draw/gate: `gsv:/data2/monet/random-clip-4m/manifest.json`, `gsv:/data/latent-basemap/sandbox/monet-random-clip-4m/gate-vs-2m.json`.
- Projection: `gsv:/data/latent-basemap/sandbox/monet-clip-fullpool-proj-20260905/manifest.json`; full corpus `gsv:/data/latent-basemap/sandbox/monet-clip-fullcorpus-proj-{2d,3d,4m}-20260905/manifest.json` and `reception-3way.json`.
- Chain: `gsv:/data/latent-basemap/sandbox/text-chain-focused-20260904/{chain-manifest,scoreboard,run-receipt}.json`.
- BL: `gsv:/data/latent-basemap/sandbox/bl-ood-20260905/score-2m-{2d,3d}.json`; relevant code `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/bl_project_score.py`.
- Source of planned work: read-only terminal captures of `basemap-overseer-cc`, `basemap-runner-cc`, `basemap-vis-cdx`; `gsv:/home/enjalot/code/latent-labs/guides/card-longer-text-chain.md`; active user services at inspection time.
