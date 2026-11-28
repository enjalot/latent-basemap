# Capacity and universality: completed batch review

**Recommendation superseded, October 29:** The owner reaffirmed frozen 2D/3D generalization as the goal. The completed results below remain valid; use the [goal reconciliation and revised next-batch priorities](goal-alignment-2026-10-29.md) instead of this page's dimension-ladder-first application recommendation and proposed roster.

Reviewed October 29, 2026, after the 9:03 a.m. Eastern deadline. [Campaign entry](README.md) · [Automatic deadline check-in](checkin-2026-10-29.md) · [Exact plan coverage](plan-coverage.md) · [Daily digest](daily-digest-checkin-2026-10-29.md)

**The clearest next investment is the dimension ladder.** At fixed small network body, 4M support and training schedule, native 16D improves neighborhood recovery in both spaces. Increasing 2D width further gives a mixed MONET result and little tight-budget benefit on OpenAlex. Neither result establishes a converged capacity limit or universality.

The durable runner closed at **October 29, 13:03:20 UTC / 9:03:20 a.m. Eastern**. Ten neural fits completed their common horizon; two large-network fits reached their registered shorter prefix. Both reusable native baselines, all 60 registered 2D density profiles, 14 multiscale profiles and 12 multiscale contrasts completed. Four OpenAlex 16D density profiles completed. These are exploratory results from one training stream and seed per cell. Confirmation remains sealed.

First-batch spending was **30.807 GPU-stage hours, 122.959 charged CPU-core hours, and 16.040 GiB retained storage**, below its 34/864/20 ceilings. Measured closed-stage CPU was 93.850 core hours; the charge also includes conservative failure and admission allowances. All campaign units were disabled, no process required a deadline intervention, and no outstanding reservation remains. The final audit passed across 649 specifications and 3,754 distinct artifact bindings. [Closed accounting](resource-accounting.md) · [Closure receipt](/data2/latent-basemap-research/universality-capacity-20261028/reports/resource-closure-v1.json)

**Does output dimension matter beyond network size?**

Here B15 means the fraction of the source's 15 nearest neighbors recovered within 15 map candidates; B250 and B2000 use larger candidate budgets. Each primary contrast pairs the same 4,096 development queries against the same clean 1M reference population. The table compares small-body 4M models at 650,874 successful updates.

| Space | 2D → 16D B15 | B15 change, percentage points [95% interval] | B250 change [95% interval] | B2000 change [95% interval] |
|---|---:|---:|---:|---:|
| MONET | 8.817% → 13.538% | +4.722 [4.318, 5.120] | +6.007 [5.365, 6.644] | +1.151 [0.680, 1.642] |
| OpenAlex | 2.682% → 6.906% | +4.224 [3.945, 4.491] | +10.526 [9.950, 11.097] | +3.275 [2.723, 3.830] |

The gains extend beyond means. Zero recovery at B15 falls by 14.111 points on MONET [12.451, 15.820 fewer] and 23.682 on OpenAlex [21.923, 25.440 fewer]. Mean candidates required for 90% recovery fall by 16,835 [13,431, 20,267 fewer] and 45,851 [41,715, 50,055 fewer], respectively. Source-distance excess also decreases in both. Yet 30.59% of MONET queries and 48.97% of OpenAlex queries still recover nothing at B15. [All budgets, tails and paired effects](comparison-report.md)

The output head adds 14,350 parameters, only 0.405% of the small 2D model. Fit time changes from 67.3 to 82.0 minutes on MONET and 67.1 to 70.6 on OpenAlex. Raw coordinate storage grows eightfold: 64 MB rather than 8 MB per million records, before search indexes. The same body, support, graph and optimization policy do not imply identical adaptive negative pairs. These are useful native retrieval coordinates; no 2D display or equal serving-cost claim follows.

All five registered small-panel neighborhood scales have positive mean recovery changes in both spaces, but OpenAlex's K64 interval crosses zero: its RNX change is +0.144 points [−0.271, +0.587]. The other four OpenAlex scales and all five MONET scales have positive conditional intervals. Gains are also not simply largest wherever estimated local dimension is highest. OpenAlex's high-minus-low local-dimension quartile interactions at B15 are negative across all six registered estimators; MONET varies with estimator scale and budget. Correlated support and source density remain alternative explanations. [Multiscale profiles](multiscale-report.md) · [All source-stratified effects](geometry-conditioned-report.md)

Conditional query-family intervals describe these fixed fits and reference populations, not fit variance or simultaneous guarantees. MONET still meets the registered continuing-improvement trigger; OpenAlex 16D does not, which is not proof of convergence. **The distinguishing next observation is matched 3D and 8D in both spaces:** whether most of the benefit appears with a few extra coordinates, and what remains at each budget and source stratum.

**Does more 2D capacity deliver a useful tradeoff?**

The width-4096 versus width-2048 comparison holds A1M support and the 323,102-update prefix of the common schedule fixed. It is a separate intervention from the 4M dimension comparison.

| Space | B15 change, pp [95% interval] | B250 change [95% interval] | B2000 change [95% interval] |
|---|---:|---:|---:|
| MONET | +0.810 [0.456, 1.167] | +1.559 [0.840, 2.239] | +0.205 [−0.339, 0.758] |
| OpenAlex | +0.080 [−0.101, 0.260] | +0.046 [−0.529, 0.591] | −1.242 [−1.885, −0.640] |

MONET's larger network improves tight retrieval and some inverse-budget tails, but loses intermediate-scale neighborhood preservation. OpenAlex's B15 interval lies within the registered ±0.5-point useful margin at this endpoint; B250 remains unresolved, B2000 worsens, and source-distance excess increases. The larger model has 47.2M rather than 12.6M parameters and costs about 4.7 fit hours just to reach this prefix. Unfinished large common horizons prevent a family-level rejection. [Width and scale evidence](multiscale-report.md)

A bounded diagnostic explains one specific MONET failure: 307 distinct canonical inputs collapse to one exact coordinate because every feature after the final up-projection ReLU is zero. The collision persists when unchanged inputs and weights are evaluated in FP64. Those same later-selected records had 122 distinct outputs at an earlier checkpoint. This locates the lost variation and its progression, but not its training cause. OpenAlex's large endpoint has no exact collisions among its clean 1M references. The failure is therefore not universal across these two fits. **A registered activation or optimization intervention would test a cause; simply increasing precision would not address the observed MONET mechanism.** [Collision census and layer traces](collision-diagnostic-report.md)

**Do improvements survive more competing records?**

All 2D density ladders completed. Their earlier conclusion remains: broad-budget width/support benefits can shrink substantially as the catalog grows, and fixed original targets must be distinguished from newly changing source neighbors. [Paired density effects](density-paired-report.md)

OpenAlex's new 16D comparison reaches 4M references. On clean references, its B250 advantage is +12.181 points [10.983, 13.386] for current source neighbors and +9.017 [8.073, 10.007] for the original 1M targets. On serving references the corresponding advantages are +11.986 and +9.082 points. Thus a substantial benefit survives this tested increase in competition, while fixed-target gains attenuate relative to 1M. These are 1,024-query CPU-path density comparisons, separate from the 4,096-query primary GPU-coordinate profiles.

MONET's density continuation was **not admitted**, including its nominal 1M tier. The implementation projected a serving prefix large enough to contain every selected clean reference. Because those clean records are spread across the inventory, even 1M clean references required a prefix of almost 92.7M serving records. The measured forecast exceeded the unchanged three-hour stage bound. OpenAlex similarly omitted its higher tiers under its two-hour bound. These omissions say nothing negative about 16D quality. **The next observation should use a separately qualified projection of the required row union, then repeat cost admission; full-catalog claims remain open.** [Forecasts and completed tiers](dimension-density-report.md)

**What did the native baseline and warnings teach us?**

Both native-UMAP-plus-insertion recipes now qualify. OpenAlex's original search failed exact reload parity. A calibration-only diagnosis found candidate omissions despite byte-identical index state. The separately registered wider search frontier passed five original and five restored selected-output checks, serialized-state parity, and both exact recall audits. The original failure remains charged and its gate was not relaxed. This establishes the tested replacement path, not guaranteed future determinism. [Qualification receipt](/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/native-insertion-wide-frontier-v3/index-roundtrip-retirement.json)

Native layouts fit in roughly 4–5 CPU wall minutes, but their reusable path needs a 3.099 GiB source index, preparation, search and insertion. Against the A1M medium neural recipe, B250 is lower by 13.836 points on MONET and 9.785 on OpenAlex. There is a useful tail exception: OpenAlex's mean budget for 90% recovery is **21,069 candidates lower** [16,094, 26,199 fewer], despite its poorer ordinary-budget recovery and greater source-distance excess. MONET's analogous tail worsens. These are recipe tradeoffs, not a pure architecture comparison: training work, negative sampling and inductive placement differ. [Complete profiles and costs](native-baseline-report.md)

Approximate nearest-support features preserve the displayed exact-feature warning AUCs in all four A1M cells. OpenAlex's returned candidates contain the exact nearest support record for all development queries; MONET misses two of 4,096. This reduces the evidence needed for the feature from a full scan to the qualified search path, but does not establish cheap cold serving or a reliable fallback. OpenAlex medium's retained half still has 62.7% zero B15 recovery. **A frozen routing policy with total state, latency, coverage and fallback quality would distinguish useful ordering from a useful service.** [Warning fidelity and all coverage profiles](approx-support-report.md)

**What did not run, and why?**

The optional two-space A1M negative-window pilot remains unexecuted. Core GPU work finished at 08:46:18 UTC. The latest registered pair-admission time was 08:56:20. Its 15-minute report hook created the readiness marker at 08:59:53, and admission ran at 09:00:09. GPU, CPU and storage checks passed; the complete pair then missed the fit-cutoff test by about four minutes. **This was an avoidable admission-timer delay, not budget exhaustion or evidence against the sampler hypothesis.** A completion-driven admission hook, with a deadline wake-up, is the operational fix for a future batch. The original gate and no-run result remain unchanged. [Admission record](/data2/latent-basemap-research/universality-capacity-20261028/reports/window1M-prefix-admission-v1.json)

The original medium-body sampler controls, full dimension ladder, controlled coverage/withheld-region fits, larger support sizes, and crossed draw/seed block remain unrun. The two small 16D controls do not complete the original medium-body U4 card. Similar coarse mixtures across reserved source blocks do not establish universal learned maps. Replication stays deferred under the owner's preference for exploratory ideas across datasets; robustness and confirmation claims remain unavailable. [Complete dispositions](plan-coverage.md)

**Proposed next batch — not started**

I recommend a fresh **24-hour batch with ceilings of 12 GPU-stage hours, 180 CPU-core hours and 6 GiB additional storage**, local only. This is a proposed new allocation, not an amendment of the closed batch or an authorization to execute. Recheck both 60 GiB free-space floors before admission; current space makes per-volume placement important.

| Priority | Fixed initial investigation | Expected information and cost basis |
|---|---|---|
| 1 | Small-body A4M native d3 and d8 in both spaces; four full fits, reusing the existing d2/d16 controls. Freeze support, graph, schedule, initialization controls and all profiles before outcomes. | Locate the useful dimension/cost tradeoff. Existing small d16 stages take 1.21–1.46 GPU hours. Four fits with 25% headroom on the slower stage reserve about 7.4 hours, plus at most 0.4 for projections and separately charged CPU evaluation. |
| 2 | Carry forward the registered two-space A1M window250k→500k Wshort question under new batch identities; use completion-driven admission. | Test whether the sampling-window policy matters without adding data. The registered complete-pair bound is 2.106 GPU-stage hours and 19 CPU-core hours. This pilot does not replace the original full-horizon 2M/4M sampler control. |
| 3 | Qualify selective row-union projection against retained coordinates and source identities; complete missing 16D density tiers in increasing order after a new cost-only pilot. | Separate competitor density from the previous projection inefficiency. No new fit; allow at most eight CPU-stage wall hours with eight numerical cores, including pilot and evaluation. Larger tiers require their complete forecast to fit; otherwise preserve an explicit unresolved disposition. |

The numerical fit/projection bounds total about 9.9 GPU hours before the proposed diagnostic reserve. The CPU ceiling covers the density block, fit controllers, exact profiles, comparisons and closeout. Stop admitting fits at least two hours before the new deadline and ordinary work thirty minutes before it. No seed sweep, new data, confirmation opening, or unconditional full-catalog promise is included.

I would defer automatic long continuation of both large networks: their measured remaining halves would consume roughly another 9.6 fit hours and crowd out the independent questions above. A MONET collapse intervention is a distinct promising follow-up, around 4.8 GPU hours per fresh large Wshort recipe before evaluation. Shared-anchor and coverage interventions remain useful alternatives when stability or support policy becomes the priority. None is scientifically rejected.

This review uses already completed evidence. No experiment ran after the deadline. Before editorial updates, all 95 documents bound by the automatic closeout were preserved byte-for-byte in a [closed-document archive](/data2/latent-basemap-research/universality-capacity-20261028/post-closeout/review-20261029-v1/closed-document-archive-v1.json). Numerical receipts, original gates, the deadline snapshot and first-batch charges are unchanged; post-closeout report work is recorded separately.
