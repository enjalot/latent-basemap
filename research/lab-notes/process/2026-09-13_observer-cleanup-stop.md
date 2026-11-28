# Exposure observer counts gradient cleanup as a second batch

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/cards086-088-observer-stop-root-review.json`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card088-gpu.log`

At 18:13 UTC Card088 stopped during original15 production, after both 500/3500-step preflights and joint admission passed. The production stage occupied 109.8655 seconds; cumulative card accounting is 1813.9974 seconds against the unchanged 4800-second cap. This is an implementation stop, not a quality result.

The traceback reaches the nonfinite-gradient cleanup in core.py:2708. That branch calls optimizer.zero_grad again for the same attempted batch. The external observer increments attempted exposure on every zero_grad call, then asserts equality with the core attempted-batch count. The second clear incorrectly increments the observer and triggers the assertion. Earlier successful-step canaries/preflights did not establish this real cleanup route.

Root found the same observer in Card086's reciprocal-CDF revision and withdrew its newly frozen release before any GPU launch. The independent full-array CPU CDF audit remains PASS14; actual CUDA compatibility is still untested. Card086 retains 208.2400 seconds of prior charged attempts and its 3600/1600-second caps.

The runner is assigned isolated repairs for both observers, with real core nonfinite-gradient and nonfinite-loss cleanup controls, exact attempted/successful/skip and tail/support accounting, off-path state parity and resume checks. No dose, sampler, loss or scientific gate is changed. Previous sources, receipts and failed attempts remain preserved. Root must review the repair and measured admission before training resumes. A necessary CPU correctness pause was recorded with a 12-minute expiry; the persistent watcher remains active.

## 18:19 UTC — Card089 dependency review

The delayed 17:08 readiness notice is superseded by the 17:16 revision (commit 1b04e95, runtime f5740254). Root verified the current protocol and receipt hashes and reran all 18 quality-gate controls successfully. Both implementation and quality protocols already exist; the older notice's missing-protocol statement is stale.

Card089 contains the same repeated-zero_grad observer defect. It remains unadmitted pending that repair, a completed canonical Card086 all_one baseline, refreshed baseline/runtime/CDF compatibility and actual-device/full-dose admission. The synthetic 512-node observed fractions remain separate from full-2M stored-weight expectations. Runner was notified without changing priority away from the Card086/088 repairs.

## 18:24 UTC — Bounded recovery resource decision and parallel scoring preparation

The runner reproduced the failed observer on CPU and delivered a per-selected-batch counting fix. Root reviewed the diff and requires a forced cleanup through the actual fit path, in addition to the CPU core-order fixture, before GPU production. No training has resumed.

The old Card088 cap cannot cover a complete revalidation and matched retry at prior measured costs: 2986.0026 seconds remain, previous arm estimates consume2819.0016, and canary plus preflights alone cost323.1912. Root prospectively permits5400 total/2100 per arm, with1800 shared preparation and1500 graph stage unchanged, retaining all1813.9974 spent seconds. This600-second engineering allowance is within the existing owner window; actual-runtime joint admission still decides whether the complete dose fits. No scientific gate or training dose changes.

Meanwhile root prepared unadmitted Card089 CPU scorer/auditor sources. Projection and secondary-bootstrap functions remain source-identical to the prior common-instrument scorer; the independent audit now includes both conjunctive reciprocal primary comparisons. Canonical baseline evidence must be frozen before any model forward. Only syntax/static checks have run on these new sources; full integration review awaits the repaired runtime and completed baseline.

## 18:47 UTC — Actual device fault injection stops before production

The isolated repair at commit e73aa54 was frozen, pushed and released at18:42 for device validation before any production. Its actual fit canary reached the intended finite-loss/nonfinite-gradient cleanup successfully, but the second injected fault did not reach the required nonfinite-loss branch. The test corrupted model outputs; existing core probability sanitization converted those outputs to finite BCE inputs, leaving another gradient-overflow skip. Actual counters were2 AMP skips and0 nonfinite-loss skips instead of1/1. The canary correctly rejected that mismatch.

Root withdrew and archived both releases. The current stage cost34.3178 seconds; preparation/controller costs bring cumulative Card086 spend to259.9659 seconds. The3600 total/1600 per-arm caps and all scientific gates remain unchanged. No production arm or quality result exists. The runner is correcting only the canary injection on an isolated copy, targeting the loss after probability sanitization; renewed actual-device branch/state proof and measured admission remain mandatory. A10-minute correctness pause is recorded with the failure receipt. The old sources, receipts, full log and ledger are preserved at `gsv:/data/latent-basemap/sandbox/overseer-codex/card086-forced-loss-stop-archive/`.

## 18:50 UTC — Source review prevents a bypassed loss test; shared cost guard reconciled

Root rejected the first CPU-only loss-module correction before GPU release: configured fneg_weight=1 and neg_tanh_gamma=4 select functional, per-element BCE, bypassing the separate BCELoss module. The isolated correction must intercept the actual functional BCE output and prove finite inputs/output before corruption, with complete restoration and actual device branch verification. No GPU cost was incurred by this rejected variant.

For Card088, the separate historical shared-preparation counter includes preflights and totals1704.1319 seconds, leaving only95.8681 under1800. Root prospectively allocates2400 shared seconds within the existing5400 total/2100 per-arm ceilings; graph-stage1500 is unchanged. All transaction classifications and historical costs remain intact. This resolves the accounting contradiction without guaranteeing measured admission or altering scientific thresholds.

## 18:52 UTC — Functional-loss correction released for device validation

Root reviewed isolated commit1373467, runtime d41e9362, and froze617 bindings. The injection now matches the owning core frame and active attempt, intercepts finite unreduced functional BCE output after sanitization, and restores the function on exit. Fourteen CPU controls include the actual configured tanh/weighted reduction, unrelated calls/owners, and unchanged observer-off state. Production core, CDF, sampler, exposure observer and budget sources are byte-identical to the prior frozen version; the scorer changed only its runtime import.

Card086 restarted at18:52:41 under both real GPU leases,32GiB service memory and no swap. The canary must establish actual device skip/cleanup/resume evidence before measured full-dose preflights and conditional training. Prior259.9659 seconds remain charged. This release is not a quality verdict or evidence that device validation has passed. Runtime branch card086-functional-loss-proof is pushed.

## 18:55 UTC — Actual functional-loss device controls pass after preparation correction

The18:52 launch stopped in preparation because root had retained metadata bound to the earlier runtime. No device canary or production ran in that attempt;13.1708 additional seconds were charged. Root archived the prepared-only directory and all receipts, then restarted unchanged source at18:54:11 with273.1367 cumulative prior seconds. This was a root restart-preparation oversight, not a new model defect.

The fresh device canary passed54 controls in39.0300 stage seconds. It exercised a finite-loss gradient overflow and a nonfinite functional loss at attempts5/7, with20 attempts and18 successful updates, exact attempted/successful/tail accounting, observer-off state equality, and mid/epoch resume equality. Root verified the fresh receipt hash, current runtime, branch records and two resume results. Both full2M measured preflights follow before conditional production. No quality result or promotion follows from this engineering evidence.

## 19:00 UTC — Training restored and successor queued

Both Card086 full2M preflights passed. Root independently checked fresh receipts, exact500/3500 updates, uploaded CDF identity and monotonicity, terminal1, all_one original100K sampled IDs/RNG equality, and membership lost probability5.5854e-15 below1e-10. Complete-arm estimates are1234.84 and1234.56 seconds; all total/per-arm/window/deadline checks pass. First production arm began18:58:37. These are engineering/admission findings, not model-quality findings.

Root also completed Card088 graph reuse: all original output/input hashes and graph-function AST hashes match, with the immutable producer manifest retained. The corrected consumer fb40817/runtime10bb6630 is frozen with604 bindings and queued behind086 using the persistent launcher. It has its own actual device controls and measured full-dose gate; prior1813.9974 seconds remain charged. The GPU service is32GiB, no swap, with both exclusive leases. Separate CPU score timers and the persistent watcher are active. Runner is assigned CPU-only089 observer/device-proof preparation while canonical086 baseline completion remains pending.

## 19:12 UTC — Card089 CPU admission gaps assigned while086 trains

Root reviewed the089 observer/functional-loss transplant0c6276b(runtime3c6b15db). It correctly withholds launch readiness pending the completed086baseline and same-device historical replay. Root confirmed inherited accounting problems: an active preflight reservation enters the per-arm fit check and controller occupancy starts after initial verification. Runner is assigned the settled-accounting port with actual-chain success/failure controls, retaining3600total/1600per-arm limits.

The CDF helper persisted lost-positive mass but did not include it in its rejection checks. Root prospectively requires finite lost-positive probability<=1e-10 and zero probability assigned to intentionally zero-weight intervals, with fault controls, before any device measurement. The089positive law is a bounded row-normalized1/4 weighting, unlike086's tiny fuzzy memberships; no numerical failure or need to change the CDF algorithm is assumed. A bounded constructor-only actualCUDA diagnostic is to precede further admission. No GPU release, baseline reuse, scorer mutation or scientific gate change was made.

## 19:20 UTC — Completed control independently validated; article status refreshed

Card086 all_one completed60K updates at19:15 while membership continued on the GPU. Root separately reran the canonical CPU deep validator, reproduced the producer validation exactly, checked all retained snapshots/checkpoints, and validated the prospectively selected epoch2 checkpoint at step36620. Model SHA8aef3808 and all baseline artifact hashes are persisted in `gsv:/data/latent-basemap/sandbox/overseer-codex/card089-root-baseline-canonical-review.json`. This supplies a validated baseline proposal for089; its own frozen identity and full2M same-device historical replay remain mandatory. No model projection or quality scoring was performed by this validation.

The existing measurement article now states the current training/queue status without implying quality success.182 claim checks and content validation passed; an actual browser confirmed the exact `/explorations-measuring-quality` route, updated text and no page errors. Card088 remains durably queued behind086 with independent device/resource admission;089 remains CPU preparation only.

## 19:23 UTC — Deterministic tie audit added before Card089 release

The independent089 auditor already reproduced expected recall and lower/upper tie bounds on18 fixed queries, but did not check the saved deterministic variant promised by the protocol. Root added direct-distance sorting with reference-ID secondary order. Four CPU controls passed: constructed ties, row-permutation invariance, no ties, and a wrong row-order result that differs. Scorer, population, scientific thresholds and runtime remain unchanged; no inference or scoring ran. Evidence: `gsv:/data/latent-basemap/sandbox/overseer-codex/card089-deterministic-audit-controls.json`. The final release must bind this updated auditor.

## 19:29 UTC — Reciprocity experiment conditionally released behind088

Root verified final089 commit b9b4089/runtime4d0621f2, all source/input hashes and seven canonical086 baseline files. The release binds1,094 files and queues089 after088 under the unchanged3600total/1600per-arm ceilings,32GiB GPU process tree/no swap and both exclusive leases. First comes the actual rawCUDA CDF diagnostic, then canonical baseline validation, full2M separate-process historical replay, actual512-model fault/resume/exposure canary and measured full-dose admission. No CUDA result or quality verdict is assumed from CPU readiness. Baseline epoch2step36620 is explicit.

The runtime's constructor-only measurement uses zero one-column stand-in data solely for dataset shape; it never draws/gathers encoder features or trains. Root corrects the producer receipt's contradictory phrase “no stand-in dataset.” Both CPU30M-weight profiles are monotone with zero lost-positive probability; that does not establish CUDA behavior. No086 numerical-repair algorithm was silently transplanted to089.

Independent runner review found a CPU-input binding gap: canonical validation also consumes retained checkpoints and three snapshots. Root now binds each expected snapshot and step checkpoint plus every retained epoch/checkpoint file, and verifies the exact retained filename set during scoring.27 actual deferred-freeze CPU controls pass, including incomplete training, wrong baseline/runtime/model, altered template, missing snapshot and missing epoch. The completed-input freeze must match the immutable GPU release before adding generated evidence. The separate scorer is16GiB/no swap and waits if another basemap score service is running.

Current086 membership arm remains live;088 and089 are persistent successors. Release evidence: `gsv:/data/latent-basemap/sandbox/overseer-codex/card089-root-queue.json`. No new model-quality result or public replacement.

Independent runner focused review at19:29:24 confirms the checkpoint/snapshot binding fix and exact retained filename-set verification in the released waiter bytes; the earlier19:28 review describes superseded bytes. The release hash matches the corrected source.

## 19:34 UTC — Card086 training completed; CPU scoring overlaps088 admission

Both086 arms completed exactly60,000 successful positive-LR updates. Root independently reran canonical validation for membership and matched the producer receipt; all_one was already independently validated. Total charged occupancy2536.6630 seconds includes all prior attempts, below3600. Per-arm cumulative totals1187.1139(all_one) and1110.5322(membership) remain below1600. Membership recorded23 AMP-skipped attempts and zero nonfinite-loss/model-gradient defects; no quality verdict follows from those engineering checks.

CPU scoring started19:32:21;088 started19:32:24 under both exclusive leases. Root explicitly set the live086 scorer MemorySwapMax=0, retaining its16GiB ceiling;088 is32GiB/no swap. The retained088 graph passed fresh validation in29.7856 charged seconds with the existing producer artifacts reused. Actual088 device canary and measured admission follow. Old append-log errors are from earlier attempts.

## 19:43 UTC — broader-support training admitted; startup accounting corrected

Current088 runtime10bb6630 passed the61-check actual device canary and both full2M preflights. Root verified fresh receipt hashes, actual500/3500 updates,120M endpoint support with30M logical draws, original15/extra45 row masses90/0 versus45/45, zero lost-positive mass and exact matched negative-ID/RNG proofs. Complete-arm estimates1403.425 and1408.425 seconds fit the registered limits; original15 production training began19:41:20.

Root found that088's retained controller starts its occupancy clock after initial verification and lease inspection. Service start19:32:24 to first controller transaction19:32:33.789 bounds9.789 seconds, so root charged a conservative10 seconds through the canonical locked journal without changing active source, thresholds or caps. Projected total with that addition is5130.025/5400 seconds; shared preparation plus that charge is2208.309/2400. This can include milliseconds already counted and is not an exact timing claim. Runner is assigned a bounded read-only review of earlier attempt startup receipts; those omissions, if evidenced, remain to reconcile.089 already starts its clock before initial verification.

Card086's separate scientific closeout is [the audited directed-membership negative](2026-09-13_directed-membership-result.md). Its negative result does not cancel the different088/089 tests.

## 19:46 UTC — historical startup spans reconciled under unchanged caps

Runner found four unique historical088 service starts with the same clock-after-verification source order. Root independently fetched the raw systemd journal, matched four archived receipt hashes and first controller transaction identities, and checked three archived source revisions. Floor-second start-to-first-transaction upper bounds were9.561664,9.300344,9.337056 and9.667210 seconds. Root conservatively charged10 seconds for each,40 total, through the canonical locked journal. Including the current10-second correction, projected total becomes5170.025/5400 seconds; caps and running source are unchanged. These conservative spans may include a small already-timed transaction portion and are not isolated compute measurements.

The19:28 delayed089 review addresses superseded score-handoff bytes. The final released source4ea25e8e binds every snapshot/retained checkpoint and checks the exact retained filename set; independent fix review remains valid. No re-release or duplicate job was triggered by that delayed notice.

### 20:21 UTC — 088 completed; 089 actual device controls pass

Both088arms completed60K and passed chain validation; CPU scoring started20:15:49. Root canonical treatment40K checkpoint review confirmed actual extra45-neighbor exposure0.499970 of successful positive slots, versus exactly0 in the control; this is mechanism exposure, not quality evidence.089 started20:15:39 and passed current source-bound rawCUDA CDF construction (both30M laws monotone, terminal1, no lost-positive intervals, repeated hashes exact),48 history checks and52 canary checks. Root independently checked receipt times/hashes and numerical fields; full-dose timing admission and quality remain separate. Receipts: `gsv:/data/latent-basemap/sandbox/overseer-codex/card089-initial-device-root-review.json`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card088-mixture-40k-root-review.json`.
