# Resource account

**Current authority, 2026-11-01T19:29:31.501109+00:00:**48 aggregate GPU-stage/240 CPU-core hours remain the program ceilings. Owner storage update allows2GiB retained and20GiB scratch per task while both volumes keep60GiB free; historical4/6GiB program storage figures below are superseded. Named transfers now set21 breadth +20.5 depth +6 shared +0.5 reserve hours. M1cap4.5h; P3cap7.25h, D2additional5h<=6h; D1/D3 remain protected. [M1 transfer](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m1-complete-original-roster-reserve-transfer-v1.json) · [P3 transfer](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/p3-complete-original-roster-reserve-transfer-v1.json). Settled receipts in this brief exclude active jobs; forecasts are not charges.


**M3 allocation update — 2026-11-02 02:20 EST:** the independently reviewed [complete-card adoption](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m3-complete-six-fit-adoption-v1.json) transfers another3,600 unused P2 GPU seconds to M3. M3 now has25,200 GPU/86,400 CPU seconds; P2 retains1,800 GPU seconds against1,104.993 already paid. Buckets remain21 breadth +20.5 depth +6 shared +0.5 reserve hours. Full six-fit and consumer forecast is24,152.199 GPU/66,252.136 CPU seconds, including the distinct unmeasured1,800-second M3 sandbox hold. All six fits are queued; first fit is live. P3’s external1,500-second hold remains separate. Settled B at this snapshot is14.416496 GPU/29.136190 CPU hours, excluding active jobs and holds; actual receipts remain authoritative.

> November 1 process update: [owner-directed execution rules](process-update-20261101.md) supersede earlier engineering gates, storage caps and plumbing reviews. Engineering failures reopen for repair; they do not reject a scientific direction.

| Resource | Controls A | Architecture B |
|---|---:|---:|
| Aggregate GPU-stage hours |16|48|
| Allocated CPU-core hours |180 including8 protected closeout|240|
| Numerical workers / threads each |4 /1|4 /1|
| Aggregate host / full device GiB |32 /27|32 /27 or stricter card cap|
| Newly retained GiB |6|4|
| Retained plus scratch physical GiB |9|6|

Combined new retained data is limited to10GiB; during B the retained A artifacts still count toward the12GiB combined physical ceiling. Both `/data` and `/data2` must retain60GiB after outstanding commitments. No retired predecessor allocation transfers into this program. Phase B has19 breadth +18 selected depth +6 shared +5 reserve GPU-stage hours.

The first control probe is limited to0.10GPU-stage hour,1CPU-core hour,30minutes elapsed, two single-thread workers,8GiB total process host,1GiB scratch and64MiB retained receipts. A subsequent cost-only tranche requires a prospective finite registration. Complete production admission requires measured paths at actual concurrency, at least1.25 variable-work headroom and independent registration review.

Preparation found about330GiB free on `/data` and376GiB on `/data2`; those observations are not reservations and expire before admission. Historical multi-thread forecasts are not accepted as new measured forecasts.

All failed attempts, construction, qualification, reconstruction, projection and evaluation are charged once. Inherited spending is attributed separately. Numerical phase A has a finite wall stop set from its measured complete critical path, no later than96hours from its first admitted numerical task. No architecture numerical job can start before the reviewed controls-completion barrier.

The three first-qualification tasks completed at11:39AM Eastern on October31, using14.3788 GPU-stage seconds and36.3403 allocated CPU seconds. Conservatively recorded preparation/review and controller costs are additional A charges. Architecture spending remains zero. The live [execution account](/data2/latent-basemap-research/structured-basemap-20261031/execution.json) totals terminal receipts and outstanding reservations; individual charged intervals live under [jobs](/data2/latent-basemap-research/structured-basemap-20261031/jobs) and [administrative accounting](/data2/latent-basemap-research/structured-basemap-20261031/accounting).

First numerical admission was2026-10-31T15:38:44.319160Z. Its provisional96-hour maximum is replaced by a shorter measured critical-path stop before production admission. The initial code and three specs remain immutable; production controller improvements use a new version. An independently scheduled brief service runs every5hours, alongside controller reporting. All services are local and retain the existing GPU electricity guard.

The first probe used sampled RSS/device measurements and did not persist a disk-peak series. Its reviewer passed reader/restart validity with that explicit limitation; those samples are not accepted as full2M liveness proof. The next controller records physical storage samples, separate actual child CPU, and dead-leader process-group recovery before larger work is admitted.

At October31,1:00PM Eastern, all bounded cost measurements are complete. Actual A spending, including recorded preparation/controller accounting, is0.28653GPU-stage hours and0.73734CPU-core hours. Failed scorer attempts are included. [Full-path evidence](qualification.md) supports a draft complete13.737GPU-hour/53.4CPU-hour admission bound. Production reserves remain pending independent review. Conservative retained commitments are5.95GiB; the physical bound is8.1GiB. The measured draft wall stop is November2,10:56AM Eastern, subject to final freeze; it is earlier than the96-hour maximum and includes protected closeout time.

At October 31, 1:12 PM Eastern, [independent core review](/data2/latent-basemap-research/structured-basemap-20261031/reviews/controls-production-core-review-v1.md) and [exact queue review](/data2/latent-basemap-research/structured-basemap-20261031/reviews/controls-production-queue-review-v1.md) passed. The immutable complete bound is **13.736533 GPU-stage hours / 53.456353 CPU-core hours**, including 6 CPU hours for administration and 8 protected for closeout. The remaining production reservations at freeze were 48,420 GPU seconds and 139,388 CPU seconds. The 169 jobs are admitted; terminal actual charges replace their reservations once. Numerical work stops **November 2, 3:02 AM Eastern**; the final report stop is **November 2, 11:02 AM Eastern**. This supersedes the draft stop above. Phase B remains separately gated and has spent zero GPU hours.

At October31,2:50PM Eastern, the first23-test architecture metadata suite passed and independent audit verified its single20.72568542CPU-second charge and0GPU use. Recorded B preparation totals0.059924CPU-core hours, including source drafting and reviews; all48 architecture GPU-stage hours remain available. This does not authorize B numerical work. The128MiB non-task retained reserve is part of B's existing4GiB ceiling;8CPU-core hours remain protected for B closeout.

The24-test transition suite passed at2:58PM. Its28.413400056CPU-second charge is separate from the23-test run. Total recorded B CPU spending is0.067816core hours; B GPU spending remains0. The two fixture attempts together used49.139085476charged CPU seconds, including bounded finalization allowances, with all temporary fixtures retired.

At October 31, 3:19 PM Eastern, recorded B preparation spending is 0.084483 CPU-core hours, including the separate 60-second source/review allowance. No B numerical work has started and all 48 architecture GPU-stage hours remain available. The current A job record has 74 completed attempts, 2 charged qualification failures and 1 running fit; those counts do not imply that the 169-job production roster is complete.

At October 31, 3:58 PM Eastern, recorded B preparation spending is 0.101150 CPU-core hours, including a new 60-second allowance for source drafting, independent review, qualification-source repairs and documentation. Architecture GPU spending remains zero. Selected A progress reads receive their own 5-second CPU charge; no control cost is moved into B. Source-only reviews and unexecuted fixtures are not numerical qualification or admission.

At 2026-10-31T20:16:08.082866+00:00, recorded B preparation spending is 0.117816 CPU-core hours, including a separate60-second source/review/documentation allowance. B GPU spending remains0. Selected control-status reads have their own5-second A charge. All numerical architecture work remains gated.

At 2026-10-31T20:32:31.224374+00:00, recorded B source/review/documentation preparation totals 0.134483 CPU-core hours and0GPU hours. The added60-second allowance covers the subsequent wrapper, fixture, disposition and per-question work. A progress metadata has its own3-second charge. The proposed qualification runner freezes the full basemap/experiments Python import forests during each attempt; repeated hashing and snapshots must be forecast and charged. Metadata inventory found4304Python files,37.743MiB logical/46.188MiB allocated in the original trees, with no symlinks. Those observations are not a numerical working-set measurement or new retained allocation.

2026-10-31T20:52:20.948140+00:00: B source preparation allowance60CPU seconds and A selected metadata allowance3CPU seconds recorded separately. No new numerical qualification or architecture GPU charge. The next isolated29-case metadata attempt, if reviewed/registered, has its own120-second work plus20-second closure bound and does not borrow controls resources.

2026-10-31T21:10:30.244847+00:00: the independently audited29-case qualification-wrapper metadata fixture passed, adding20.615944686CPU seconds and0GPU. Its temporary fixtures were retired. Together with47prior infrastructure cases,76metadata cases have passed; no native numerical architecture qualification is implied. A separate60-second source/review allowance and5-second A progress allowance are recorded. B recorded preparation now totals0.173543CPU-core hours, with0GPU hours. The wide OpenAlex fit completed in10233.887646GPU-stage seconds and10569.349859charged CPU seconds, replacing its own reservation once.

2026-10-31T21:51:07.181766+00:00: two separately audited metadata-only attempts passed:79 controller/transition cases and2 runner-migration cases, charged30.820293 and20.260557 CPU seconds respectively,0GPU. A further60-second source/review allowance brings recorded B CPU preparation to0.221066core hours; all48GPU hours remain available. A interim interpretation/review metadata has its own5-second charge. The fixtures do not qualify any numerical architecture.

2026-10-31T22:12:11.575963+00:00: another60CPU-second allowance covers P1 source preparation and independent role/feature/routing reviews. Recorded B preparation is0.237732CPU-core hours and0GPU hours. A progress metadata receives its separate2-second charge. No numerical B task, source array, model or scorer has run.

2026-10-31T22:31:09.849581+00:00: separate60CPU-second B source/review allowance and2CPU-second A progress allowance recorded. B preparation totals0.254399CPU-core hours and0GPU hours. The new19-case metadata suite is prepared for independent review, not yet executed; no architecture numerical task has started.

### 2026-10-31T22:43:33.657751+00:00 — audited metadata execution

The single B-architecture-stage-context-fixtures-v1 attempt charged20.864855657913722CPU seconds and zeroGPU, raising recorded B CPU use to936.7007360530552seconds (0.260194649core-hours). The independent audit joined the exact registration, source snapshots, outputs and accounting, with23/23 tests passing. Peak sampled RSS49,905,664bytes;233,472temporary bytes retired. This is infrastructure work, not numerical architecture admission. MONET1024's supervised receipt records4187.130295747occupied GPU seconds; that existing A charge is not duplicated here. Wider MONET is running.

### 2026-10-31T23:01:44.132366+00:00 — bounded filesystem fixtures and source preparation

The single B-architecture-pilot-storage-fixtures-v1 run charged20.26212690200191CPU seconds/0GPU;18/18 methods passed. Its independent execution audit is pending. A separate90CPU-second allowance covers new source/review/documentation work since22:31UTC;4CPU seconds cover selected A operational metadata. These exclude all existing task charges. Recorded B preparation/fixture use is now1046.962862955CPU seconds (0.290823017core-hours), with0architecture GPU hours. All48 architecture GPU-stage hours remain available; actual scientific admission remains gated on complete reviewed controls.

2026-10-31T23:31:41.972107+00:00: new90CPU-second B source/review/documentation allowance and separate3CPU-second A metadata allowance. Recorded B preparation is1136.962862955CPU seconds (0.315823017core hours); B GPU use remains0. The18-case retirement attempt is now independently audited. No duplicate fixture charge or numerical admission is implied.

2026-10-31T23:50:06.932560+00:00: the independently audited27-method metadata attempt charged20.970130903995596CPU seconds/0GPU (exact accounting receipt remains authoritative). A new60CPU-second B source/review/documentation allowance and separate2CPU-second A metadata allowance are recorded. B preparation now totals1217.932993859CPU seconds (0.338314721core hours),0GPU. Available free space at23:49UTC was329.365GiB on /data and720.583GiB on /data2; these observations do not reserve space.

2026-11-01T00:20:36.624414+00:00: separate90CPU-second B source/review/documentation allowance and3CPU-second A progress allowance recorded. Total B preparation is1307.932993859CPU seconds (0.363314721core hours),0GPU. This adds no numerical qualification, admission or duplicate task charge. All48 architecture GPU-stage hours remain available.

2026-11-01T00:38:15.348500+00:00: separate90CPU-second B source/review/documentation allowance and3CPU-second A progress allowance recorded. B recorded preparation is1397.932993859CPU seconds (0.388314721core hours),0GPU. No numerical execution or duplicate task charge. All48 architecture GPU-stage hours remain available.

2026-11-01T01:03:02.763962+00:00: one independently audited16-case metadata attempt charged20.365763308CPU seconds/0GPU. A new90CPU-second B source/review allowance and separate3CPU-second A metadata allowance are recorded. B recorded preparation is1508.298757167CPU seconds (0.418971877core-hours),0GPU. This includes all prior attempts and does not authorize numerical work or reset either budget.

2026-11-01T01:26:06.767156+00:00: separate90CPU-second B source/review allowance and5CPU-second A progress/closeout-preparation allowance. Recorded B preparation totals1598.298757167CPU seconds (0.443971877core hours),0GPU. No numerical architecture work or duplicate task charge.

2026-11-01T01:37:57.298933+00:00: final MONET2048 fit receipt settled at10453.609488422occupied GPU seconds and10920.613630605charged CPU seconds. This replaces that attempt’s reservation; it is not a second charge. A selected metadata/documentation allowance adds5CPU seconds. All B GPU hours remain available.

2026-11-01T01:43:22.507883+00:00:90CPU seconds added for B source/review/preparation, including AST parsing only. Recorded B spending is1688.298757167CPU seconds (0.468971877core hours),0GPU. No numerical architecture work, physical-device queries or duplicate task charge.

At 2026-11-01T02:01:18.659336+00:00, B source/review preparation totals0.493972CPU-core hours and0GPU hours after its separately charged90-second allowance. A has a conservatively spent1,800CPU-second finite final synthesis/review allowance; the separately bounded external inventory is not included in that allowance. No final accounting or completion is asserted until workers and the A services are quiescent.

At 2026-11-01T02:12:08.184769+00:00, the [final controls resource record](/data2/latent-basemap-research/structured-basemap-20261031/reports/A-final-resource-closure-v1.json) freezes30,591.257612575GPU-stage seconds and48,924.152550280CPU-core seconds (8.497572/13.590042hours). It includes188terminal attempts, two failed qualification attempts,795administrative receipts and the finite final-review allowance. Current conservative ownership is4.883GiB; maximum sampled physical usage5.144GiB is not a continuous peak. A32MiB final-record margin fits existing caps. The exact A/B ownership split is still a transition obligation.

At 2026-11-01T03:29:37.972965+00:00, B records 2977.583769318 CPU seconds (0.827107 core hours), zero occupied GPU seconds, and the still-unused original 360-GPU-second qualification commitment. This includes the one 80-CPU-second metadata fixture and prospective one-attempt 80-CPU-second activation allowance. These are conservative finite charges, not extra attempt reservations. A remains closed at 8.497572 GPU / 13.590042 CPU hours. All 48 B GPU hours remain unspent.

### 2026-11-01 03:53 UTC — first B numerical receipt

Indexed admission writer:66.013773697CPU seconds, including its fixed closure allowance; measured CPU1.038731seconds. First native/source/storage/code probe:245.879390169chargedCPU seconds and191.465677243occupiedGPU seconds. Sampled groupRSS3,397,259,264bytes and device3,244,294,144bytes; OS child maximumRSS3,369,504KiB is not a simultaneous group peak. All six disposable component scopes are retired. PhaseB occupiedGPU is0.053184910hours; phaseA remains separately closed at8.497571559GPU hours. Current controller metadata CPU continues in its own ledger and is not added to the worker receipt. Complete-card affordability is still unqualified.


2026-11-01 01:28EDT: second CPU qualification failed after eight suites,20.846557801CPU/0GPU charged. D1 fixed-case numerical diagnostic completed with one conservative80CPU/0GPU charge(actualunit0.985CPU). GPU-only changed-prerequisite metadata fixture passed45checks; one80CPU/0GPU allowance covers its first executedv2revision; v1was neverexecuted. Two earlier wrappermetadataattemptsv2/v3retain their separate80+80CPU charges. New120CPUfinite source/registration preparation allowance includes authorityv3activation. Alladmissionwriterandreviewcharges remain separate in the live ledger. No architecture production/quality run yet; original ordinal2stop and caps unchanged.

2026-11-01 01:37 EDT: repaired uncertainty implementation qualification completed with one conservative80CPU-second/0GPU charge; waited unit648ms runtime/633msCPU. Separate from original failedCPUstage and consumedD1. Full CPU cost probe remains unadmitted; its proposed3600work/5000CPU cap is a prospective reduction within the unchanged tranche, not added resources.

2026-11-01 01:43 EDT: failed metadata admission charged65.048011324CPU seconds, zeroGPU; recovered metadata writer is separately charge-once settled. New uncertainty-evidence metadata fixture conservatively reserved80CPU seconds once, no numerical/production authority. GPU complete-path task admitted for at most300GPU/700CPU seconds in the unchanged second tranche.

2026-11-01 01:50 EDT: GPU complete-cost probe independently audited complete:125.259119262GPU-stage seconds/167.311128354charged CPU seconds. Combined B terminalGPU spending316.724796505seconds; separate A ledger unchanged. All9owned GPU-probe scratch components retired. New CPU-evidence metadata fixture passed31checks; its one80CPU charge now carries the original ordinal2 identity, with prior unexecuted attribution draft preserved outside accounting and no duplicate charge.


2026-11-01 01:28 EST: CPU complete-cost receipt settled at223.866146568 CPU seconds/0 GPU and passed independent completion review. Ordinal2 closed measured-but-production-incomplete at732.023832723 CPU/125.259119262 GPU seconds. At06:22:58UTC independent reconciliation, aggregate B charges were4663.460864761 CPU/316.724796505 GPU seconds, including1260 historical unbucketed preparation seconds and the controller clock. Labelled bucket subtotals alone are not aggregate spending. No pending numerical commitments or added P1 packet. Full production cost bounds remain null.


2026-11-01 02:23 EST: P4 authority v4 activated with an independently passed completion audit. Card: 9,000 GPU-stage seconds / 43,200 CPU seconds; qualification stage cumulatively capped at 360 GPU seconds. Numerical stop 2026-11-02T13:02:48.889734Z, report stop 2026-11-02T19:02:48.889734Z; no reset. The [180 CPU-second source/metadata preparation charge](/data2/latent-basemap-research/structured-basemap-20261031/accounting/B-P4-nonnumerical-preparation-v1.json) includes the 52ms activation actor once. No numerical P4 commitment exists yet. [Activation audit](/data2/latent-basemap-research/structured-basemap-20261031/reviews/architecture-authority-successor-completion-review-v4.json).


2026-11-01 03:03 EST: P4 GPU first probe charged294.362286568GPU seconds/403.690992212CPU seconds;21 CPU preflight refusals charged49.229470CPU seconds with no numerical start. GPU aggregate B611.087083073seconds; the live CPU aggregate includes a separate unspent1500-second held commitment. New conservative60CPU P4 cleanup allowance and90CPU R4 preparation allowance remain separately owned; no refunds or A/B transfer. Exact cleanup still awaits review.


2026-11-01 03:05 EST: the one exact P4 scratch-retirement attempt completed and its [independent audit passed](/data2/latent-basemap-research/structured-basemap-20261031/reviews/p4-failed-pilot-retirement-completion-review-v4.md). All three reconstructible event files were retired after retaining their identities/content manifest, original failure evidence and complete intent/closure chain. Removed10,725,107logical/10,731,520allocated file bytes; no net volume-space gain is inferred amid concurrent metadata writes. Waited unit111msruntime/101msCPU, charged once inside the existing60CPU allowance. The GPU result stays incomplete, CPU stays held/unattempted, and its unused1500CPU commitment remains. V1 cleanup-review objections and all unexecuted successors are preserved.

### November1 03:30EST resource update

R4 first paired-code probe completed with189.832238937GPU-stage seconds and259.839076679chargedCPU seconds. Cumulative B GPU occupancy is800.919322010seconds (0.222478hours); A remains separate. The held, unattempted P4 CPU job retains its1500CPU-second and physical reservation. New conservative allowances cover60CPU seconds for R4 completion audit and120CPU seconds for P4 second-tranche preparation. These are charged once and do not authorize numerical work. The [P4 first-tranche closeout](/data2/latent-basemap-research/structured-basemap-20261031/reports/B-P4-first-tranche-manager-closeout-20261101-v3.json) and its [independent review](/data2/latent-basemap-research/structured-basemap-20261031/reviews/p4-first-tranche-closeout-consistency-review-v1.json) retain the separate admission-writer charge and failure history.

R4 completion audit update, November1 03:45EST: [independent review](/data2/latent-basemap-research/structured-basemap-20261031/reviews/p1-r4-first-paired-code-completion-review-v1.md) passed the bounded probe. All4434source bindings,4274snapshots and4074protected-controls signatures matched; all six disposable components and producer groups are closed. The separate admission writer incurred66.357596CPU seconds. The audit grants neither production admission nor source-storage selection; the mandatory geometry/equal-time comparison remains unresolved.


November1 04:06EST: authority-v5 and seven-source installation independently audited complete. P4 qualification cap360→720GPU seconds and reserve720→360; total9000and clocks unchanged. Metadata wrapper/activation/install are covered once by existing120CPU preparation charge (observed57/134/446msCPU). B GPU actual stays800.919322010seconds; held P4 CPU1500seconds remains an unspent obligation. No second numerical admission. [Authority audit](/data2/latent-basemap-research/structured-basemap-20261031/reviews/architecture-authority-successor-completion-review-v5.json).

November1 04:10EST: a separate120CPU-second finite R4 second-path source/metadata preparation allowance is conservatively charged once to B-P1-R4-fresh/shared. It covers exact timing-resume and remaining pipeline preparation/review outside the current import forest, including failed drafts; no numerical fixture, model read, installation or admission is authorized by this accounting row. [Charge](/data2/latent-basemap-research/structured-basemap-20261031/accounting/B-R4-second-tranche-preparation-v1.json).


November1,04:50EST: second P4 GPU and CPU tasks settled at264.766052661GPU/377.361017780CPU and0GPU/123.002157238CPU seconds respectively, both failed. Separate admission writer67.803152940CPU is already charged once; a finite60CPU closeout/audit allowance is new. B aggregate GPU is1065.685374671seconds(0.296023715hours), against48hours; live CPU accounting includes controller accrual. The old held first P4 CPU1500-second obligation is still outstanding. Do not treat obligations as spending or reclaim its physical commitment without reviewed disposition. P2 preparation120CPU remains globally charged once after an independently reviewed correction of its premature card owner; future P2 authority must debit this existing charge to P2 once. No P2 numerical clock or allowance exists yet.

### November 1 — measured accounting successor

The active [owner queue]( /data2/latent-basemap-research/structured-basemap-20261031/owner-execution/status.json) sums historical charges plus new measured task receipts. Historical fixed allowances remain conservative charges, without refund; new work receives no fixed30–60second allowance. OpenAlex graph recovery completed in23.04seconds wall/22.23measuredCPU seconds. The obsolete held P4 CPU job was never attempted: its1,500CPU-second and1,083,580,416byte reservations are released, with no refund of spending. [Supersession record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/legacy-controller-supersession.json). The48GPU/240CPUhour envelope and independent controls accounting remain unchanged.


## November 1, 08:24 EST — measured owner execution

Settled PhaseB spending at2026-11-01T13:24:29.761783+00:00 is0.651323/48 GPU-stage hours and2.622969/240 CPU-core hours, including historical failed attempts and conservative legacy charges. Active MONET code and OpenAlex truth have not settled; their occupied time and CPU are additional, and their bounds remain reserved. Controls remain separately closed at8.497572 GPU/13.590042 CPU hours.

MONET graph(25.699645CPU,0GPU seconds) and P4 graph(9.100908CPU,0GPU seconds) completed alongside GPU work. P4 serving repair charged11.220360CPU/12.107696GPU seconds. [New measured receipts](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/jobs) and [current reservations/status](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/status.json) are authoritative. CPU truth, map-profile and uncertainty forecasts are linked from the [R4 experiment record](experiments/B-R4-owner-run-20261101.md). No fixed new allowances are added.

Both volumes remain above the60GiB floor (approximately330GiB free on/data and712GiB on/data2 at08:21EST). Per-task retained2GiB/scratch20GiB limits remain enforced. The source-cache successor increases MONET's future task time bound from420 to600seconds from actual full-source timings, within the unchanged R4 card and B ceilings. Persistent controller and six-hour brief timer remain enabled.


## 2026-11-01 13:51 UTC — measured parallel execution

Settled Phase B costs: 1.246004 GPU-stage hours and 3.598521 CPU-core hours, plus running jobs. Controls remain separate. Current tasks: r4-openalex-profiles-clean-v1, r4-monet-truth-clean-v1, p4-full-fit-v1. P4’s full fit has a7,000second bound; its source truths charged114.285 and441.670CPU seconds. New P4 quality-profile forecasts use measured full-reference16query stress cases, scaled to4,096queries with25%headroom; bounds1,200/2,000seconds for seven maps each. Every task retains the2GiB/20GiB limits and dual60GiB free floors. No fixed accounting allowance or refund was introduced.

## 2026-11-01T14:30:15.002915+00:00 — settled work and active fit

Phase B settled receipts currently total 1.246004 GPU-stage hours and 4.671390 CPU-core hours. P4's active occupied GPU time and CPU work are additional and will settle on its receipt; these figures are not a claim that the active fit costs zero. Phase A remains closed and separately accounted. Limits remain48GPU/240CPU hours, with8CPU hours protected for closeout.

Both volumes remain above the60GiBfloor: /data 329.4GiBfree; /data2 701.6GiBfree. No scientific gate or card clock changed. All new source construction, compiler/equivalence work, calibration, profiles, uncertainty and figures have measured task receipts; old failed attempts remain charged.


## November 1, 10:05 EST — P4 settled, next cost check active

P4 full fit settled at 4556.982585 GPU-stage seconds and 4454.983346 measured CPU seconds. Phase B settled totals at 2026-11-01T15:06:20.475332+00:00: 2.540839 GPU-stage hours / 5.993539 CPU-core hours, plus running work. Controls remain separate. P1's complete forecast is within its unchanged 7,200 GPU-second and 57,570 CPU-second remaining authority; reuse costs remain charged to their original producer. Both disks are above the floor: /data 329.4 GiB free; /data2 699.5 GiB free. No frozen gate, horizon or card deadline changed.

November1,10:40EST: settled B 2.909320GPU-stage/6.479705CPU-core hours plus running work. P4 independent review actual instrumented.824185279CPU seconds charged once, no fixed allowance. P1H3/H4 full81920 fit settled804.472504GPU/803.767017CPU seconds; H1/H2 and M4source CPU overlap. Both volume floors remain intact: /data329.4GiBfree, /data2697.6GiBfree.


November1,11:25EST: settledB at2026-11-01T16:23:48.007731+00:00 is3.241044GPUh/7.698452CPUh plusactive work. M4 completeforecastv2 is4,899.16GPU seconds/11,582.42CPU seconds, withinoriginal10,800/21,600caps. Controller v3 treats externalGPUprocess asresourcewait;v2supervision/leasesremain. No externalP3speedcost silentlyassigned; reconcilebeforeuse. Bothvolumesfree: /data 329.35GiB, /data2 695.63GiB.


## 2026-11-01T17:14:57.606558+00:00 — measured M4 completion and M2 admission

Settled B 3.748854 GPU-stage hours / 8.313273 CPU-core hours, plus active tasks. M2 whole-card forecast is 5,032.51 GPU seconds / 16,559.75 CPU seconds including paid pilot/failed work and finite repair/report reserve; its caps remain 9,000/57,600 seconds. Two truth workers at4GiB each and the8GiB GPU worker fit the16GiB M2 host cap. Density source construction uses one additional8GiB worker; aggregate remains24GiB and four workers. Projection waits for its actual host/GPU conflicts. Controls costs stay separate.

Current storage authority is the owner amendment's2GiB retained/20GiB scratch per task and60GiB free floor on both volumes; the original tables above are historical. No fixed allowance is charged for new reviews. Original card deadlines remain fixed. The M2 first-probe elapsed preparation overrun is disclosed in the admission; no clock was reset and no scientific direction rejected.


## 2026-11-01T18:03:24.766849+00:00 — concurrent consumers and P3 depth allocation

Settled B 4.597147 GPU-stage / 10.199632 CPU-core hours, plus active tasks. P3 D2 reserves 9,000 seconds, revised P3 cap 17,100; no control costs charged to B. External sandbox forecast hold 1,500 seconds remains approximate pending reconciliation. Other depth slots, mandatory density and all eight initial families remain preserved. [Selection](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/p3-algebraic-owner-selection-v1.json). Current CPU jobs overlap P3 GPU qualification within aggregate limits; M2 scoring forecast is being updated from measured progress.


## 2026-11-01T18:46:50.091501+00:00 — measured cost update

Settled B: 17256.095683GPU-stage seconds/42077.607242CPU-core seconds. [Brief](briefs/20261101T184650Z-reviewed-findings.md). M3 original+optimized pilots retain exact80update parity and measured full-study cost; no fulltraining or cap transfer is claimed. M2 failed serving and scoring attempts stay charged. P3 original qualification clock and1500seconds external estimate hold remain. A/B costs remain separate.


## 2026-11-01 16:43 EST — M2 settled synthesis and scheduler correction

M2 settled card charges before publication/final-review accrual: 0.764337GPU-stage and2.127099CPU-core hours. Failed import/binding consumers remain charged. The owner queue v4 selects ready GPU tasks before filling CPU slots, keeping the original four shared numerical workers, memory, card caps and lease checks. Existing tasks continue; no extra worker or altered scientific gate was introduced. [Cost snapshot](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m2-actual-cost-snapshot-v1.json) · [Scheduling record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/owner-ready-gpu-scheduling-v4.json).


## 2026-11-02 03:13 EST — first M3 fit complete; CPU and GPU overlap

OpenAlex O6 completed59,626 successful updates with19 AMP skips; all50,000/final products and original refreshes are retained. Its fit cost was0.787862GPU-stage hours. MONET O6 now trains beside full-reference CPU truth. [First full fit and parallel analysis](experiments/B-M3-first-fit-and-parallel-analysis-20261102.md) distinguishes implementation evidence from the still-unanswered mechanism and utility questions, preserves the fixture/prelaunch repairs, and links all queued original consumers. Final comparisons and independent review remain required.

## 2026-11-02 03:41 EST — D1 final audit settled

The audited D1 snapshot is4,944.547746GPU seconds and21,201.183754CPU seconds, before final review/publication. Final review8.152432823CPU seconds is now charged once; manager publication has its own measured metadata receipt. Original failures/replays remain included, inherited work remains distinct, and unmetered reviewer startup/outer overhead remains disclosed. [Completion](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/p1r3-audited-completion-v1.json). No budget or clock changed.

## 2026-11-02 03:48 EST — M3 original application analyses queued

What changed? Both-source full collision, complete-boundary index/payload, file/information-union and final CPU/CUDA serving consumers are now source-bound and queued alongside the existing full scientific roster. What did we test? Source/AST integration only so far; numerical checks are within the queued saved-artifact consumers. No M3 quality conclusion is available. What remains uncertain? Full fitted-state CPU serving cost, final reference tolerances, actual boundary payload tails and utility. The final models and original full panels will distinguish these. The complete forecast is24,510.600997GPU/69,010.538343CPU seconds within25,200/86,400, with515.100027extraCPU seconds left for review/publication/repairs. All original clocks/gates remain fixed. [Admission](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m3-original-index-serving-consumers-v1.json) · [Brief](briefs/20261102T084859Z-p1-complete-m3-consumers.md).

## 2026-11-02 04:02 EST — both M3 operator fits and first full truth task complete

[The progress report](experiments/B-M3-two-operator-fits-and-evaluation-progress-20261102.md) records both original O6 horizons, failed-attempt accounting, complete frozen-incumbent exports and serving checks, the first full8192-query source truth and passing repaired consumer fixture. These establish scoped implementation/evaluation readiness. Mechanism and utility still require all matched attention/MLP controls and original consumers. OpenAlex A2 and MONET calibration-to-training-reference truth are active concurrently; no gate or clock changed.

## 2026-11-02 04:24 EST — M3 bounded initial-gradient diagnostic

[Admission](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m3-initial-A2-backward-scale-diagnostic-v1.json) adds a maximum 105 GPU-stage/CPU seconds for a single two-source A2 backward-scale diagnostic, using existing card headroom. Complete forecast: 24,615.600997 GPU / 69,115.538343 CPU seconds; card ceilings remain 25,200 / 86,400. Remaining separately allocated extra CPU allowance: 410.100027 seconds. Original six-fit horizons, all consumers and deadlines remain unchanged. The task runs after the fits; it is not a training dependency or scientific retry. Actual numerical costs are pending, and forecast reservations are not receipts.

## 2026-11-02 04:33 EST — completed-findings synthesis review

Independent scientific synthesis inspection/publication used0.287260215CPU seconds; the narrow correction closure used another0.057524939. Both are charged once in shared Phase B accounting, with no numerical consumer repeated. Model/tool/outer-shell overhead remains unmetered. M3's new initial-gradient task has a105-second maximum reservation; its actual numerical cost remains pending.

## 2026-11-02 04:48 EST — first M3 attention control complete; three of six fits finished

[OpenAlex A2 completion](experiments/B-M3-first-attention-control-complete-20261102.md) records59,626successful updates,19skips and original50,000/final exports. The measured fit cost was3,205.626669GPU-stage/3,201.864419CPU seconds, already charged once by its producer receipt. MONET A2 now runs while full-reference CPU truth continues. No architecture quality conclusion follows from a completed fit. The original full analyses and independent M3 review remain required. Saved-summary figures are implemented and queued without rescoring; their45-second maximum CPU reservation uses the existing publication allowance, leaving365.100027seconds in that extra allowance.

## 2026-11-02 04:56 EST — both MONET calibration truth panels complete

The [source-truth record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-monet-both-calibration-truths-complete-v1.json) now contains all 8,192 original calibration queries against each full 1M reference population. The training-reference task completed all 32 chunks and used 3,236.635840 CPU seconds; together with the clean-reference task, the two panels used 6,503.803196 CPU seconds. These are source-distance evaluation assets, not candidate quality results. Complete fractional ties, original ordered FP64 distance arithmetic and family exclusions remain intact. The CPU queue has advanced to development-query truth while MONET A2 trains.

The [first attention-control report](experiments/B-M3-first-attention-control-complete-20261102.md) records the third of six finished fits. The saved-summary figure consumer is queued within existing publication resources; its maximum 45 CPU seconds leaves 365.100027 seconds in the extra review/publication/repair allowance. Full M3 analyses and independent completion review remain required.


November2,05:09EST: [external speedup accounting](external-speedup-accounting-20261102.md) now binds the P3/M3 owner notes and saved benchmark evidence. Exact sandbox process CPU and GPU-stage totals cannot be reconstructed from inner-loop timings; prior1500/1800-second GPU/CPU holds remain distinct, unchanged, and unmeasured. No task cost is refunded or double-charged. Final resource closure remains pending.


2026-11-02 05:17 EST: M2 R2 original cold-start consumer admitted at90GPU/CPU work seconds plus30closure within its unchanged9000/57600-second caps and November2,17:35EST numerical stop. Existing card actuals were2751.612012GPU/7657.619335CPU seconds. This is a new maximum reservation, not a charge. [Measured basis and full pending-work reconciliation](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m2-original-cold-start-consumer-v1.json). All M3 producer/consumer commitments remain intact.


2026-11-02 05:37 EST: all six MONET M3 truth tasks settled at8948.684220CPU seconds, including exact inherited reuse without repeat charges. The independent completed-requirements audit adds0.312555865measuredCPU seconds once. M2 startup retains a120-second maximum reservation; no result yet. Historical external sandbox actuals remain unavailable and their existing3300seconds of CPU/GPU holds remain separate.


2026-11-02 05:46 EST: MONET A2 completed at 3211.566844 GPU-stage/3208.423041 CPU seconds. Four completed O6/A2 fits total 12171.058448 GPU-stage/12158.457639 CPU seconds for fitting only. [Producer record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-both-attention-controls-complete-v1.json); no duplicate charge. The prior handoff prose understated MONET truth CPU by1.248seconds; its authoritative six-panel record and original receipts already correctly total8948.684220seconds. This is a prose correction, with no ledger change.


2026-11-02 06:05 EST: [Final reconciliation preparation](closeout-reconciliation-20261102.md) is implemented and exercised on a provisional snapshot. It reproduces reviewed controls totals, reports zero duplicate task IDs or receipt-binding discrepancies, and keeps live work, external allowances and historical charge bases explicit. The complete observation used1.144803286CPU seconds, charged once; final observer cost and final closure remain pending.


2026-11-02 06:13 EST: OpenAlex M256 fit settled at1845.491771GPU-stage/1842.335148CPU seconds. Five completed M3 fits total14016.550218GPU-stage/14000.792787CPU seconds for fitting only. [Evidence](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-first-MLP-control-complete-v1.json); existing receipts own all charges. MONET M256 and CPU truth remain active, outside settled totals until their receipts.


## 2026-11-02 06:29 EST — First OpenAlex M3 reference panel complete

All8,192 original calibration queries now have source truth against the complete clean1M reference set. The completed result, merged archive and all32 chunk manifests/archives were authenticated; the original orderedFP64 arithmetic and complete-tie contract remain in force. The task used3253.527911CPU seconds. Seven of twelve original source-truth panels are complete, including all six MONET panels; their new-task receipts total12202.212131CPU seconds. Existing inherited producer costs remain separate. OpenAlex training-reference truth now runs beside MONET M256. This completes another evaluation dependency; matched candidate quality and mechanism conclusions remain pending their full consumers and review. [Evidence](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-openalex-calibration-clean-truth-complete-v1.json).


2026-11-02 06:50 EST: all six M3 fits settled at15874.001292GPU-stage/15854.593846CPU seconds for fitting only. M2 startup settled31.102745GPU-stage/30.323973CPU seconds. Existing receipts own these charges. GPU projection may wait for original8GiB M3 aggregate host and four-worker availability while CPU truth progresses; that idle wall time is not charged as active GPU work. The six-hour brief at06:41EST published successfully. [Training evidence](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-six-registered-fits-complete-v1.json).


2026-11-02 07:08 EST: M2 original startup consumer independently closed. Existing task receipt owns31.102745300042443GPU-stage/30.323973CPU seconds; no duplicate numerical charge. Inclusive independent review0.039855587CPU seconds is charged once to B-M2-R2/breadth. Original shared R3 source timing is attributed, not recharged. Limits and evidence: [startup completion](experiments/B-M2-startup-completion-20261102.md).


2026-11-02 07:09 EST: original M3 exposure consumers complete,10.953165+24.663238=35.616403CPU seconds, zeroGPU, already charged. MONETcohorts2.368300CPU seconds separately already charged. [Exposure evidence](experiments/B-M3-exposure-20261102.md).


2026-11-02 07:31 EST: all12M3source-truth tasks complete, existing receipts total18140.304803CPU seconds and zeroGPU. 45,056new distance queries and6,144exactly compatible inherited queries remain separate. Original auxiliary saved-value readout completed in1.908701CPU seconds under a50-second work/closure reservation taken from existing publication resources; only actual CPU is charged. [Truth accounting record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-all-twelve-source-truth-panels-complete-v1.json) · [Diagnostic tables](experiments/B-M3-mechanism-and-auxiliary-20261102.md).


2026-11-02 07:41 EST: MONET M3 all12profiles complete in1,807.582698CPU seconds, zeroGPU, already charged by its receipt. Independent completed-component review0.540821763CPU seconds is charged once; full-reference utility and final cost reconciliation remain pending. [Evidence](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-monet-full-profiles-and-interim-review-v1.json).


## 2026-11-02 08:12 EST — M3 saved-artifact consumers repaired without changing science

MONET uncertainty hit its1,344-second wall allowance after four complete65,536-draw marginal components and45,184 draws of the first contrast. Its1,338.760344CPU seconds remain charged. Both index consumers failed on a query-ID metadata lookup; their combined8.744708CPU seconds remain charged. No fit/profile or architecture conclusion is invalidated. The [repair registration](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/m3-original-consumer-repair-v2.json) reuses completed uncertainty components and computes only the missing full components, while the index successor reads the separately bound query IDs/families. Original arithmetic, streams, endpoint rosters and gates are unchanged. Three successor tasks are queued under the same durable supervisor; OpenAlex’s original uncertainty continues until an actual terminal outcome. A measured5,500-second additional CPU forecast reserve covers these repairs and a possible OpenAlex continuation, taking the conservative complete-card forecast to74,615.538343CPU seconds within86,400. GPU forecast stays24,615.600997within25,200. This is a planning allowance, not a charge. Original source-specific uncertainty/application evidence and independent review remain required.


## 2026-11-02T16:57:47.357181+00:00 — final pilot retention exception corrected

The independent audit found146,526,208bytes over the2GiB retained cap in one superseded M3 pilot. Six obsolete restart payloads were hashed and retired; pilot models/exposure/parity and full scientific results remain. Historical exception stays disclosed. [Current resource/inventory successor](closeout-final-20261102-v2.md); no scientific result, gate or spending refund changes.


## 2026-11-02T17:09:24.677632+00:00 — audited campaign closeout

[Completion](completion-20261102.md) closes all original admitted scientific/application obligations with explicit P2/equal-time/measurement limits. All numerical work is terminal, the owner service/timer are disabled, and final administrative deltas are charged once. The corrected historical M3 pilot storage exception remains disclosed. [Final brief](briefs/20261102T170924Z-completed.md).
