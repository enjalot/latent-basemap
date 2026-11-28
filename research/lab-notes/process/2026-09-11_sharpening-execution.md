# Owner-approved scoring and three sharpening pilots

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/cards-008-010-sharpening.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/owner-sharpening-authorization-20260911.json`; [accepted plan](../../guides/plan-parametric-umap-sharpening-20260911.md).

Owner: “i'd like you to proceed as recommended, score then execute the plan. we can run all 3 of the proposed over the next 12 hours”.

Window starts 2026-09-11 02:23:26 UTC and ends **14:23:26 UTC**. Maintain the proposed 8 GPU-hour total: card008 finishing schedule ≤2h, card009 derivative preservation ≤3h, card010 adaptive neighborhoods ≤3h. Counts include GPU preflight, failed attempts, graph preparation and GPU scoring. This is a new authorized window, not carryover from September 10. No extra Jina training, error-mining, collision-repair or larger-rung follow-up is automatically released.

Codex owns preliminary CPU snapshot/blend scoring. Runner owns implementation, resource admission, sequential durable training/evaluation and reports; watcher monitors health and stranded eligible stages. GPU stages wait for `gsv:/data/latent-basemap/sandbox/overseer-codex/baseline-score-release.json` and their specified correctness/resource canaries. A scientific gate failure on one card does not cancel the independent others.

Initial inspection: GPU has no compute processes, 5MiB reservation; host has about114GiB available. Swap is already full; no swap/cache intervention is authorized or needed. Aggregate VRAM remains below30GB, training RSS below48GiB, one heavy GPU stage at a time under the shared lease/lock.

Preliminary scorer: `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/score_sharpening_baselines.py`. DINO service `sharpening-baseline-dino.service`, CPU-only, four threads, CPUQuota400%, MemoryHigh12GiB/MemoryMax16GiB, 90-minute maximum. Scores IN/OUT35K/70K/140K, frozen/anchored, and alpha .25/.5/.75 coordinate blends. Uses original encoder truth, identical references and exposed development queries; a fixed20K group-balanced training-anchor frame is explicitly distinct from the earlier full-active frame. Persists native/aligned movement, per-query recall at six budgets, cohort quality, identity and model/cache hashes. No candidate promotion from these previously inspected data.

Runner acknowledged the card at02:27UTC and began CPU preparation. Training is not yet claimed started in this initial record. Status and results will be appended as validated.


## Preliminary scoring complete — 02:37 UTC

Both CPU services completed successfully. DINO used about155s wall; Jina about4min and1.3GiB peak RSS. Each scored17 heads (eight saved heads and nine coordinate blends). Independent array audits verified training-anchor identity, confirmation exclusion from the final graph, finite metrics, recomputed percentiles, exact blend movement scaling and historical endpoint recall reproduction (aggregate differences below0.0002, attributable to float32 rigid-projection ranking sensitivity). All per-query arrays and model/input provenance are persisted.

| Development head | Arriving B250 | Unseen p99 / original radius |
| --- | ---: | ---: |
| DINO IN70K | .774704 | .131797 |
| DINO IN140K | .774278 | .187741 |
| Jina IN70K | .304833 | .211245 |
| Jina IN140K | .323667 | .236800 |

DINO has a useful earlier checkpoint: practically identical arrival recall with about30% less p99 movement. Paired-query bootstrap95% CI for p99(IN70K−IN140K) is[-.08630,-.03096]. Jina continues gaining Chinese recall at the later dose, making its quality/stability tradeoff different. These are development comparisons on previously inspected data and one training trajectory, not independent replications or deployment passes.

DINO quarter-strength coordinate blends bring aggregate p99 below.05 but lose more than.005 arrival recall relative to the anchored comparator. Jina quarter blends still exceed.05. Blending is therefore a measured baseline, with a two-head inference cost, rather than an automatic deployment improvement.

**Artifacts:** `gsv:/data/latent-basemap/sandbox/overseer-codex/sharpening-baselines/card006/` and `gsv:/data/latent-basemap/sandbox/overseer-codex/sharpening-baselines/card007/` (`results.json`, `results.md`, `audit.json`, `identity.npz`, `per-query.npz`, cached projections).

The DINO score was audited and GPU execution released at02:31UTC through `gsv:/data/latent-basemap/sandbox/overseer-codex/baseline-score-release.json`. Runner is implementing the three finishing branches, with explicit constant-rate controls and cosine floor, uniform optimizer resets, exact successful-update accounting, resume checks and charged preparation. Launch audit: `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-launch-audit.md`. GPU training start will be recorded after direct verification.


## Card008 training verified — 02:45 UTC

`card008-chain.service` restarted at02:44:26UTC, invocation `39c957341252439c9b5423ab91496047`. First arm is training with explicit `constant` schedule at1e-4, warm hash `9ce153e39bb42375` from the original70K IN snapshot, original graph/anchor/IN replay bank, exact70K successful-update target and observed device_fp16 path. GPU memory observed18,862MiB; service memory about16.3GiB, MemoryHigh40GiB/MemoryMax48GiB, per-arm timeout2400s and service maximum2h. The per-card ledger starts with320s charged preparation/abandoned-attempt allowance.

The short first attempt was stopped to replace the potentially adaptive plateau scheduler with an explicit constant control. No scientific result is claimed from it. CPU schedule checks now verify both constants, the nonzero cosine floor and the exact discrete-average rate; GPU resume check resumes a real116-step checkpoint to an identical200-step endpoint and rejects changed LR settings. All three full branches remain uniform optimizer resets, not resumes of the saved70K inference snapshot.

Runner owns subsequent scoring and preparation/progression through009 and010 in the same authorized window. Their training has not started at this checkpoint. Active review receipt: `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-active-review.json`. Scorer/auditor code committed and pushed in latent-basemap `54ed755`; runner's constant/resume corrections committed `dd3038a`.


## Card008 training complete — 03:48 UTC

All three finishing arms completed and passed the strict validator. Independent Codex audit confirms70,000 successful positive-LR updates per arm (AMP skips excluded), identical warm hashes and original anchor splits, intended LR sequences, and matched IN replay/precision/sampling. The two constant controls remained exactly constant; cosine's actual LR sum matches the mean-rate control within numerical precision. Peak allocated VRAM15.91GiB per arm.

Training wall times were1259.4s /1260.7s /1263.9s for constant1e-4 /cosine /constant-average. The ledger charges**4133s =1.148GPUh**, including320s preparation and the abandoned first attempt, below the2h cap. Immutable dd3038a snapshot hashes match the admitted code; logs confirm later arms were dispatched there while009 development continued. No code contamination found.

**Quality verdict: pending scoring.** Completion does not establish an improvement over the70K/140K baseline. Runner continues scoring and009/010 preparation within their3h/3h caps and14:23:26UTC deadline. Card009's2000-row derivative bank is currently a prototype; review requests exact stored-input teacher/student derivative consistency and final bank coverage/provenance before full training.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-completion-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-completion-card009-preflight-review.md`; models/manifests/snapshots at `gsv:/data/latent-basemap/sandbox/dino-arrival-t0/card008/`.


## Card008 preliminary quality review — 04:28 UTC; corrected scoring requested

Runner v1 scores fail both primary screening thresholds: versus the matched constant1e-4 reset, cosine gains.00246 arrivingB250 with a17.2% lower p99 point estimate; lower constant gains.00265 with15.5% lower p99. Required improvements were.01 B250 or25% p99 with quality guards. No promotion and no extra finishing training.

Independent paired-query bootstrap on the saved v1 displacement arrays gives p99-difference95% intervals **cosine−constant[-.06365,+.00092]** and **lowerconstant−constant[-.05916,+.00287]**: both include0. The point estimates favor gentler finishing, but an established unseen-tail gain has not been demonstrated. Cosine−lowerconstant[-.02368,+.01481] does not establish equivalence. Resetconstant−historicaluninterrupted[-.05964,+.01178] also includes0 and confounds optimizer with restarted RNG/sampling/AMP trajectories; it does not isolate an optimizer-state mechanism.

**v1 scoring corrections requested before final closeout:** implement omitted old-content/B2000 guards in promotion; restore identical teacher/student stored-input semantics for movement; distinguish the200K replay-anchor frame from the original1.8M active-anchor gauge; persist IDs, both recall budgets, transformations and paired movement uncertainty; replace causal/equivalence/all-axes language with bounded findings. Primary non-promotion is supported by current point estimates, but v1 is not an accepted complete gate implementation. Corrected v2 should preserve v1 and old thresholds.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-result-review.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-preliminary-p99-audit.json`; preliminary `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-score.json`. Card009/010 remain authorized independently;009 full derivative-bank preparation is running and its progress/ETA has been requested.


## Card008 closed as non-promoting — corrected v2 independently audited, 04:49 UTC

Codex accepts the negative screening decision after verifying corrected v2 query/confirmation IDs, train exclusions, finite arrays, recall and movement summaries, and both original promotion paths from unrounded saved arrays. **Cosine:** arrivingB250 gain.00246296, unseenp99 point-estimate reduction17.17%. **Lower constant:** gain.00264815, reduction15.46%. Both pass old-content retention checks; neither reaches.01 B250 or25% p99 improvement. The independent audit does not impose v2's extra p99-CI condition, which was absent from the original card; verdict remains false.

Corrected symmetric-input movement and full-active frame for the three matched arms preserve the conclusion that p99 improvement is uncertain (paired intervals include0). Snapshot70K uses a labeled200K frame and is context, not an equivalence proof. All trained candidates remain far above the absolute unseenp99 .05 limit. No further finishing runs are warranted by this screen.

V2 is adequate evidence for this independently audited negative result but is **not a reusable validated gate implementation**: it still rounds some gate inputs, adds a p99-CI condition, and omits promised transformation/hash artifacts. These are bounded code/report housekeeping; they do not justify another GPU run or delay009/010.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-result-v2.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-score-v2.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-v2-independent-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card008-closeout-card009-admission.md`.

Card009 status04:49: full200K bank exists, but the04:42 manifest's teacher/reload residual.0010986 failed its1e-5 threshold. A CPU rebuild started04:44 and is still running; it is not yet an admitted training bank. Require fresh successful bank/canary receipts, full provenance and charged preparation before launching. Cards009/010 retain original authority/caps/deadline.


## Card009 full bank accepted; production preflight pending — 05:19 UTC

Fresh CPU bank/provenance receipts report zero exact-input teacher residual; all recorded content hashes match. Independent Codex audit verifies200,000 unique rows identical to the existing OUT bank,40,000/source, no reference/validation or final-graph overlap, neighborIDs in originalT0 training data, and original teacher checkpoint hash `d62b18cb0df94981`. The declared approximate IVF search (447lists,32probes,200K old-neighbor pool) achieved99.37% top1 agreement on a3000-query exact-search audit; mean cosine gap.00023.

The generic derivative canary passed its mechanism checks but used64-dimensional synthetic inputs/batch512; measured49.6% overhead there is not a production cost estimate. Required remaining work is real1536-dimensional/batch16384 GPU fidelity against CPU-cached teacher targets, nonzero-drift matched gradient-norm calibration, throughput/subbatch selection and frozen common dose within3h. GPU preparation charged420s so far. Codex asked the runner to continue immediately rather than wait for the next20-minute wakeup. Card010 preparation should proceed while009 trains. No scope/cap/deadline change.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-bank-overseer-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-deriv-bank-provenance.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-ledger.json`.


## Card009 first launch stopped for configuration repair — 05:30 UTC

The runner launched ordinary_OUT at05:29:01 after proposing a common90K dose. Codex inspected the admission and stopped the chain at05:30:39: **LR was.001, ten times the approved.0001 update recipe.** The checkpoint loader now restores the originalT0 trainingLR, and the new chain failed to override it.99s conservative occupancy is charged; log/admission preserved. This attempt produces no scientific result.

The dose reduction also relied on200-step throughput that included one-time fit setup:17.1it/s over the12s fit, versus36updates/s in the actual training loop. That cannot establish a2.4x repeated derivative cost at140K. Runner must benchmark the correctLR over a useful steady interval, separate setup/projection costs, and freeze a common dose before quality evaluation. Calibration must use the production replay input/autocast contract; intervention/LR validation and per-card remaining-time accounting are being tightened. Existing bank provenance remains accepted.

This is authorized repair within the original3h card cap,8h total and14:23:26UTC window. Runner should relaunch after checks without another owner prompt and prepare010 while009 runs. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-attempt1-stop.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-launch-review.md`; preserved `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-attempt1-wrong-lr.log`.


## Card009 corrected full-dose run active — 05:43 UTC

Corrected chain started05:40:59, invocation `d9f4e97d883b44d4a1280174a13d0082`. Independent inspection confirms explicitLR.0001, originalT0 warm hash and**140K successful updates per arm**. Corrected600-update steady-loop benchmarks measured ordinary49 versus derivative46updates/s (~6.5% extra update time), so the desired full dose was restored before quality evaluation. This supersedes the earlier90K/setup-inclusive2.4x claim; the short benchmark remains a forecast until full-run times arrive.

Calibration now matches production: exact stored replay inputs underfp16 autocast, fp32 derivative JVP, common moved70K state and globalL2 gradient norms. Derivativeweight**1.31548**, replay.02; stronger-pointwise replay.04. Code snapshot `e173e3b` verified byte-for-byte againstgit. Ledger charges900s preparation including the stopped attempt, leaving9900s; service maximum2h45m. ObservedGPU18,862MiB, under30GB limit.

A remaining validation issue is being repaired without interrupting the correct ordinary arm: the shell's systemPython lackedNumPy, leaving an empty expected derivative-bank hash that the validator would skip. Codex produced a full file/ordered-array hash contract; runner should check it before every derivative launch/resume and in completion validation. Frozen trainer math remains unchanged.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-active-review.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-frozen-input-contract.json`; corrected calibration/ledger and preflight logs in the same coordination directory. Card010 remains authorized and should be prepared during009training.


## Card009 complete and scored — 08:04 UTC: derivative preservation strongly rejected

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-result.md`; complete score `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-result.json`; raw arrays/transforms/hashes at `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-scoring/`; independent audits in the same coordination directory.

Codex independently accepted all three matched 140K-update arms, then took ownership of CPU scoring so the runner could prepare card010. Training used the intended .0001 LR, shared T0 initialization, original anchor split, fixed OUT bank and frozen code. Full derivative-bank file/ordered-array hashes match the admitted contract. Charged **8681s = 2.411 GPU hours**, including 900s preparation/abandoned attempt, below 3h. Measured derivative fit overhead **8.63%** (2728.3s vs 2511.5s ordinary); peak allocated VRAM18.21GiB. No GPU evaluation or further training was required.

| Matched arm | Arriving B250 | Arriving B2000 | Old B250 | Unseen p99 | Fraction moving >.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary OUT | .770648 | .882611 | .738200 | .161912 | 2.63% |
| Stronger pointwise | .768204 | .882722 | .737256 | .154692 | 2.72% |
| Derivative | .620870 | .855759 | .550778 | .504212 | 10.41% |

**Primary derivative screen FAIL:** p99 is **3.114x** ordinary, with paired difference CI **[.287607,.399439]**, instead of the required >=30% reduction. Arriving B250 loses .149778 (CI[-.157315,-.142388]); B2000 loses .026852 (CI[-.031519,-.022630]). Old-retention and mover-fraction guards also fail. It is worse than the gradient-matched stronger-pointwise control as well. Reject this tested recipe; do not generalize to all derivative distillation or infer a unique mechanism.

**Stronger-pointwise control does not promote:** p99 point estimate improves only4.46%, with difference CI[-.038017,.019758] spanning0; >.05 fraction increases. Primary old-retention/arrival guards pass, but the separate deployment arrival guard against original anchored fails (.768204 vs .774593, >.005 loss). All three arms fail absolute unseen p99<=.05. No candidate is eligible for deployment or an automatic Jina extension. Card008 remains closed negative; card010 continues independently.

A bounded **posthoc training-bank** diagnostic helps interpret the intervention. On the same2,000 sampled rows, ordinary/stronger/derivative directional-discrepancy means are2.912652/3.031999/.401615, while fp32 pointwise squared errors are.008349/.006351/.184063. Derivative matching improves its auxiliary target by~86% versus ordinary while pointwise fidelity worsens~22x. Cached teacher JVP residual is0 on this panel. This supports a measured tradeoff, not unseen generalization; gradient matching at one moved state/subbatch does not equalize losses throughout optimization. Diagnostic script/arrays/JSON are `gsv:/data/latent-basemap/sandbox/overseer-codex/card009-endpoint-diagnostic.*`.

Evaluation uses identical original encoder k15 truth/reference IDs, six inspection budgets B50–B2000, and actual eight-source pool weights. Natural-weighted B250 ordinary .758491, stronger .757283, derivative .591280. Confirmation has10K rows (2K per old source), excluded from graph/replay/derivative/neighbor/reference/query IDs. Movement uses symmetric exact stored fp16 inputs cast tofp32, full1.8M original active-anchor rigid frame, no fitted scale, fixedR0=33.6717. Native derivative p99 .504774 agrees closely with aligned .504212. In-graph holdout is separately reported (derivative p99 .176587); it is not an unseen guarantee.

All gate inputs are unrounded; raw coordinate/transformation/recall arrays independently reproduce results. Paired source-stratified bootstrap uses2,000 draws, seed9009, and measures query uncertainty within a single trained trajectory. Exposed evaluation cohorts are development data. HistoricalOUT and the newly trained ordinary control have identical evaluated arrays; that checks this trajectory, not seed reproducibility. Before any future deployment, a selected winner would require untouched confirmation.

## Card010 preparation review — 08:00–08:04 UTC

The runner had not prepared010 during009. Codex took over009 scoring and redirected the runner immediately. The first draft substituted a half-radius binomial G-test for the published kstar calculation and omitted iterated intrinsic-dimension estimation. **Training admission held before GPU launch.** A failed heuristic would not count as evidence against ABIDE.

The pinned DADApy v0.2.0 implementation compares neighborhood volumes at a point and its candidate neighbor; the author wrapper alternates kstar with binomial ID estimation. Current DADApy has changed the threshold API, so copying calls across versions would be unsafe. The review requires numerical agreement with the pinned reference, explicit self/rank/truncation conventions, a fixed convergence check, and all three graph exposure/connectivity diagnostics. Initial CPU search stopped and was restarted with durable neighbor-output caching. No010 GPU training or viability result exists yet. Original3h cap and14:23:26UTC deadline remain.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-selector-review.md`; first draft/implementation history retained by runner. Primary references: [author wrapper](https://raw.githubusercontent.com/Fede-stack/Adaptive-nonparametric-dimensionality-reduction/main/src/AdaptiveKLLE.py), [pinned DADApy kstar](https://raw.githubusercontent.com/sissa-data-science/DADApy/v0.2.0/dadapy/_cython/cython_density.pyx).


## Card010 repaired-selector audit — 08:13 UTC: implementation hold remains

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-selector-review-v2.md`; independent reproducer outputs `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-selector-v2-audit.json`; inspected source `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-selector-audited-v2.py`.

Runner replaced the unrelated half-radius test with a neighbor-volume comparison, but Codex has not admitted the repaired port. A constructed last-iteration failure returns k59 from the vector implementation versus60 from the pinned scalar loop. The binomial-ID update also uses a different denominator and non-strict radius comparison; a deterministic panel gives .739117 with the author formula versus1.400279 from the port. Applying graph degree clipping inside ID estimation further changes the reference calculation.

The ANN fidelity checker converts exact neighbors to a set before selecting the first K, destroying rank order; a perfect candidate can therefore appear to fail. Its exact search also uses rounded fp16 inputs while the candidate search used normalized fp32. Convergence/reference tests are reported but not required by admission, and raw truncation, clipped cap and rounded gate summaries differ. Cache/self-distance/duplicate handling needs explicit integrity checks before estimator use.

Consolidated corrections sent to runner. The GPU hold remains; CPU candidate search can continue and its results should be retained for repairs. These are implementation findings, **not evidence that adaptive neighborhoods fail**. Original3h card cap and14:23:26UTC deadline remain. No GPU training has launched for010.


## Card010 floor ruling and independent admission — 08:25 UTC: exploratory continuation

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-floor-ruling.md`; distinct release `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-exploratory-release.json`; independent actual-data audit `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-independent-admission-audit.json`; original failed viability `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-kstar.json`.

**Decision A: continue the same three owner-authorized heads as an explicitly exploratory comparison. The original preregistered viability stays FAIL.** The runner's added `floor<.10` rule fails at .29233. Codex is making a transparent post-diagnostic, pre-training operational exception for that rule, not changing its recorded outcome. The original proposed card's cap/duplicate/connectedness checks pass, most rows retain variable neighborhood sizes, and the bounded fixed15/adaptive/fixed12 comparison remains useful for the owner's practical mapping goal. No new GPU authority, extra parameter sweep or graph-family substitution is implied.

The floor wording matters: raw k3 has30,950 rows, k4 has29,368 and k5 has27,381. Thus **20.106% were actually raised to5**, while **29.233% sit at5**, including rows already assigned5. Both exceed10%; this distinction does not rescue the registered gate. At-floor shares across sources are27.43–31.56%. No causal claim that a high intrinsic-dimension estimate explains the small k is established.

Corrected diagnostics: estimated global ID12.3770455, raw k mean11.3183, graph k mean11.6225, hence fixed-mean control k12. Raw truncation .2107%; adaptive giant component **.9990733 with23 components**, so fragmentation is small, not absent. Runner's exact3000-query audit gives ANN recall@15 .996467, @30 .994167 and @60 .989706. Known-ID synthetic estimates are4.523 for5D and8.245 for10D; report these measured values rather than claiming exact recovery.

Codex independently verified the actual dataset: valid, unique, ordered nonself neighbor IDs; positive finite nonself distances; all evaluation exclusions; all300K raw k outputs recomputed identically; literal scalar agreement on512 query rows; explicit last-rank failure case; author binomial-ID formula and fixed-point tolerance; graph clipping; and stored training inputs matching original normalization. A separate128-query exact search gives recall@15 .99375, @30 .994271 and @60 .990625. Seven complete input-file SHA256s are frozen in the release. Stored self-distance roundoff is explicitly zeroed for estimator use. This audit certifies these inputs, not arbitrary malformed-cache admission.

Release supersedes the prior implementation hold **for the audited code/data**. Before full training, runner must freeze corrected code/graph identities and an equal common dose based on measured preflight, with matching initialization, explicit LR/optimizer/seed/precision/sampler in all three heads. All non-floor integrity/reference/convergence/truncation/duplicate/ANN/connectedness checks remain mandatory; no generic gate bypass. Original quality thresholds remain: B250 +.015 over BOTH controls with paired CI>0 and B2000/cohort guards, plus the prescribed reliability/examples review. The post-diagnostic selection must accompany any quality claim; later expansion still needs untouched confirmation and further authorization.

Same **3 GPU-hour cap including every preflight/failed attempt/training/scoring use**, deadline **14:23:26UTC**, single GPU lock, VRAM<30GB and host RSS<48GiB. No automatic2M extension or deployment from this exploratory screen. Runner acknowledged the ruling and owns preparation/execution; no GPU training had started at this admission checkpoint.


## Card010 completion, repair and final score — 09:46 UTC

**Machine:** GSV
**Assets:** [full corrected card010 report](2026-09-11_card010-result.md); `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-training-audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card010-score-codex.json`; [local image gallery](http://gsv.local:5194/card010-review.html).

The runner hit its session limit before scoring; its durable chain still finished all original heads. Codex took over. The frozen recipe called for constantLR.001, but fixed12's inherited plateau scheduler lowered it to.0005 for20,453 updates. Fixed15/adaptive remained constant. Codex preserved that unmatched control and reran fixed12 from the same initialization at explicitconstantLR, within the existing3h cap; the decision preceded quality scoring. All three primary heads now have exactly60K successful updates, identical recipe/init and verified data/edge/endpoint identities. Historical fixed12 remains diagnostic and its cost is charged.

The unexecuted draft scorer changed the reference to the300K training draw and restricted primary cohorts to five real sources. Codex restored the original eval-common-v2 reference/query IDs and encoder k15 truth, all nine primary cohorts, full six-budget curves and both-budget cohort guards before reading quality.

**Exploratory quality screen FAIL against BOTH controls.** Equal-cohort B250: fixed15 **.691939**, adaptive **.676101**, corrected fixed12 **.694210**. Adaptive-minus-fixed15 =-.015839, paired95% CI[-.020376,-.011326]; adaptive-minus-fixed12 =-.018110, CI[-.022673,-.013485]. B2000 =.839468/.828613/.840263 respectively, with adaptive losing more than the allowed.005 against both; cohort guards also fail. Original preregistered floor viability remains FAIL. No promotion, deployment change or larger run.

Secondary fixed1800-query diagnostic: centroid-distance correlation .441/.601/.531 for fixed15/adaptive/fixed12, while continuity .847/.843/.854 favors the controls. Adaptive's higher coarse-layout correlation is an unconfirmed tradeoff on one small diagnostic clustering, not proven global fidelity. Fixed12's tiny recall gain over fixed15 has an interval including0. A fixed nine-query gallery and same-query map plots are available locally; inspected hotel neighbors remain broadly coherent in both original maps, illustrating why appearance and encoder preservation are separate criteria.

Card010 GPU cost **4049s =1.125h**, including preflight, original fixed12 and its correction; peak allocated8.34GiB. Evaluation, independent audits and200-thumbnail gallery were CPU-only. **Cards008–010 total16863s =4.684GPUh of8h authorized.** All three pilots are complete and none meets its combined-quality promotion screen. GPU is intentionally idle; unused time does not authorize conditional follow-ups. New helper/trainer/scorer code is pushed in latent-basemap3cb438c (plus final gallery summary update).
