# Fresh uniform-negative training: Card085 release

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card085-release.json`, `gsv:/data/latent-basemap/sandbox/card085-code`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card085-root-queue.json`.

At14:35UTC root released Card085 behind the still-running Card084. The delayed14:14 runner research review is incorporated; it is not a second allocation. Scoped historical records contain no matched fresh DINO2M3D ranked/uniform comparison:018/023/033 use ranked fresh training and073/075,079–083 are continuations. An earlier6.25M MiniLM2D ranked/no-rank comparison favored ranked training, which argues against a universal claim about uniform negatives.

The new experiment asks whether uniform negatives work from the untrained initialization or depend on ranked pretraining. U400 trains400K successful updates at constantLR.001 from the original023 initialization, on its existing2M support, fixed15 graph and half-strength radii. U400→U60 then explicitly resets the optimizer and trains60K more at1e-4. Historical023 R400 and075 R400→U60 are the stage-matched controls. This compares practical policy histories, including weighting and RNG consumption; it does not isolate a sampler mechanism or provide a full factorial.

CPU provenance checks27/27 pass and root independently reran the35 CPU execution contracts. Original initialization tensors reconstruct exactly; original023/075 checkpoint LR, successful doses, optimizer settings and loaded source agree with the proposed historical configuration. Runtime76dfbda is isolated and485 source files are bound. The root release binds76 runtime/input/scorer/provenance files. CPU compatibility is not proof of numerical GPU compatibility: the chain must compare original/proposed runtimes in separate processes on full2M support, from both fresh starts and genuine retained epoch checkpoints, before training. Model, optimizer, scaler, scheduler, sampler/RNG states and counters must match exactly. Short replay does not reproduce the entire historical run, and the temporary replay payloads are deleted after the comparison; comparison receipts remain.

The chain also requires real mid-epoch/epoch resume and wrong-identity device controls, then full-data500/3500-update throughput measurements. Initial finish timing uses an explicitly labeled untrained-parent cost proxy; a mandatory second finish preflight uses the actual validated U400 endpoint. Full400K+60K must fit10,800 occupied GPU seconds including preparation/controller and failed attempts, with cumulative stage ceilings9000/1500 seconds. No dose truncation or automatic replacement ranked arm is allowed. Global VRAM stays below30GiB and process-treeRSS below32GiB. Both actual external GPU locks are required. The durable launcher waits for084 to terminate and the GPU/leases to be free; the23:50:55UTC owner deadline is unchanged.

Root froze two prospective comparisons on the existing10,660-query/250K reference and1800-point panel. Each requires rank-overlap AUC gain≥.005 with paired97.5% interval lower>0; all existing recall, source, sparse, trustworthiness, continuity, radius and global-correlation guards apply against the stage-matched control and original023. Nine gate-only contracts pass, including rejecting a mismatched400K-versus460K comparison. These are exposed development data, point guards are not confidence-bounded noninferiority, and any promising result still needs separately frozen confirmation. No quality verdict or public replacement is made by release.

Root's first release-script invocation used system Python, which lacks NumPy, and stopped before creating a release or launching work. Rerunning with the project interpreter created the immutable releases successfully. The root CPU scorer and independent auditor have their own persistent waiter and16GiB limit, allowing scoring alongside the next32GiB GPU process within the48GiB joint research ceiling. The runner is assigned a read-only device-receipt review; it will not edit or duplicate the released runtime or scorer.

## 14:40 UTC — predecessor validated; device chain started

Card084 finished both60K positive-LR arms with strict validation, constant1e-4 and actual deviceFP16. Each recorded23 bounded AMP skips and zero nonfinite-model-gradient skips; total accounted occupancy was2312.183seconds including preparation/controller. This is execution evidence, not a quality verdict. Root started its separate CPU scoring and audit.

Card085's released chain started14:40:06UTC after084 became inactive and freed both leases. Original/proposed full-support historical replay is running before any new production training admission. The first fresh023 comparison progressed to the retained epoch20 comparison without a failure. Root retains device gates unchanged. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/cards084-085-root-handoff.json`.

## 14:50 UTC — resource-only retry released and started

Initial admission stopped on the finish allocation, not the overall budget or any quality result. The full attempt, release and fresh device proofs are preserved under `gsv:/data/latent-basemap/sandbox/overseer-codex/card085-attempt1-admission-stop`. Its318.789525 actual occupied seconds remain in the same cumulative ledger. Root approved fresh8700/finish1800seconds within unchanged10800total, preserving full400K+60K doses and all scientific and quality conditions.

The revised runtime87c5429 changes only budget-related bounds, the budget-addendum identity, CPU assertions and preflight limits. Root reviewed the diff, verified the frozen manifest and reran37 CPU contracts.77 file bindings include the immutable budget addendum. Attempt2 started14:50:01UTC under both leases. It repeats historical device replay, resume canaries and full-data timing with fresh receipts; repeated preparation remains charged. The actual-U400 finish preflight is still mandatory. No quality gate has been relaxed and no production result exists yet. Revised release artifacts are archived in `retry-stage-reallocation/` alongside this log.

## 14:55 UTC — full-dose admission passed; fresh training started

All revised-runtime receipts are fresh and match the immutable release. Historical replay96/96 and resume/identity29/29 pass again. Measured estimates are7467.748s fresh and1214.187s finish, plus the separately reserved240s actual-parent finish recheck. Root independently verified receipt hashes/freshness and cumulative equations for8700/1800 stage limits and10800total. Admission ledger732.676s includes current reservations, not purely consumed time; the original318.789525s remains charged. Fresh400K production training started14:55:18UTC at constant.001 on actual deviceFP16. This is an estimate and execution admission, not a quality verdict.

The runner is now assigned a CPU-only archival/implementation audit of binary versus fuzzy positive graph weights in the modernDINO recipe. No new graph-weight experiment is admitted. Root's primary-literature follow-up records counterevidence: the effective-loss analysis warns against assuming detailed fuzzy memberships must improve maps, and its within-batch parametric negative-sampling assumptions differ from our global-uniform noise. Weighted positive exposure and fractional BCE targets must be distinguished. The note and source links are archived with this update.085 stays frozen.

## 16:46 UTC — fresh400K endpoint completed and validated

Fresh uniform-negative2M3D training reached exactly400,000 successful constant-LR0.001 updates with176 AMP skips and zero separately recorded nonfinite loss/gradient skips. Fit wall6589.406s; charged stage6597.865s includes controller/validation overhead. These are timing records, not pure matrix-compute time or a quality verdict.

Root checked the explicit fresh validation receipt and its chain-bound hash. The finishing preparation points to the actual fresh model5a1e61b8, with state6eafd2a3 matching the completed head and optimizer state not copied. The actual-parent500/3500-step finish preflight is running; the earlier planning receipt markedactual_stage_parent=false must not be mistaken for that gate. Full Card085 completion still requires admitted60K finishing and strict endpoint validation before the independent CPU score/audit.086 then088 remain queued.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card085-fresh-root-review.json`, `gsv:/data/latent-basemap/sandbox/card085-train/fresh/validation.json`, `gsv:/data/latent-basemap/sandbox/card085-train/finish/preparation.json`.

## Both stages complete, 2026-09-13T17:04:41.121859+00:00

Fresh400K and actual-parent finish60K are TRAINED_VALIDATED. Root independently checked stage receipt freshness/hashes, exact dose and LR, the finish parent hash and cumulative caps. Total charged occupancy8315.745s is below10800s, including preserved attempts and preparation; this is not pure optimizer time. CPU scoring is running separately. Card086 automatically started its reviewed device/admission chain at17:04:11Z; Card088 remains queued after it. Quality is pending, so no model promotion follows from training completion.

## Audited quality result, 2026-09-13T17:08:59.641351+00:00

Neither candidate promotes. Fresh uniform400K improves R_NX AUC by0.010529 versus ranked023 (paired97.5% CI[0.006032,0.014966]), but B250 equal-nine recall declines0.005855 and source/sparse guards fail. Its60K gentle finish has AUC0.291906 versus historical ranked-then-uniform0.291491: difference0.000414,97.5% CI[-0.003468,0.004155]. All finishing retention guards pass, but neither primary improvement bar does. This is absence of demonstrated advantage, not an equivalence proof. Root verified score/per-query hashes against the independent audit and reproduced primary AUC and relevant recall differences. No public replacement.

## Public preparation article update

The live research exploration at http://gsv.local:5194/explorations-measuring-quality now explains the085tradeoff and provides a compact downloadable result/guard JSON. Browser checks confirm the route remains intact, current numerical prose and evidence load, stale running status is absent, and there are no page exceptions. Content validation passes. Moonshine article commits are local (no configured remote); latent-labs evidence is pushed separately.
