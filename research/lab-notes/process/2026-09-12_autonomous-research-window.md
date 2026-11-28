# Autonomous research window, September 12–13

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/owner-autonomous-24h-20260912.json`; rolling ledger `gsv:/data/latent-basemap/sandbox/overseer-codex/cards-24h-window-ledger.json`.

The owner authorized autonomous research from **2026-09-12 01:52:44 UTC to September 13 01:52:44 UTC**, including issuing further experiments as evidence arrives. This supersedes the completed Cards011–013 tranche's no-new-training hold. Codex owns scientific decisions and final audits; the runner prepares and executes admitted cards. Useful GPU work should continue while CPU preparation, scoring, literature review and band analysis overlap. An idle interval is recorded and investigated, not filled with an uninformative run.

One heavy GPU job runs at a time under both existing leases. Aggregate GPU memory stays below 30 GiB and host RSS below 48 GiB. Each card has a cap, frozen scientific recipe, completion validator and honest promotion gates. GPU occupancy and CPU scoring time are recorded separately. Durable dispatch and monitoring timers retry delivery without clearing terminal drafts, alert on idle periods, and enforce the window end alongside per-card deadlines. The original confirmation reserve remains untouched until a candidate is selected.

## Initial allocation

| Card | Question | New GPU work | Cap | Status |
|---|---|---|---|---|
| 014 | Does half-strength local scaling preserve the useful radius signal with fewer neighborhood costs? | Actual and shuffled square-root radii; original 2D baseline reused; 60K updates each | 1 hour | Training began 01:57:16 UTC |
| 015 | Does 3D improve the local-scale tradeoff? | Three matched 3D heads: baseline, actual radii, shuffled radii; 60K each | 1.5 hours | Issued; prepare while 014 trains |

Both use the existing 300K DINO substrate and fixed graph. The new prospective screen requires a radius-correlation gain of at least .05 with positive paired uncertainty, continuity and source-level recall guards, and explicit protection of the largest encoder-radius deciles. This does not reinterpret Card013's failed .10 threshold. A passing development screen makes a candidate for confirmation, not a deployment claim.

Detailed immutable plans: `gsv:/data/latent-basemap/sandbox/overseer-codex/card014-weakened-scale.md` and `gsv:/data/latent-basemap/sandbox/overseer-codex/card015-scale-3d.md`.

## Parallel analysis and next branch

The band analysis remains CPU-only. Its radius follow-up finds that the selected gym and clothing corridors have smaller encoder radii than their matched controls. The sparse-query weakness of Card013 therefore does not by itself explain those bands. Card013's continuity cost and sparse-query recall cost also peak in different radius strata. Next, the same fixed band/control queries and reference will be evaluated through the three matched Card013 heads.

Literature work is checking APPA's projection-density prior against our earlier distillation failures. A possible follow-up is compression of an already trained neural teacher, with separate controls for regression loss and sharpening. This is under design, not yet admitted or launched. Additional allocations and outcomes will be appended as decisions become concrete.

## Execution caveat

Card014 records loaded source hashes but imports the live repository; a Git HEAD assertion alone is not executable isolation. Core, sampler and HEAD are held unchanged through its two arms. Card015 is instructed to use an actual frozen checkout and verify loaded module paths. This limitation is recorded without retrospectively upgrading provenance.

## 03:08 UTC — first result, continuous queue, and band measurement correction

Card014 completed in 1,984 seconds of charged GPU stages. It failed: half-strength radii gained .04937 radius correlation but lost .00612 B250 and .00885 continuity versus ordinary. Sparse-query losses also failed the guards. The independent numerical audit passed. See [Card014 result](2026-09-12_card014-result.md). Further 2D strength sweeps on this recipe are stopped.

Card015 is training its three matched 3D arms in an isolated checkout. A short initial baseline was stopped and charged after finding two different hash formats being compared; the same scientific initialization and recipe were preserved. Runtime/source repair is logged at `gsv:/data/latent-basemap/sandbox/overseer-codex/card015-hash-format-repair.md`.

Card016 is admitted and durably queued after Card015: three compact teacher approximations (MSE, L1, L1 plus an APPA-inspired prior), 20K updates each, with fixed data and separate model-only speed and CPU quality tests. Cap45 minutes; no new embeddings/graph. Runtime source is pushed in latent-basemap commit e7dd4aa. Card017 is issued and preparing source-matched uniform/geometric/hybrid 300K training draws on CPU; the full-D head and graph remain unchanged. Its 90-minute GPU cap and prospective guards are in `gsv:/data/latent-basemap/sandbox/overseer-codex/card017-training-support.md`.

The Claude runner exhausted session credits until03:40 UTC; Codex took over execution and scoring without waiting. Separate worktrees and durable systemd queues avoid mutating active code. CPU reporting is independent of GPU progression. No result has been promoted.

Band follow-up isolated a coherent gym core, but the strict detector rejects it because long straight probes reach sparse tails missing from the small reference sample. Every failed disk contains actual corpus points. Their overlapping union has248 rows and about.478 expected reference samples; this is a sampling-scale illustration, not a p-value. Existing 2D/3D heads retain strong local elongation. See [axial cohort](2026-09-12_band-axial-core.md) and [probe diagnosis](2026-09-12_band-probe-path.md); gallery updated at http://gsv.local:5194/band-review.html#axial-core.

## 15:18 UTC — fresh2M evidence,4M running and efficiency follow-ups queued

The most convincing positive result so far is half-strength local-scale training in3D: the2M candidate passed both development and fresh-query gates. Card031 fresh confirmation gives radius-correlation gain+.081923, B250+.005704, B2000+.003222 and continuity+.003831, all with positive paired intervals;957 independent checks pass. This still uses a250K reference and the same training seed. [Fresh result](2026-09-12_card031-result.md).

The4M ordinary/half comparison is running at a fixed800K dose each. Ordinary400K has B250.753253; its increase over200K is small. Intermediate CPU scoring is automatic and cannot promote an alternative checkpoint. [Fixed dose frontier](2026-09-12_card036-dose-frontier.md).

Full-corpus projection and nested-reference scoring are queued to connect development measurements with practical103.8M behavior. A fresh4M confirmation panel is reserved and opens only if the final development gate passes. Card034 tests a grouped relative-neighbor objective; Card038 tests direct compact graph training after earlier coordinate-distillation failures. Both have frozen CPU evidence and conditional real-device/cost admission.

Many branches remain honest negatives: full-strength scaling traded away continuity/sparse recall; learned normalization improved recall but failed continuity; fresh leaky activation lost recall; local-shape-floor training failed its guards. No public model has been replaced during this window. The narrower collapsed-fireworks repair and bounded image update are separate evidence streams, not proof that global banding is solved.

Root currently owns execution/scoring while the runner is session-limited. GPU training continues in isolated source, with both leases and a single cumulative ledger. The hard window remains September13 01:52:44UTC. This is an interim entry, not completion.
