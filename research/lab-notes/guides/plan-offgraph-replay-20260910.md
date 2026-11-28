# Cards 006/007 — preservation replay beyond the training graph

Status: OWNER AUTHORIZED for implementation and execution after bounded readiness.
Owner instruction on 2026-09-10: “yes, lets do that experiment, can we also do an analogous one with jina and languages?”
This explicitly supersedes the previous CPU-cost-only hold for these two cards.
Codex owns design/review/canonical logs; runner implements and executes; watcher monitors.
No further owner confirmation needed for these stages. No extra sweep, new embedding,
new base model, larger graph, or repeated-growth chain is included.

## Question and controlled intervention

Does teacher preservation on old content OUTSIDE the graph-training set reduce
movement of wholly unseen old content better than equally expensive extra
preservation on graph-training content, without sacrificing arrival quality?
This tests coverage beyond existing anchors, separating it from merely stronger
regularization. Card006: DINO full1536 real→synthetic; Card007: Jina768 Chinese arrival.
Use each card's ORIGINAL pre-arrival checkpoint and FINAL graph. Start each new
arm independently from that checkpoint, never from yesterday's updated endpoint.
Keep the existing .02 anchor loss, active/holdout split, seed42, batch16384,
140000 attempted steps, LR and objective identical to its original update.

Run TWO new matched arms per domain:
- IN replay control: 200K original active-anchor rows, with old-model targets.
- OUT replay treatment: 200K extra old-content rows outside BOTH original and
  final training draws, with old-model targets. No new-language/source replay.
Additional replay loss in BOTH arms: .02 * mean(sum((f(x)-old_target)^2, dim=coords)).
Use 819 replay examples per optimizer attempt (floor .05*16384), sampled with
replacement from the fixed bank using an independent identically seeded RNG.
Keep native target scale; no arbitrary radius rescale in training. Teacher is
frozen; cache its predictions and row IDs. Off-graph replay inputs enter ONLY
this consistency loss: do not append them to graph/negative sampling populations.
Do not add replay as a separate optimizer step or change graph exposure.

200K bank distributions must match between IN and OUT:
- DINO: 40K per old source: laion/coyo/commoncatalog-cc-by/megalith10m/cc12m.
- Jina: 10K per old language (English plus 19 non-Chinese languages). English
  registers follow original S0 active-anchor proportions, recorded before training.
Verify availability; if a named stratum cannot supply its count, stop with exact
count and propose a bounded correction BEFORE drawing/training. No silent resampling
of missing strata or count/weight changes. No mining sealed failures into replay.

Implementation scope: explicit optional external replay loss/input hook, preferably
isolated behind default-off configuration. Existing no-replay path unchanged.
Do not simulate this by appending disconnected rows to X: it can alter negatives.
Both arms use identical added forward/backward work and independent replay RNG;
validate graph/negative RNG stream equality on a tiny canary. Preserve all inputs,
bank/global IDs, teacher-target hashes and warm-state hashes in manifests.

## Assets and preflight

Card006 reuse card005 T0/final/anchors/controls, pool-20m DINO1536:
/data/latent-basemap/sandbox/dino-arrival-t0/champion-bs16k/model.pt
/data/latent-basemap/sandbox/dino-arrival-t0/updates/
/data/latent-basemap/substrates/dino-arrival-{t0,final}/
/data2/monet/pool-20m/ and /data2/monet/eval-common-v2/
Read card005-closeout.md first: Codex fixed scorer and archival postprocessor to
share card005_gates.py (plus regression test); do not overwrite or duplicate fixes.

Card007 reuse card004 S0/final/anchors/four controls and original multilingual
seal; resolve literal paths/ID spaces from card004 manifests, record them in
readiness. S0 has no Chinese; final is the existing proportional2M draw that
replaced 50K rows. This remains a fixed-size language-arrival update, not count growth.
Keep that design to isolate replay rather than confound it with a changed graph.

Both replay banks exclude EVERY original sealed reference/query. OUT banks also
exclude both training draws; IN banks use ACTIVE anchors only, never anchor holdouts.
Use persistent IDs with explicit joins; DINO seal ref_idx/val_idx are pool positions,
not MONET id values. Never assume row-prefix identity. Teacher targets must come
from matching original T0/S0 at identical preprocessing, not fresh-final.

Before training, freeze a second wholly unseen confirmation set (movement only):
DINO10K, 2K/source; Jina20K, 1K/old language. Exclude original/final graph, all replay
banks, and entire existing seal. Select without inspecting drift. Save IDs/hash;
compute old-head target coords, do not use these points in any loss. Existing seal
is already inspected; explicitly report it as follow-up evaluation, not untouched
confirmation. Do not inspect confirmation treatment outcomes until recipes fixed.

CPU canaries at BOTH 1536/768: exact target/row identity, finite target scale,
external replay gradient reaches student but not teacher, replay disabled restores
old path, graph/negative sampling RNG untouched, exclusion assertions, checkpoint
save/reload. Audit fully unseen Jina baseline movement first; do not assume it has
the DINO tail. A low baseline tail is a legitimate negative/control result.
Cache replay banks FP16 with bounded staging (DINO ~0.61GB; Jina ~0.31GB per bank)
and targets FP32, not full-corpus arrays. Use normalized disk substrates and chunked
conversion; avoid duplicate full FP32 arrays. Existing L2 preprocessing retained.

## Evaluation frozen before any training result

Primary causal comparison: OUT versus IN at fixed final attempted-step budget.
Also include existing frozen, original anchored, unanchored and fresh controls
where saved provenance matches, without retraining any of them.

Movement: fixed original T0/S0 full-map centroid-p90 radius, rigid rotation+translation
fit on ORIGINAL active anchors only; no scale fit. Apply same transform to all
cohorts. Report active, graph anchor-holdout, replay, old sealed queries and new
confirmation set SEPARATELY, per source/language and equal-cohort aggregate.
Persist per-point displacement and IDs, mean/p95/p99, fraction>.05 and>.10 radius,
paired bootstrap intervals for OUT-minus-IN tail statistics. Query uncertainty
is not seed uncertainty. Report raw native-coordinate displacement too as a
secondary diagnostic; rigid frame alignment is the historical primary instrument.

Coverage-hypothesis success: OUT p99 <= half IN p99 on the NEW confirmation set,
with paired-bootstrap CI for p99(OUT)-p99(IN) wholly below zero. Report whether
this also holds on previously inspected old sealed queries. If baseline has no
material tail, do not describe a small ratio fluctuation as a deployment breakthrough.

Deployment candidate requires ALL:
1. Confirmation old-content mean movement<=.01 and p99<=.05 radius (also show
   each cohort so aggregate cannot conceal language/source-specific movement).
2. Existing-seal old-quality equal-cohort mean loss<=.005 and worst cohort
   loss<=.01 versus frozen, BOTH B250/B2000 (Vietnamese explicitly for Jina).
3. Arriving aggregate quality no worse than ORIGINAL anchored by .005 at either
   budget; positive B250 gain over frozen with paired CI>0. Jina additionally
   retains original Chinese gain>=.03. All are unrounded computed thresholds.
These are NEW replay-experiment criteria for a different question; they do not
retroactively pass or relax cards004/005. In particular card005's original .03
synthetic-gain gate remains failed even if a replay deployment candidate passes.
Report deployment and coverage-hypothesis verdicts separately.

Use fixed original-HD truth/reference/query support, save paired recall arrays.
Show all cohort deltas and original language/source weighting, plus corpus-weighted
summaries separately. Cross-language (Chinese→other languages) and synthetic→
non-arriving recovery keep exact prior definitions; persist hit/denominator arrays
for paired uncertainty this time. Do not infer density sinks/OOD from recall alone.

Save update checkpoints at 35K/70K/140K attempted steps, with optimizer/scaler/RNG
state for safe resume and scheduled/succeeded/skipped counters. The 140K endpoint
is the preregistered comparison; earlier checkpoints are diagnostics, not an
opportunity to select the best seal result. Exact counters/stop reason required.
Fail-closed completion checks: all arms/artifacts fresh, finite, matching identity,
boolean gates evaluated; false gate is honest DONE, missing/failed arm is not.

## Resources and progression

Expected four updates ~3–4 GPUh combined, inferred from prior 35–40min updates
plus extra replay cost; this is an estimate, not a measured benchmark.
Batch HARD cap 5.5 GPUh including canary GPU benchmark/teacher projection if used,
no more than 1.1 GPUh per update. <=.6 GPUh total preparation/bench/projection;
remaining .5h is overhead reserve, not extra arms. Keep cumulative003–007 <=14
occupied GPUh and finish GPU stages before 2026-09-11T00:52:05Z. Read live measured
ledger; whichever cap is reached first stops new stages. CPU prep/eval separate.
After CPU canaries, one short GPU throughput/memory preflight per dimension
(max2min each, within prep cap), then predict full endpoint cost. If it cannot
fit stage/batch caps, stop with exact measured estimate rather than silently lower
dose or leave a stage running. Saving an incomplete checkpoint is not a passed arm.

One heavy job under /data/latent-basemap/sandbox/.gpu.lock, honor live lease and
all agent GPU coordination states. VRAM aggregate<=30GB, MemoryHigh40GiB/Max48GiB,
CPU scoring<=4 threads, prep<=8, disk headroom checked. Teacher cached, not resident
second network during updates unless tiny-canary memory measurement permits and
there is a demonstrated reason. No host-wide cache/swap changes.

Order: implement shared optional replay + CPU canaries and freeze both configs;
card006 IN then OUT; card007 IN then OUT. CPU Jina preparation may overlap DINO
training only if combined host memory headroom is explicitly checked. Durable
systemd progression, exact-invocation deadlines, clean stop and resumable outputs.
Proceed immediately once readiness passes; no extra owner permission wait or
watcher-tick dependency. A failed scientific gate on006 does NOT cancel007;
a correctness/resource failure in shared machinery DOES pause both until fixed.

Deliver readiness+hashed configs before first GPU update, then one consolidated
report per completed card with receipts/costs/limitations via native Codex queue.
Healthy status to runner-status.md, no ACK loops. Codex owns canonical latent-labs
entries. Also commit the reviewed runner script bundle coherently (include new
card005_gates.py/test with its callers); do not sweep unrelated files into commits.


## Implementation clarification — 2026-09-10, before replay training

Model-adaptive ranked negatives may differ after trained weights diverge. Match
RNG streams, schedule and algorithm; do not freeze ranking or claim permanent
negative-ID equality. Current heads have dropout/batchnorm disabled.

Preserve35K/70K/140K exact-step diagnostic snapshots outside checkpoint pruning.
They may be labeled inference-only; use separate tested epoch-boundary full-state
checkpoints for resume, including replay RNG and validated bank/config hashes.
This explicitly permits the existing safe resume boundary and avoids changing
training semantics solely to add mid-epoch resume. The140K endpoint remains fixed.


## Completion and counter clarification — 2026-09-10

Both domains completed; no coverage or deployment promotion. See the dated DINO
and Jina replay process logs. The configured140K core cap advanced successful
positive-LR optimizer updates, not all attempted batches: DINO140067/140064 attempts,
Jina140056/140062, each140000 successes. Reporting corrected this terminology;
training implementation/dose was not changed after results. Both step snapshots
and epoch resume files were retained. Codex completed CPU scoring after the runner
hit its session limit; final shared scorer commit77ddfd4.
