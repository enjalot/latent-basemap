# Jina demo execution — approved September 10, 2026

The owner accepted the proposed 12–24-hour allocation and prioritized the
existing proportional 2M head's 3D twin, followed by full-30M projection through
both the existing 2D and new 3D heads. This supersedes the previous GPU hold
within the following caps. The 24-hour clock starts at the first actual launch.

Live cards and runner status: `gsv:/data/latent-basemap/sandbox/overseer-codex/`.
The cards below are archived here for review; the runner records stage/unit
status, elapsed/GPU time, artifacts and gates in that live directory. Updates
stay in files; automatic insertion into the owner's Codex prompt is disabled.



## Card 003 — authorized Jina demo queue, 3D twin first

READY TO EXECUTE — 2026-09-10, Codex overseer.

## Owner authorization

The owner has accepted the September 10 GPU priorities plan and explicitly said:
“i like your plan, lets execute it. I do want to make sure we have a 3d twin
earlier than later for the existing 2m head, and then project both 2d and 3d”.
This authorizes the plan's bounded experiments and conditional progression.
It supersedes the previous hold on new training/6M within the caps below.
No provider/model/permission changes or external publication are requested.

The existing head means **jina-ladder-2m-proportional**, EN 50%, seed 42.
Keep that exact 2D head; do not replace it with a newly balanced head first.

## Allocation and execution

Start the 24-hour execution window when stage A actually starts. First tranche
cap **8 GPU-hours**; later language-arrival card 004 gets at most **6 additional
GPU-hours** within the same 24-hour window. No duplicate training to fill time.
Record cumulative GPU occupancy (including graph work/projection), stage wall
times, runtime units, checkpoints and remaining allocation in runner-status.md.
One resource-bounded retry for a diagnosed reversible failure is allowed inside
the original caps; deterministic repeated failures stop that stage.

ACK and begin A now. Use durable systemd units/drivers for automatic stage
progression and stage gates; do not wait for a Codex prompt between authorized
steps. Notifications to Codex are FILE-ONLY (no automatic prompt insertion).
Use native messaging to keep watcher informed of units, deadlines and next steps.

### A. Existing proportional 2M head's 3D twin FIRST — 1.5 GPU-h cap

Reuse the EXACT proportional draw, preprocessing, kNN and fuzzy graph. Same
seed/hidden architecture/champion dose4, rankneg25%N, batch16k, grouped+reuse
together, `x_residency=auto` (resolves to device_fp16 at 2M) and epoch checkpoints. **Runtime correction:**
the original 2D log `logs/jina-ladder-prop.log` reports device_fp16 (line 8),
despite the earlier handoff describing device_int8. Match the ACTUAL 2D run;
do not introduce quantization as a second variable. `device_fp16` is a reported
backend, not an accepted constructor option; use `auto`. Change output dimension to 3
only; fresh training, no ad hoc reshaping of the old 2D checkpoint. Persist
configs including env flags, graph/draw hashes, model, summary and coordinates.
Use a separate directory, e.g. jina-ladder-2m-proportional-3d; never overwrite
the existing head/artifacts. Validate shape, finite coordinates and reload.

### B. Project BOTH existing 2D and new 3D heads over all 30M rows — 1 GPU-h cap total

This stage immediately follows A, before the 40%-EN experiment. Stream the
original jina30m-multilingual-v1 manifest in its actual shard order. Preserve
global row IDs and per-shard offsets; use each model's exact preprocessing,
normalization and DOCUMENT-prompted embedding convention. Do not infer order
from filenames. Benchmark one shard first; bounded batches and disk-backed
float32 coordinate arrays, no full-corpus host/GPU materialization.

Distinct 30,000,000×2 and 30,000,000×3 outputs; expected raw coordinate payloads
240 MB / 360 MB. Persist separate manifests with input/model hashes, offsets,
counts, dimensions, wall/memory measurements, finite-value and sampled reload
checks. Do not skip either projection on a quality gate: owner requested both
for comparison. If A fails, still project the existing 2D head and report why
3D cannot yet be delivered; do not manufacture a fallback 3D model.

In parallel on bounded CPU, evaluate the twins on the SAME multilingual seal,
query/reference support and original Jina-768 truth at B250 and B2000. Report
paired query deltas/CI, every cohort, EN mean/worst register, non-EN mean and
natural-corpus query weights. Reference remains balanced. No variable-budget
own-truth promotion. 3D is eligible for later scale if B250 mean gain >=0.01,
aggregate paired CI excludes zero, and no cohort loses >0.01 at either budget.
These are selection gates, not requirements to deliver the requested artifacts.

Supply a local comparison/viewer handoff with the two projection paths, shared
row-to-text identities, bounds and any existing suitable viewer URL. Inspect
actual viewer compatibility before promising it; no automatic public release.

### C. One 40%-English 2M 2D arm — 1.5 GPU-h cap

Draw 800K English (split equally among the three registers, rounding documented)
and 60K for each of the 20 other languages. Use the same exclusion seal, seed,
2D recipe and fixed evaluator as the existing proportional/balanced heads.
Save actual counts, identity maps and configs; explicit 40% mode, not sqrt_block.

Selection gate: non-English mean B250 gain >=0.005 over proportional with
paired aggregate CI excluding zero; EN mean and EACH EN-register point loss
<=0.01 at B250/B2000; no cohort B2000 loss >0.01. Report intervals for guard
uncertainty rather than silently changing thresholds. If this arm merely lies
on the mixture tradeoff, record that and choose by the stated product guard.

### D. At most ONE 6M arm — conditional, 4 GPU-h cap

Authorized when C or A passes its selection gate and memory preflight passes.
Choose **6M 40%-EN 2D if C passes**, otherwise **6M proportional 3D if A passes**.
This ensures an already-measured 2M counterpart. Do NOT combine 40%-EN and 3D
without its missing 2M control. If neither passes, skip D and proceed to the
separately capped card 004 when ready. No second 6M mixture arm.

Same operating recipe, exact per-language mixture and frozen evaluator;
nested draw after excluding reference/queries, persist all row identities and
actual rankneg/dose settings. Record that rankneg25%N changes absolute candidate
window with N: operational recipe comparison, not an isolated data-size effect.
Complete paired held-out/cohort evaluation and cost/gain report. The requested
30M 2D/3D projections are already delivered before this stage.

## Resource and failure controls

Read LIVE controller/lease state and current processes; legacy gpu-basemap.json
is deprecated. Honor BOTH the sandbox common flock and any active controller
lease at /data/latent-basemap/.gpu_lease; do not create competing schedulers or
rewrite another agent's state. Update runner-owned job/controller receipts.
No overlapping heavy GPU work; total VRAM ceiling 30 GB on the 32 GB 5090.

2M target VRAM ~17 GB; preflight larger buffers before 6M. Bound CPU threads
to 4 for scoring and no more than 8 for preparation. Stage data on /data, not
the tighter /data2. Host MemAvailable currently ~111 GiB but swap is full:
watch RSS, memory pressure and swap I/O, not only the historical swap-used
counter. Use per-job host-memory limits with headroom (target <48 GiB RSS),
bounded projection batches, cooperative checkpoint/stop before pressure/OOM.
No cache clearing, swapoff, uncontrolled retries or overlapping corpus reads.

Persist and review/commit the new source scripts and current untracked pilot
scripts before publishing results. Log factual outcomes and resource receipts
in latent-labs. Don't carry forward unqualified “3D universal gain”, “scale
plateau”, or query-bootstrap-as-seed-replication wording.

## Card 004 — controlled arrival of an excluded language

AUTHORIZED SECOND TRANCHE under the owner's acceptance of the September 10
plan. Execute after card 003 A/B/C and its conditional D, inside the SAME
24-hour execution window. Hard cap **6 GPU-hours**, total cards 003+004 <=14
GPU-hours. No external publishing, model/provider change or unrelated runs.

This card does not delay the requested proportional 2M 3D twin or either
30M projection. Prepare it on bounded CPU while card 003 trains if useful.

## Question and controls

Can an anchored update place newly arriving Chinese content usefully while
preserving the existing global map? Use `cmn_Hani`, a predeclared language whose
pilot placement was responsive to representation. This tests maintenance of a
map under distribution change, not language quality of the Jina encoder.

Use 2D, Jina-768 and the existing proportional 2M FINAL draw as the target
corpus. Its saved model/evaluation and measured ~56-minute training provide
the **fresh-final-model control** without another identical fresh run.
Verify the checkpoint, preprocessing and exact final graph first.

1. Build a 2M initial draw S0 from that final draw: REMOVE ALL 50K Chinese
   rows, retaining the other 1.95M rows. Replace those 50K with deterministic
   additions from the other 19 non-English languages, approximately evenly
   allocated, outside the final draw and seal ref/val. English stays at 1M.
   Thus S0 contains NO Chinese training examples, including graph endpoints.
   Save complete manifests/hashes and runtime exclusion assertions.
2. Train a fresh S0 2D baseline using the same champion recipe/seed. Freeze and
   save S0 as a no-update control. Project the fixed reference/val with S0.
3. Starting from independent identical copies of S0, run **anchored** and
   **unanchored** updates on the SAME final-draw graph and fixed update budget.
   Same initialization, edge stream, positive/negative recipe and LR schedule;
   only the anchor term differs. Reuse established stable-chain/MapState code
   where compatible; do not silently import MiniLM-specific dimensions,
   normalization or coordinate scales. Anchor only old content; reserve old
   evaluation points not used for anchors. Save update lineage/reload checks.
4. Compare frozen S0, anchored update, unanchored update and existing fresh
   final model on the SAME sealed Jina reference and queries, including truly
   held-out Chinese queries. Verify no new graph training leaks into the seal.

The deliberate 50K replacement is documented, rather than claiming this is
a pure row-count growth experiment. Total training draw stays 2M; the arrival
language is the change. The full deployment corpus can still be much larger.

## Preregister before starting updates

Within this cap, runner chooses ONE anchor strength using the existing chain's
scale-normalized recipe (record the conversion and rationale), not a sweep.
Fix identical update counts/LR schedule for anchored and unanchored arms before
observing their final evaluations. Budget approximate allocation: initial S0
<=1.5 GPU-h; two updates <=1.5 GPU-h EACH; remaining <=1.5 GPU-h for graph work,
bounded canaries and needed projection. All counts and actual GPU time persist.

Promotion criteria for this exploratory operational pilot (not literature
constants): Chinese B250 recall gain >=0.03 over frozen with paired query CI
excluding zero; old-cohort aggregate loss <=0.005 and worst-old-cohort loss
<=0.01 at B250/B2000; mean movement <=0.01 of the FIXED original S0 radius and
p99 <=0.05 on old held-out points. Report p95, active-anchor vs held-out movement,
cross-language neighbor recovery, and how much fresh-model Chinese quality the
update recovers. Use a common fixed-frame rigid gauge if alignment is needed;
NO scale fitting or recomputing the radius after an update.

An update with stable coordinates but no new-language gain fails. If ordinary
fine-tuning matches anchored stability/quality, do not credit anchors with a
unique benefit. Query resampling does not provide training-seed uncertainty.

## Readiness, resource and stop rules

Inherit card 003 resource/lease/flock/checkpoint rules and CPU-only scoring.
Before training, validate a tiny CPU forward/load/update path for Jina and
MapState, input dimensions, actual anchor gradient, fixed radius, and train/
reference/query identities. Record the registration/config in this directory.
If a correct port cannot be prepared within 2 hours of engineering work, or
the trusted fresh-final control cannot be reused, STOP with a concrete gap.
Do not spend training hours on an unvalidated update implementation or launch
a replacement campaign. A gate failure is a research result, not an invitation
to extend this card's budget.

Persist stage progress in runner-status.md, alert watcher to real failures or
stranded runnable stages, and finish with language-arrival-review.md + per-query
arrays + cost/quality/movement receipts. Cards are authorized to progress without
Codex being awake; Codex reports stay file-only. No automatic owner-prompt injection.
