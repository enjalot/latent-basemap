# Plan: promoting the umap+fneg recipe — everything up to (not including) the 100M flagship

**Status: DRAFTED 2026-08-13, owner-approved scope: steps 1–4 of the promotion
path plus the fneg scaling analysis. Step 5 (the 100M dose fork + flagship
train) is explicitly out of scope until this completes.** Inserts before
`plan-minilm-100m-v2.md` Phase 3; that plan remains the master.

**Candidate treatment:** umap kernel `(a=1.9328, b=0.7905)` (min_dist 0),
dose ×4 (2.71 draws/edge), `fneg_weight=1.0` band `[0.1,0.4]×p90-radius`,
**UNIFORM edge sampling** (`weighted_edge_sampling=False`, the
DeviceEdgeSampler path — added 2026-08-14 after R0265's seed-42 cross-check
caught the round training on R0217's fuzzy-weight-proportional sampler
instead; the treatment is defined by what the accepted P1 evidence measured,
and every promoted-config cell carries the uniform stamp) — the sandbox
program's Pareto winner, validated at 2M (held-out FFR 0.4111,
net−regressor +0.0691, tissue 0.3706, r10·√N 1.062) with the fneg effect
reproduced at 6.25M (fog −37%, fidelity up, in band). Note: the promoted
treatment therefore differs from the legacy registered treatment in FOUR
fields — kernel, dose, fneg, and sampling — and legacy-vs-fneg paired
contrasts carry the sampling caveat.

## What this program answers, and what it deliberately leaves

After P1–P5 we will know: the pinned config's behavior at three N (2M / 6.25M
/ 12.5M), whether the scale-tightening drift threatens 100M, registered
instruments that can SEE collapse and fog, a calibrated gate family for the
new treatment, and int8-path compatibility. The only things left for step 5
are the 100M dose/budget choice (~10/20/41 GPU-h for ×1/×2/×4) and the
flagship train + Phase 3 panels themselves. That is "a good picture of what
we'll get": recipe pinned, gates live, scale behavior modeled.

## P1 — fneg scaling analysis (CPU + ~5.4 GPU-h with P2 folded in) — FIRST

The one scientific open: fneg r10·√N drifts 1.062 → 0.935 across 2M→6.25M
(control 1.183 → 1.055); naive extrapolation crosses the healthy floor near
100M. **Review correction (2026-08-13): the existing fneg cells are 2M-on-×4
and 6.25M-on-×2 — no same-dose pair exists, so the current two points
confound dose with scale and are NOT decisive.** P2's pinning cell is
therefore folded in as a P1 prerequisite, plus one cheap cell:

- **Complete the fneg dose × N grid**: `umap-md000-x2-fneg10` at 2M
  (~24 min) and the P2 pinning cell (`x4-fneg10` at 6.25M, ~2.5 GPU-h) give
  matched-dose fneg pairs at BOTH doses across 2M→6.25M.
- **Prerequisite telemetry (before any new cell runs):** the fneg path logs
  band-hit fraction, fneg loss share, and the batch p90-radius distribution
  per epoch — without these the drift cannot be mechanistically interpreted,
  only observed. (Also fixed 2026-08-13: checkpoint `load()` silently
  dropped fneg/density params to defaults; provenance now round-trips.)
- **CPU decomposition** over the completed grid: separate expected 1/√N
  packing from true tightening; per-arm drift rates; dose dependence.
- **12.5M third point at ×2** (~2.5 GPU-h, sealed R0235 graph): extends the
  ×2 curve to three N. Explicitly **non-decisive for the promoted ×4 config
  by itself** — decisiveness = the ×2-curve fit form holding on the ×4 pair.
- **Optional third N point (recommended): one fneg cell at 12.5M** on the
  sealed R0235 substrate/graph (dose ×2, ~2.5 GPU-h) — turns a two-point
  extrapolation into a three-point curve and settles monotonicity.
- **Standing benchmark rule (owner, 2026-08-13): every ladder rung gets a
  full-substrate cuML reference map** (`experiments/sandbox/cuml_reference.py`
  — the lit-0197 method on the exact sealed substrate, scored with our
  instruments, aligned as the rung's frame on the kernels page). 2M and
  6.25M exist; run the 12.5M one alongside P1's drift cell (memory note in
  the script: 12.5M×384 may need the paper's batched NN-descent settings).
- **Deliverable:** a drift model with a 100M prediction and a go/no-go whose
  **fit form, uncertainty band, and dose-interaction check are written down
  before the fit runs** (kept light: name the functional form, fit it on the
  ×2 three-point curve, require the ×4 pair to sit inside the band, predict
  100M with the band attached — go iff the band's lower edge ≥ 0.9). A
  point estimate from two cells does not clear this bar. If no-go, the
  promotion pauses here and fneg30-at-scale becomes the next question.
- **OUTCOME (2026-08-14): GO, ACCEPTED by the owner** ("lets GO! accept the
  GO"). Analysis-v1 (linear) returned an honest 3-point NO-GO; analysis-v2
  (owner-approved leveling-capable saturating form, frozen `a9651cf`→`db0113a`,
  7 same-N points incl. the P5-validated host-int8 25M) found both asymptote
  band-lowers ≥ 0.9 (x2 0.930, promoted x4 0.961) — the fneg collapse statistic
  **saturates** rather than drifting to the floor. Branch-B-confirmed (the
  6.25M fp32 dip was seed noise, seed-43 replicate 1.056), so the GO is
  conservative. Full disclosure: `gsv:/data/latent-basemap/sandbox/logs/P1-go-no-go-verdict.md`.
  P4 released on acceptance.

## P2 — the pinning cell (~2.5 GPU-h) — folded into P1 above

`umap-md000-x4-fneg10` at 6.25M (`--rung 6250k`): the exact promoted config
at scale, and simultaneously P1's missing ×4 scale pair. Score with
quick-FFR, collapse_fog, aligned render; compare against the existing
x4-no-fneg and x2-fneg cells. Sandbox arm; write-once; same guards.

## P3 — metric registration round (CPU round + review + owner ruling)

Registers the gating instruments before any gate uses them:

- `collapse r10·√N` (floor, one-sided from below) and `fog` (ceiling,
  one-sided from above, **failing closed on degeneracy: `degenerate` true or
  insufficient `resolution_levels` ⇒ "not measurable", never a pass** — the
  implementation documents hazy maps reading fog exactly 0.0) from
  `experiments/metrics/collapse_fog.py` — calibration already bit-exact
  against R0234/R0255 machinery; the round seals the protocol constants,
  the N-adjustment rule (per P1's finding), and provisional bands with
  their evidentiary basis stated (healthy family n=7 + cuML; the 29-cell
  legacy family is the collapsed fingerprint, not the calibration).
- **k256 two-sided restore** per `experiments/metrics/REPORT-k256.md`: the
  band is bitwise R0255's sealed registration; requires the owner's dated
  partial addendum to the §5 ruling (k256 only; k1024's one-sided treatment
  stands). Draft ruling text is in the report — owner signs, round registers.
- `density_v3` registered DESCRIPTIVE-ONLY (its ordering inverts visual
  quality; documented in REPORT-density.md).

## P4 — gate family at the promoted treatment (~11 GPU-h)

n = 13 seeds of the pinned config at 2M (~51 min/seed), pooled panel, floors
fit with the calibrated robust machinery (MAD_n, 95/95 multipliers from the
sealed method; attainability published beside every count per R0234). Gates
on: held-out FFR, purity fidelities (k256 two-sided post-P3), collapse,
fog. n = 13 is attainable-by-construction under the robust floors; extend
toward n = 29 later if cross-treatment power is needed (~+14 GPU-h),
priced not required.

- **OUTCOME (2026-08-15): SEALED — R0265 (result-0265, latent-labs d89d3dd).**
  13/13 seeds pass all five fitted floors: held-out FFR ≥ 0.3991, collapse
  ≥ 0.8129, fog ≤ 0.4121, k1024 ≥ 0.8807 (log), k256 band
  [1.0517, 1.1228] (log-ratio). Non-vacuous (every cell can fail), all
  floors fitted from the fneg family per the per-family law, R0264
  provisional bands both tighten on conversion (collapse 0.644→0.813, fog
  0.733→0.412). Round history: seed-42 cross-check caught the inherited
  fuzzy-weight sampler (treatment amended to four fields, see above);
  correction-3 trained clean (10.9 GPU-h) but hit a failed terminal on a
  never-gates descriptive-check precision bug; sealed via an owner-delegate
  approved **gate-only re-seal** (trains/panel @ 7e3f575, gate @ f4e9923,
  panel digest-bound, release diff audited gate-only, floor-fitting code
  byte-identical). Split-release provenance is first-class in result-0265.

## P5 — int8-path replication (~1 GPU-h, shareable) — REQUIRED, not polish

One 2M cell of the pinned config trained from the host-int8 + fp16-scales
representation (the 100M residency path, R0262 wiring). Shares a round with
the 2M int8-fidelity cell R0262 already owes. Pass = panel deltas within the
gate family's bands vs the fp32 sibling. **R0262 established gradient-level
proxy fidelity only (review-0262-01) — map-level correctness is unproven,
and no long int8-path train may launch before this cell passes.**

## Sequencing and cost

P1 first, with P2 folded in as its prerequisite (telemetry → grid cells →
decomposition → go/no-go); P3 (CPU) overlaps P1's GPU; P4 after P1+P3
(gates fit on pinned config, judged by registered instruments); P5 alongside
P4. Round conversion note (P4): the round's treatment invariant is the full
masked-config digest à la R0255, not the sandbox `receipt_diff` field list.
Total: **~17–19.5 GPU-h** + two CPU rounds + one owner ruling (the §5
addendum). Execution split: P1-CPU/P2 are sandbox
(manager); P3/P4/P5 are protocol rounds (round program), with the sandbox
arms as their preparation evidence.

## Step-5 OUTCOME (owner, 2026-08-17)

**The 50M stage PASSED all three gated criteria** (R0267 result-0267: collapse
seed-mean 1.0140 in-band, fog 0.117–0.247, corrected reserve-projection FFR
0.549–0.559 vs floor 0.399; purity descriptive per the lineage ruling) and the
owner **committed the 100M ×2 flagship at n=3 seeds** ("ok, let's do 3 seeds
for 100m") — ~72 GPU-h train + panels. The 100M pre-registration binds: the
2M-prefix lineage check before train (descriptive purity expected, specified
up front), the corrected FFR instrument (landed at R5), the pre-flight
checklist (scale-conditional guard enumeration + throwaway-map panel dry-run
at 100M), and resource limits audited against the 50M measured profile.

## Step-5 decision (owner, 2026-08-15)

**Dose ×2, staged through 50M** ("let's do 2x dose and stage thru 50m").
Sequencing: the P5 formal int8 map-level cell is a blocking prerequisite
(50M exceeds the ~20M fp32 device ceiling, so the flagship path is
host-int8); the 50M stage gets pre-registered pass criteria (drift-model
prediction band for collapse, family fog/FFR posture at scale, cuML
reference per the standing rule) before its train launches; 100M ×2
commits only on the 50M stage passing.

## Boundaries

No step-5 work: no 100M train, no flagship dose decision. All round-facing
steps follow the standing protocol (pre-registration, receipts, review,
resultcheck/vacuouscheck). The §5 addendum and the P1 go/no-go review are
owner actions; everything else runs autonomously under the usual guards.
