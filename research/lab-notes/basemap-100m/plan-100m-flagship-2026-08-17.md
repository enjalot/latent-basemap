# Pre-registration: the 100M ×2 host-int8 flagship train (n=3 seeds) — approved by delegate, 2026-08-17

**Owner ruling 2026-08-17 (verbatim "ok, let's do 3 seeds for 100m", latent-labs e763255):** the
100M ×2 flagship train is COMMITTED at n=3. This pre-registers treatment, gates, pre-flight, costs,
and provenance BEFORE seed 1. **Everything binds from established 50M/R0262 precedent — nothing new
is invented.** The 50M rung PASSED (result-0267) and validated the recipe, host-int8 residency, ×2
dose, and every gate instrument at scale; 100M inherits them.

## 1. Treatment (the promoted recipe, unchanged)

The R0265-sealed promoted fneg recipe at **N=100M, dose ×2**: umap kernel a=1.9328/b=0.7905
(min_dist 0), `fneg_weight=1.0` band [0.1,0.4], **uniform device-path sampling**,
`x_residency="host_int8"`.

- **Dose ×2, DERIVED from the sealed 100M edge count** (never a literal):
  `2·successful_updates_for_edges(2,511,103,254)` = **8,327,508** successful positive-LR updates
  (base **4,163,754**; the sealed R0243 100M k15 fuzzy graph directed-edge count is 2,511,103,254);
  achieved-draws checked against `2·target` under the quantisation bound (same dose-receipt
  discipline as R0265/R0267).
  **Derivation-pin correction (2026-08-17, delegate):** an earlier draft stated 8,324,456 / base
  4,162,228 by (wrongly) reusing 50M's ×2 horizon — but the 100M edge count 2,511,103,254 is NOT
  exactly 2× the 50M count (2×1,255,091,326 = 2,510,182,652; ~920K edges / 0.037% apart), and the
  base's `ceil` crossed a boundary, so the exact value is **base 4,163,754 / horizon 8,327,508**
  (+1,526 / +3,052). The prepare-time computation from the sealed edge count GOVERNS and the dose
  receipt shows the derivation (edge count → base → ×2 horizon → achieved-draws bound); this note
  records the correction rather than massaging the number.
- **host-int8 via PRE-SEALED int8 LOAD** — the R0262 100M int8 artifact, the exact bytes, **full
  file this time (no prefix slice)**: `substrate.i8` (38,400,000,000 B = 100M×384 int8) +
  `substrate-scales.f16` (200,000,000 B = 100M×2). Digest-bound to the R0262 identity
  (`round-0262/queue/artifacts/round0262-hundred-m-int8-substrate-and-fidelity-v1/quantise0262-int8-substrate.json`).
  This is the design-fix path (trip 3) proven at 50M: load pre-sealed int8, no train-time encode.
- **Substrate + graph already built + qualified (Phase 2):** 100M substrate R0238
  (`ordered_substrate_sha256 f3f1b4b7…`, 100M×384), k15 fuzzy graph R0243, recall qualified R0241.
  The inherited held-out reserve (R0238 `reserve.f32.npy` + `reserve-query-rows.i64.npy`) is the FFR
  reserve.

## 2. Gates (bound from sealed artifacts; constants-discipline tests; decision rule + no-straddle as at 50M)

All band/floor/σ values are READ from the SEALED R0265 family-floors artifact and the SEALED P1
analysis-v2 result at gate time — never typed literals (enforced by a contract test).

1. **Collapse — 3-seed seed-mean in the P1 ×2 asymptote band widened by 1.96·σ_fam/√3.** P1's
   `λ=37.08` is saturated by 25M (collapse flat to the asymptote), so the 100M band is the **same as
   50M**: P1 `[0.9303, 0.9851]` widened → `[0.865, 1.051]` (illustrative; the gate recomputes σ_fam =
   1.4826·MAD_n from the sealed R0265 n=13 collapse panel, z=1.96, n=3). Per-seed hard backstop
   **≥ 0.8129** (sealed, N-invariant per R0264). A single seed outside the P1 band but ≥ backstop is
   expected noise, not a failure.
2. **Fog — per-seed ≤ ceiling 0.41207 (sealed); escalation ≥ 0.3919** (= ceiling − 1·σ_fam,fog, the
   mechanical "near the ceiling" rule; σ_fam,fog recomputed from the sealed panel). Values far below
   are expected (fog falls toward cuML-clean with N).
3. **Held-out FFR — per-seed ≥ floor 0.39906 (sealed, UNCHANGED), via the CORRECTED
   reserve-projection instrument** (trip 9+10 fix, validated to 5 sig figs at 50M): `placed =
   model.transform(reserve embeddings)`; truth = each reserve query's exact top-10 cosine neighbours
   in the FULL 100M substrate (built + sealed, receipt); **disc = int(ROWS·0.001) = 100,000** (0.1%·N);
   k_true = 10. Bootstrap SE over the ~2,000 reserve queries (B=1000, seeded), with the pre-stated
   **±2·SE ambiguity rule**: any seed within ±2·SE of the floor → AMBIGUOUS → owner (no self-clearing).
   The `run_panel` FFR instrument already carries this (committed R5, N-scaled disc); calibration
   against the sealed 2M floor (0.419555) re-runs as the STOP-check before trusting the numbers.
4. **Purity — DESCRIPTIVE, stated up front after the lineage check.** BEFORE training: verify the 100M
   substrate's first-2M ordered hash vs R0216-c3's sealed 2M reference (`cb44d0a7…`). Expected
   NON-matching (the 100M substrate is the same R0233→R0238 nested ladder whose 2M-prefix is
   `cdb11377…`, ≠ R0216-c3) — so purity is family-calibrated + lineage-bound and is REPORTED
   descriptively at 100M against a 100M-prefix reference with the lineage caveat, NOT gated (the 50M
   precedent + the standing ladder rule). Purity stays gated at 2M.

**Decision rule (as at 50M):** PASS iff the 3-seed collapse seed-mean is inside the widened band AND
every seed clears the collapse backstop + fog ceiling + FFR floor, with the no-straddle rule on the
per-seed gates (NOT the P1 band) and the mechanical fog escalation. Fail or ambiguous → the OWNER with
the per-arm drift decomposition; never auto-proceed, never post-hoc widening.

## 3. Pre-flight — the 10-trip dividend (ALL before seed 1)

The 50M rung tripped ten first-at-scale issues; the standing fix is to enumerate them up front.

- **Scale-conditional guard/limit/admission enumeration** across the node path at 100M. Includes the
  **≥8M scale-perf admission**: confirm the panel performs NO ≥8M `score_panel` (collapse/fog/FFR come
  from `score_one_map`; purity is prefix-scored at 2M < 8M) → the admission does not fire, exactly as
  at 50M (the slim mechanism stands as future infra, uninvoked).
- **Resource-limit audit vs the 50M measured profile scaled to 100M:** the 50M panel peaked host RSS
  **36.26 GiB** (FFR builds the (~2000 reserve queries × disc) neighbour arrays); FFR arrays scale with
  the PROBE count and disc, NOT with N — at 100M disc=100,000 × ~2000 queries ≈ (2000×100000) int64+
  float64 ≈ **3.2 GB**, so the panel RSS at 100M is LOWER than 50M's (which scored 1M in-substrate
  probes before the instrument fix). VRAM: 50M panel ~8 GiB « 32; collapse/fog on a 100M coordinate
  memmap (chunked). The panel anon budget (`R0267_ANON_BUDGET_BYTES = 64 GiB`) covers it with margin.
  Train host-int8: 38.4 GB int8 X + 0.2 GB scales in host RAM (< the 40→64 GiB budget's basis — state
  the measured train RSS at the dry-run). Each limit stated as a number, not "should be fine".
- **Throwaway-map panel dry-run END-TO-END at 100M** on a non-evidence map (random-init/early
  checkpoint) BEFORE the real round — exercises `score_one_map`'s 100M collapse/fog/FFR path (100M-
  unexercised) + the reserve-projection FFR + the prefix-purity build; records wall + peak-RSS + VRAM;
  STOP on any scale error. (This item would have caught trips 5,6,8,9,10 for pennies.)
- **Reserve-neighbour truth build receipt:** ~2,000 reserve queries × the FULL 100M substrate exact
  cosine top-10 (brute-force, chunked, sha256 + params + reserve-identity binding), same recipe as the
  sealed 50M reserve-truth. Calibration (i) re-run against the sealed 2M floor first.

## 4. Costs

- ~24 GPU-h/seed × 3 = **~72 GPU-h** train (measured host-int8 0.0102 s/update × 8,324,456 ≈ 23.6 h),
  + the reserve-truth build (~minutes) + the 3-seed panel + gate + the dry-run.
- **Seeds run SEQUENTIALLY with the seed-1 tripwire:** after seed 1, its map-level backstop + fog
  escalation are checked; a failure sets the cooperative abort flag BEFORE seeds 2–3 (never SIGKILL a
  GPU process). At-risk spend before the first quality checkpoint is ~24 GPU-h.
- Substrate + graph already built + qualified (Phase 2) — no rebuild. cuML reference waived ≥12.5M
  (hardware ceiling; anchor-chained frame).

## 5. Provenance

Write-once artifacts, durable receipts, split-release audit. The round runs under the slim-runner
protocol (roundrun/roundwait/roundreport, done-markers bind release_sha). Standing rules bind: the
per-family calibration law (no comparing a metric to the family bands under a new reference/instrument
without owner sign-off), no post-hoc anything (criteria fixed here; a failed check is information, not
a knob), seed-calibrated gates per universe. The pre-flight enumeration + the throwaway dry-run are
mandatory gates on the launch, not optional. Owner package at 100M-terminal is push-notification only.

## Boundaries

Follows the standing protocol (pre-registration here, receipts, review, resultcheck/vacuouscheck).
This document is the 100M flagship pre-registration for delegate review; on sign-off, the pre-flight
runs, then seed 1 launches with the seed-1 tripwire.
