# Campaign 2026-08-07 — the prompted-diverse U12 rung (owner-issued)

**Status:** ACTIVE. Owner-issued campaign authority for the next window
(2026-08-07 → 2026-08-08, ~9–10 GPU-h). Follows the completed
`campaign-2026-08-06-width-scaling-and-v0-ship.md`.

Guidance, not launch authority: every experiment is preregistered as a normal
numbered round (protocol v2.1). Fresh round numbers **≥ 0208**.

## Why this is the moment

The accepted R0207 factorial resolved the scaling question:
`both-widths-flat-at-low-dose` — at 0.6782 draws/edge the composition-
controlled ladder is retention-flat at h2048 and h4096, and the earlier
"size regression" is reframed as a **dose × capacity interaction** (at fixed
h2048, the 1.3743 dose degrades the full rung that the 0.6782 dose does not;
h4096 absorbs the high dose, at 3.118× cost). The safe scaling rule is
registered by evidence: **h2048 at the 0.6782 dose**. The R0207 U12 design
memo prices the 12,474,331-row prompted-diverse chain at ~5.13 GPU-h with one
prerequisite: a repaired, sealed multilingual OOD reserve. v0 is registered
locally; GrEASE is closed with a measured instability finding. Nothing is in
front of the diverse rung anymore.

## Track W (P0) — build the U12 diverse map

**W1 (CPU-only, first).** Repair and seal the multilingual OOD probe reserve
per the R0207 memo — the R0173 failure was 5 prompted-fp16 overlaps; apply the
R0178 exact-family disjointness audit discipline (the pattern that fixed the
English controls). Deliverable: the sealed probe pack the W2 panel binds.

**W2 (~5.1 GPU-h, per the accepted memo).** The 12,474,331-row prompted-
diverse U12 rung: sharded-fp32 graph (R0171 precedent), h2048, seed 42, dose
0.6782 draws/edge with the update count derived from the sealed edge count,
Polish held out of training per the R0143 provenance rule. Evaluation and
gates exactly per the accepted `jina-prompted-diverse-u12-next-rung-design-v1`
memo (scale-relative retention primary; per-language FFR; Polish OOD;
absolute values transcribed but descriptive until a diverse seed family
exists). Density-v2 transcribed. If graph+train+panel cannot fit one 8 GPU-h
queue, split graph and train into sequential queues rather than trimming
either.

**W3 (stretch, ~3.8 GPU-h).** Seed 43 of the same treatment, byte-exact graph
reuse — the first step toward the commensurate prompted-diverse gate family
(mean − 2σ needs ≥3 seeds; 44/45 land next window). Launch only if the window
has headroom after W2 and its panel are terminal.

## Track X (P1, CPU-only) — the scaling-story synthesis

Bind R0187/R0189/R0190/R0191/R0202/R0203/R0207 by exact hash into one sealed
publication artifact: the dose × N × width interaction on Pile FFR (the
high-dose regression, the low-dose flatness at both widths, the width recovery
at high dose, the 3.118× cost line, the diffuse-loss evidence). State the
operating rule it implies. This plus the GrEASE instability finding (R0206:
2.0e-3 / 2.0e-2 vs 1e-4), the aUMAP table (R0183), the OOD/TwoNN packet
(R0182), and the v0 registration (R0205) is the empirical core of the paper.

## Track Y (P1, CPU-only, owner-facing) — month-end program review

The plan window (`plan-basemap-100m.md`, 2026-07-10 → ~2026-08-10) is closing.
Draft two documents for owner review (drafts, not authority):

1. A process log `logs/process/2026-08-0X_basemap-100m-month-review.md` —
   the arc from the July correctness resets through the substrate pivot to
   the dose/width factorial and v0, with the reviewed GPU ledger and the
   headline sealed artifacts.
2. An updated basemap section for `guides/research-guide.md` — current
   position, the registered gate families, the operating rules (dose rule,
   draws-per-edge, no cross-checkout restores), and the open questions
   (diverse seed family, OOD universality, HF publication decision).

## Owner decisions recorded here

- W2 runs at h2048 / 0.6782 dose per the R0207 selection; h4096 is not
  authorized this campaign (cost), and no high-dose arm runs at 12.5M.
- HF upload of v0 remains unauthorized — manual owner action only.
- No fifth GrEASE attempt (standing; R0206 closed the thread).

## Scheduling

1. **W1** (CPU) immediately; prep W2 in parallel; launch **W2** as soon as W1
   seals and the release passes CPU smoke. W2 is the long pole.
2. **X** and **Y** on CPU during W2's train.
3. **W3** only if W2 is terminal with ≥4 GPU-h of window left.
4. Standing rules unchanged: preregister before running; ≤8 GPU-h per queue;
   eval inputs authenticated before multi-hour trains; CPU smoke for
   model-producing rounds; `roundreport` mechanical sections; density-v2
   transcribed; topic-log entry per round; owner pause or instruction wins.
