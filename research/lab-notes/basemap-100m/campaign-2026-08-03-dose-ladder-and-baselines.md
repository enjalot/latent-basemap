# Campaign 2026-08-03b — dose ladder + baseline completion (owner-issued)

**Status:** COMPLETE AS EXECUTED (2026-08-04). Owner-issued campaign authority
for the bounded 2026-08-03 evening → 2026-08-04 window. Supersedes the
completed `campaign-2026-08-03-prompted-substrate-pivot.md`.

Guidance, not launch authority: every experiment is preregistered as a normal
numbered round (protocol v2.1). Fresh round numbers **≥ 0180**.

## Completion note (2026-08-04)

Tracks T1, U1, U2, V, and optional T2 are terminal and independently reviewed:
R0180 is an accepted matched-dose quality negative; R0181 is an accepted
terminal failed GrEASE retry; R0182 and R0183 release the universality and
baseline synthesis packets; and R0184 releases the authenticated 1M-update
diagnostic midpoint. Total reviewed GPU wall is `7.81128187 h`. Track W did not
activate because T1 failed.

The T1 wording below predates a composition audit and must be read narrowly.
The 2M reference is FineWeb-only, whereas the 8M population contains retained
FineWeb, RedPajama, and Pile rows. R0180 therefore establishes a negative for
the current 8M mixed-English population at matched edge exposure, not a pure
N-only scaling effect. See
`../logs/process/2026-08-04_dose-ladder-and-baselines-outcome.md` for the exact
curve, caveats, and next-campaign recommendation. No further round is
authorized by this completed campaign.

## What the pivot campaign established (and the one confound it left)

The prompted substrate now has a properly calibrated 2M gate family (R0161,
mean − 2σ over four seeds: density ≥ 0.19134, FFR ≥ 0.59450, k256 ≥ 0.95472,
k1024 ≥ 0.86380, projFFR ≥ 0.54432, recall@10 ≥ 0.0091224). The 8M English
rung failed those gates badly (R0171: native density 0.0900; every matched-2M
retention 0.73–0.83× vs the 0.97 floor) — **but at 500,000 fixed updates the
8M graph received 0.3391 positive draws per edge versus 1.3743 at 2M**, a 4×
dose cut that the MiniLM ladder never took (its update counts scaled with N:
30M→500k … 150M→2.47M). The 8M negative is therefore a *fixed-dose* result,
not a scale verdict. Separately: the prompted OOD profile (R0178: 1/3/7,
0/5/6, 1/5/5 pass/amber/fail) matches the raw profile — prompting fixes native
fidelity, not OOD retention — and R0174 closed the last raw forensic (k15
preserves the restoration stack). The aUMAP baseline ran in 24 GPU-seconds
(R0175); GrEASE failed on a diagnosed root cause (`normalize_data` uses
batch-conditioned statistics, so reload inference sees different features).

**Owner decision recorded here:** scale rungs from now on register a target
**positive-draws-per-edge** (matched to the 2M family's ≈1.3743) instead of a
fixed update count. "Same dose rule" in the previous campaign was ambiguous
and was reasonably read as fixed-500k; this replaces it.

---

## Track T (P0) — dose-matched 8M rung

**T1 (~5.5 GPU-h, one queue).** Retrain the 8M English prompted rung with the
update count set to match ≈1.3743 positive draws/edge on the R0171 graph
(≈ 500,000 × 1.3743/0.3391 ≈ 2.03M updates; compute the exact registered
number from the sealed R0171 graph edge count). Reuse the reviewed R0171
sharded-fp32 graph and universe **byte-exact** (bind artifacts by hash and
re-authenticate build receipts; if the reviewer rules the empty-capability
round's artifacts inadmissible as inputs, rebuild with the identical registered
sharded plan — ~0.3 GPU-h). Seed 42, same recipe, full panel: native prompted
gates (R0161 family) + matched-2M 0.97× retention stack, density-v2
transcribed. Preregister the branch: pass → the prompted ladder is alive and
Q3 re-opens (Track W); fail at matched dose → an honest N-scaling negative on
the prompted substrate, and the program's scale story shifts to
dose-vs-capacity at N (consult the Track-1 capacity results before designing
anything further).

**T2 (~2.6 GPU-h, optional).** A 1M-update midpoint on the same graph — turns
the existing 500k point plus T1 into a three-point dose–response curve at 8M
(density and FFR vs draws/edge). Run only if the window has headroom after
T1 and Track U; the curve is publication material, not a gate.

## Track U (P1) — finish the baselines

**U1 (~0.3–0.5 GPU-h, bounded).** GrEASE retry with the diagnosed fix: apply
stored train-time normalization statistics at reload/inference instead of
batch-conditioned `normalize_data`. One attempt, kill rule unchanged — if the
reload guard still fails, record and stop; do not iterate on the dependency.

**U2 (CPU-only).** Baseline synthesis: the held-out projection table at
200k/500k/2M — our parametric projection FFR/recall@10 vs the accepted R0175
aUMAP inverse-distance-k15 interpolation baseline (and the GrEASE cell if U1
lands). This is the external-defensibility table every review since 07-13 has
asked for; seal it as one artifact for the owner's publication work.

## Track V (P1, CPU-only) — universality readout packet

Extract from the sealed R0178 panel artifact: the full per-probe retention
table for all three prompted maps side-by-side with the raw R0142 numbers, and
the prompted TwoNN pooled Spearman vs the raw R0146 value (ρ ≈ −0.44).
Deliverable is a single owner-facing packet (table + the substrate-invariance
observation). No new science claim — a synthesis artifact pending review.

## Track W (P2, conditional on T1 pass) — re-open Q3

**W1 (CPU-only).** Fix the R0173 probe-pack disjointness failure (5
prompted-fp16 overlaps) with the R0178-style exact-family audit discipline,
and re-issue the pack.

**W2 (~5–6 GPU-h, likely next window).** The 12.5M diverse U12 prompted rung
per the registered R0169 design, with the update count set by the
draws-per-edge rule (NOT fixed 500k — recompute from the U12 graph's edge
count; if that exceeds the 8 GPU-h queue cap, split graph-build and train into
sequential queues). Only after an accepted T1 pass and an accepted W1 pack.

## Process rules added this campaign

- **Dose rule:** every scale rung registers target positive-draws-per-edge
  (≈1.3743, the 2M family exposure) and derives its update count from the
  sealed edge count. Fixed update counts are only for same-N seed families.
- **Memory estimates must be justified:** three rounds this week had RSS
  estimates wrong by >4× (R0163 36.5 GiB vs an 8 GiB bound; R0165's first
  attempt; R0166's FAISS plan). A round's registered RSS/VRAM bound must cite
  the measured value from the nearest accepted round of the same shape, or a
  written scaling argument from one.
- Standing rules unchanged: preregister before running; ≤8 GPU-h per queue;
  eval-side inputs authenticated before any multi-hour train node; CPU smoke
  for model-producing rounds; `roundreport` mechanical sections; density-v2
  transcribed everywhere; topic-log entry per round; raw registered floors
  stay frozen; no production/publishing/SAE/registry claims without review.

## Scheduling

1. Launch **T1** first (the decision point; everything else keys off it).
   Prep **U1/U2/V** CPU-side while it trains (~5.2 h of GPU wall).
2. **U1** immediately after T1's queue frees the GPU; **U2/V** any time on CPU.
3. T1 pass → **W1** (CPU) now, **W2** next window. T1 fail → stop the ladder,
   deliver U2/V, and hand the dose-vs-capacity question back to the owner
   with the T1/T2 evidence.
4. **T2** only if T1 and U1 are terminal with ≥3 GPU-h left in the window.
