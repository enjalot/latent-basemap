# Campaign 2026-08-06 — width×N factorial and v0 ship (owner-issued)

**Status:** COMPLETE AS EXECUTED (2026-08-07). Owner-issued campaign authority
for the 2026-08-06 → 2026-08-07 window (~9–10 GPU-h). Follows the completed
`campaign-2026-08-05-width-contrast-and-mixed-gates.md`.

Guidance, not launch authority: every experiment is preregistered as a normal
numbered round (protocol v2.1). Fresh round numbers **≥ 0202**.

## Completion note (2026-08-07)

All authorized tracks are terminal and independently accepted. R0202 and
R0203 completed the h4096 and h2048 fixed-dose ladders; R0207 closed Tracks
A3/D/E with the exact `2 widths × 3 nested N` synthesis and conditional U12
memo. Both widths pass both registered seed-42 Pile FFR step-retention floors:
h2048 half/quarter `0.9763163945734651`, full/half
`1.0668864813942536`; h4096 half/quarter `1.0617707618393961`,
full/half `1.0040939452704158`. The preregistered branch is therefore
`both-widths-flat-at-low-dose`; h2048 is selected for the next U12 design
because h4096 costs about `3.118×` as much at the full rung. This remains a
paired seed-42, composition-controlled, fixed-dose result, not a claim across
seeds, prompts, corpora, or untested widths.

R0204 and R0205 completed Track B. The accepted local registry entry
`basemap-jina-v5-nano-en-2m-v0` binds the immutable R0205 snapshot
`maps-20260806T180248Z-03f4cfc01020.json` at SHA-256
`4a1f7755c988d951a88676db2f0d08373b5fe9d797e0e1875c7aeeb24b0a6271`.
It remains an exploratory FineWeb-English `Document: ` map with
`production_ready:false`, `universal_ood_ready:false`, and the seven named OOD
failures. No Hugging Face upload or external publication occurred.

R0206 completed Track C and accepted the campaign's final GrEASE attempt as a
terminal negative: the fresh same-process 200k cell exceeded the registered
batch-stability tolerance, and the 500k/2M cells correctly emitted
authenticated no-training skips. No fifth GrEASE attempt is authorized by
this campaign.

Total reviewed campaign GPU wall is **`7.87562335 h`**: R0202
`5.90834108`, R0203 `1.91059218`, R0206 `0.05669009`, and zero for the
CPU-only R0204/R0205/R0207 rounds. The accepted R0207 memo makes the exact
12,474,331-row prompted-diverse U12 graph/train/evaluation chain ready to
draft at h2048, with an estimated `5.133104726064409` GPU-h before seed
calibration. It is design evidence only: separate future rounds must repair
and seal the multilingual OOD reserve, build the fresh prompted graph, train,
evaluate, and calibrate a commensurate prompted-diverse seed family. This
completed campaign authorizes no additional GPU launch.

## What the last campaign established

R0191: one h4096 cell recovers the full-rung Pile boundary at matched
N/dose/schedule (+0.0130 over the h2048 reference, outside the sealed
0.0116 seed-noise scale), at 3.1× training cost (35.1 vs ~109.5 updates/s).
R0201: the Pile boundary loss is diffuse (251/256 clusters, worst decile 24%
of loss mass, predictors ~0) — no subdomain cap/reweight will fix it. Together:
the size regression is a **capacity/global-geometry** effect and width
compensates. R0193 registered the mixed-quarter gate family. R0195 accepted
the v0 release proposal (all four FineWeb-2M seeds pass all six R0161 gates).
R0200 closed the GrEASE thread on an execution-provenance failure without ever
measuring batch stability.

Two questions now decide the atlas roadmap: **does width flatten the size
regression across the whole ladder** (not just the one full-rung cell), and
**do we ship v0 while finding out**. This campaign answers both.

## Track A (P0, two queues, ~8.2 GPU-h total) — the width × N factorial

Complete the factorial at one fixed dose (0.6782 consumed positive draws per
directed edge — the accepted R0184/R0191 treatment) so that width and N are
the only variables. Byte-exact reuse of the R0187 quarter/half graphs and the
R0165/R0180 full graph; seed 42; update counts derived from sealed edge counts
(quarter ≈ 247k, half ≈ 498k updates); full panels with density-v2 transcribed
everywhere.

- **A1 (h4096 queue, ~6.3 GPU-h):** quarter and half h4096 cells. The full
  h4096 cell is byte-exact R0191.
- **A2 (h2048 queue, ~1.9 GPU-h):** quarter and half h2048 cells at the same
  0.6782 dose. The full h2048 cell is byte-exact R0184. (The R0187 ladder ran
  at 1.3743 dose, so these two cheap cells are what make the factorial clean
  rather than cross-dose.)
- **A3 (CPU synthesis):** the 2×3 retention table (Pile FFR primary; mixed
  FFR, purity fidelities, projection FFR, density-v2 reported). Preregistered
  readout: h4096 ladder retention ≥ 0.97 at both steps while h2048 misses →
  **width flattens the size regression** (the publishable scaling statement,
  and the green light to design bigger-N rungs with width scaling). h4096
  retention improves but still misses → capacity partially compensates; seal
  the measured slopes. Include the cost axis (quality per GPU-h at each
  width) — the economics are part of the finding either way.

## Track B (P0) — ship v0

- **B1 (CPU):** compile the release bundle from the accepted R0195 proposal:
  the exact seed-42 coordinates/receipt, per-seed R0161 gate table, the R0182
  OOD caveat section (7/11 named failures — stated plainly), aUMAP method
  context, and a draft HF model card. Sealed as one artifact.
- **B2 (registry round, review-gated):** register
  `basemap-jina-v5-nano-en-2m-v0` in the local map registry per the R0118
  immutable-snapshot pattern. **Owner decision recorded here: B2 is
  authorized.** The map passes its own calibrated gates and the month's
  deliverable should exist as a registered artifact.
- **HF upload is NOT authorized by this campaign** — publishing to HuggingFace
  is an outward-facing owner action taken manually after B1/B2 review.

## Track C (P1, ≤0.75 GPU-h + ≤2 h wall) — GrEASE, final attempt, fresh-train design

**Owner decision:** one final attempt is authorized because the three failures
were three different mechanical classes and none measured the science. The
design change that eliminates the entire prior failure surface: **no
checkpoint restore at all**. Train GrEASE from scratch inside the round's own
authenticated checkout (R0179 measured ~0.06 GPU-h for a full train), then run
the batch-stability measurement (full-batch vs chunked inference deltas) and —
only if stable — the 200k/500k/2M baseline cells, all in one queue, one
attempt. Either outcome closes the thread permanently: baseline cells extend
the sealed R0183 table, or the sealed R0179/R0181/R0200 chain plus this
attempt becomes the documented "reference implementation not batch-stable /
not reproducibly executable" finding in the writeup. There is no fifth
attempt under any future campaign.

## Track D (P1, CPU-only) — capacity-economics synthesis for publication

Bind R0184/R0187/R0190/R0191 + Track A by exact hash: the capacity-vs-N
statement (measured width effect, seed-noise scale, diffuse-loss evidence,
retention slopes at both widths), the 3.1× cost line, and the implied
width-scaling rule for future rungs. This is the scaling-law section of the
paper, produced while it's fresh.

## Track E (P2, CPU planning) — 12.5M diverse rung design memo

Conditional on A3's readout: the design for the next scale rung (prompted
diverse U12, 12,474,331 rows) with width chosen by the factorial result,
graph-build plan from the R0171 sharded precedent, dose at 0.6782, queue-split
plan if the train exceeds the 8 GPU-h cap, and the gate plan (scale-relative
retention + a note that a commensurate diverse gate family will need its own
seed calibration). Memo only — no GPU, no launch authority.

## Process rule added

- **No cross-checkout object restore in science cells:** dill/pickle
  checkpoints that resolve code from a foreign or mutable checkout are banned
  as science inputs (the R0200 lesson). Restore via explicit state dicts in
  the round's authenticated release, or retrain inside the round.

## Scheduling

1. **A1** launches first (long pole). **B1/D/E** run CPU-side during it.
2. **A2** immediately after A1's queue; **C** after A2 (or in any ≥1 GPU-h gap).
3. **A3** (CPU) once A1/A2 land; **B2** after B1's review.
4. Standing rules unchanged: preregister before running; ≤8 GPU-h per queue;
   eval inputs authenticated before multi-hour trains; CPU smoke for
   model-producing rounds; `roundreport` mechanical sections; density-v2
   transcribed; topic-log entry per round; owner pause or instruction wins.
