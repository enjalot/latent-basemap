# Campaign 2026-08-01 — regression bisection + universality (owner-issued)

**Status:** COMPLETE. The bounded owner-issued campaign ran from 2026-08-01
through 2026-08-02 and has no remaining launch authority.
**Context:** `../guides/basemap-trajectory-review-2026-08-01.md` (full review and
rationale). The owner is working on the publication side independently; this
campaign keeps the GPU on the highest-value science without owner launch clicks.

This document is **guidance, not launch authority**. Every experiment below must
still be preregistered as a normal numbered round (three-file handshake,
`README.md` protocol v2.1). Use fresh round numbers **≥ 0139**; do not reuse the
never-created gaps 0128/0130/0131. R0134's narrow branch authorization
(fuzzy-graph + sampler bridges) is spent (R0137, R0138 both negative); rounds
issued under this campaign stand on their own preregistrations and bind the
R0134 decision (`cd163803357e7e315fd301861eececa45e83713cb5064171c69a7c579ebd6d2c`)
as *evidence*, not as branch authority.

## Outcome update — 2026-08-02

The campaign's science branches are now resolved. Track B1 and B2 completed
and were accepted as R0142 and R0146. Track A localized a seed-42 restoration
to the historical-prefix/drop-only package in R0149, but the registered
seed-43 replication in accepted R0150 selected
`drop-only-restoration-is-seed-sensitive-or-control-inconclusive`: raw seed 43
passed all five functional floors, while drop-only seed 43 passed four and
missed FFR by `0.0004` (`0.5594 < 0.5598`). Under R0150's frozen selector this
closes the A4 scale-transfer path; conditional drafts R0151 and R0152 are
retired without execution. Do not launch a 12.5M or 25M row-policy rescue from
this campaign.

Track D also completed. D1–D5 were independently accepted as R0139, R0141,
R0143, R0144, and R0145. The final tranche releases only
`jina-document-multilingual-tur-vie-1p671m-v1`, bound to manifest SHA-256
`2004d989b8376ac8153283b0c3f9b1695e30152962d8723f589d4f76095fbf02`;
as with the earlier tranches, this is source-row-preserving prompted embedding
substrate, not a graph, map, quality result, complete SAE corpus, production
artifact, or universality result. This campaign has no remaining GPU work. A
later campaign may preregister a different science response to the seed
sensitivity, but this campaign does not authorize another seed, a relaxed
floor, or a redesigned scale analogue.

## Where we are (one paragraph)

The 25M diverse-Jina atlas fails density-v2 at all three seeds; R0119/R0122
showed the failure is present in current 2M raw maps while historical R0037/38
maps pass; R0134 showed the historical recipe is **functionally better on all
five metrics**; and all four bounded single-factor bridges (degree, high-recall
graph, device path, device sampler) came back negative or inconclusive. The
single-factor approach is exhausted. This campaign switches to **subsystem-level
bisection** (Track A), starts the **OOD/universality science** the north star
requires (Track B), and uses the **prompted multilingual tranches** as
guaranteed-productive filler (Track D). Track C (NUMAP baseline) is optional.

---

## Track A (P0) — historical/current regression bisection at 2M

Goal: localize the R0134 functional regression to a **subsystem** (graph
construction vs trainer/runtime/rows), then rescue the atlas with the winning
configuration. All cells score on the frozen R0037 evaluation universe exactly
as R0134 did (2M source
`/data/latent-basemap/jina-en-2M-nested/train/data-00000.npy`, SHA-256
`7941f827eac6ac38ad45301198dc238a9fd7bbe16204c36a4031ce63a4115007`; R0037
reference/anchors/held-out truth; panel-v2 with the
`purity_fidelity = exp(-abs(log(ratio)))` transform), so results are directly
comparable to R0134's sealed panel
(`8e316c73ebbbbb1594f2c8b38bf87ead545535b1ba404766650d37562e40d064`).

### A1 — graph-swap bridge (~1.5 GPU-h)

Train 2M seed-42 with the **current trainer/release** but the **byte-exact
historical R0037 graph**: `/data/latent-basemap/jina-en-2M-nested/edges_k50_fuzzy.npz`
(149,061,552 directed edges; verify against R0037's reviewed SHA before use —
the `.sha256cache.json` sits beside it). Everything else stays current-recipe.
Note this graph is k50 fuzzy, full-768d; the current-recipe graphs are not — the
whole point is to swap the complete graph artifact, not one parameter of it.

Preregister the selector before running: the cell **restores historical
function** if it beats the current-recipe R0115 seed-42 values on all five
R0134 functional metrics and comes within a preregistered margin of the
historical R0037 seed-42 values; report density-v2 diagnostically against the
0.17589 floor. Interpretation: restore → the regression lives in graph
construction; no restore → trainer/runtime/row-policy side.

### A2 — historical end-to-end reproduction (~1.5 GPU-h)

Fresh 2M seed-42 train of the **exact R0037 recipe from its pinned release**
(`0560b8abd63992fc801ea0a1ebac22f882be6bc5`), same graph, same config, on
today's data. This is the reproducibility control: it separates "the historical
*recipe* is better" from "the historical *artifacts* are better" (code/data
drift since July 22). If the old release can't run cleanly under today's runner,
say so in the round file and reproduce the recipe at the current release with
every registered R0037 setting instead — but label that clearly as a
recipe-level, not release-level, reproduction.

A1 and A2 can share one queue (~3 GPU-h + panels, well under the 8 GPU-h cap).
Run the CPU smoke through post-fit accounting first — this is a model-producing
round.

### A3 — row-policy bridge (conditional, ~1.5 GPU-h)

Only if A1 does **not** restore function: current trainer + current graph
semantics but the **historical training-row policy** (whatever differs —
representative selection, population, ordering; recover the exact delta from
the R0037 vs R0115 receipts and preregister it precisely). This is the last
untested subsystem from R0134's list (training rows / representative policy).

### A4 — atlas rescue (conditional, ~2 + 4 GPU-h)

Trigger: any Track-A cell restores historical-level function at 2M (per its
preregistered selector). Then apply the winning configuration up the ladder:

1. **12.5M diverse-Jina first** (~1.8 GPU-h): cheaper, and R0132/0133 left
   12.5M-vs-25M discordant — a passing 12.5M map is a shippable v1.
2. **25M diverse-Jina** (~3.5 GPU-h) only if the 12.5M rung passes its quality
   panel (density-v2 floor + functional metrics + 19-language + Polish OOD).

A4 consumes A1/A2/A3 results as scientific premises — wait for their reviews
before launching (run Track D tranches in the gap; never idle the GPU on a
review wait). No production/publishing claim from any A4 result without
independent review; registry entries follow the R0118 pattern (immutable
snapshot, honest quality flags).

## Track B (P1) — universality/OOD panel on existing maps

The north-star claim ("universal projector") has zero OOD evidence on the jina
substrate. These rounds are cheap, training-free, and their outputs feed the
owner's publication work directly.

### B1 — jina universality panel (~0.5–1 GPU-h)

Score the existing reviewed maps — 25M seed-42 (R0107/0108) and, if convenient,
one 12.5M arm from R0132 — against the OOD probe sets already on disk:
`/data/embeddings/common-corpus-*` (8 collections incl. Latin/Danish/Cebuano),
BEIR scifact + trec-covid, dadabase, code. Matched in-mix controls per probe
(the R0102 design on the MiniLM 150M map is the template; reuse its retention
ratio + FFR metrics and its control-matching discipline). Diagnostic, non-gating;
deliverable is the per-probe retention table as an immutable artifact.

### B2 — projection-loss predictors (CPU-heavy; run as `autonomous-cpu` queue)

For every B1 probe, compute candidate predictors of retention: local intrinsic
dimension (TwoNN), hubness (k-occurrence skew), distance-to-training-support
quantiles, anisotropy eigen-ratio. Report rank correlations of each predictor
with B1 retention. R0102 already ruled out anisotropy *alone*; this asks what
does predict it. Co-schedule beside a GPU queue per AGENT_STARTUP rules (one
CPU-heavy job, visible as its own Roundwatch activity).

## Track C (P2, optional) — NUMAP/aUMAP baseline

The most-recommended un-done item in every review, but dependency-risky. Hard
bounds: ≤ 2 h active prep, ≤ 2 GPU-h. At 200k/500k/2M on jina-en, compare our
recipe against NUMAP and/or aUMAP plus the existing floors (kNN-regressor, PCA,
cuML teacher) on the frozen panel. **Kill rule:** if the reference
implementations don't install and run cleanly within the prep bound, descope to
the floors we already have, write down what blocked it, and move on. Do not
fight dependencies on GPU time.

## Track D (completed) — prompted multilingual tranches

The campaign completed the canonical `Document: `-prompted jina-v5 embedding
tranches exactly per the accepted R0126/R0127 pattern, preserving R0087 order.
The 14 languages were registered in this order:

- D1: `hin`, `ind`, `ita`
- D2: `jpn`, `kor`, `nld`
- D3: `pol`, `por`, `rus`
- D4: `spa`, `swe`, `tha`
- D5: `tur`, `vie` (~1.7 GPU-h)

These data-only rounds were five-for-five cleanly accepted and advance the
prompted-corpus convergence (future production atlas + SAE corpus). Polish
remains held out of *raw atlas training*; embedding it under the prompted
convention for the future corpus is fine and expected.

## Scheduling for the 24 hours

Completion note: the schedule below is retained as issued history. Every
bounded branch it authorized is resolved or retired; none of these steps
remains runnable under this campaign.

Priority: **A > B > D > C**, but the GPU never idles — D is the gap-filler.
A realistic sequence (~18–20 GPU-h):

1. Launch **D1** immediately (known-good pattern, minimal prep) while
   preparing/preregistering A1+A2.
2. Run the **A1+A2 queue**; write results; launch **D2** while their reviews land.
3. Branch: A restore → **A4** (12.5M, then 25M), with **D3** in review gaps.
   No restore → **A3**, then **B1**.
4. Fill the remainder with **B1/B2**, **D3–D5**, and **C** only if everything
   else is done and deps are clean.

Standing rules (unchanged, restated): every round preregistered before it runs;
≤ 8 GPU-h per queue; prep wall ≤ max(25%, 10 min); CPU smoke before every
model-producing round; results generated via `roundreport`, never transcribed;
topic-log entry after every round; preserve failed attempts and their GPU
charge; owner pause or direct instruction always wins. Do not recalibrate the
density-v2 floor under this campaign — that remains blocked by accepted R0134
until an accepted round independently authorizes it.
