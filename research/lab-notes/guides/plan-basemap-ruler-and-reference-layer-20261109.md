# Plan: fix the ruler, then test a compressed reference layer

**Prepared November 9, 2026. Part A finished November 10 and Part B on November 11. Part C was added November 11 after gate G2 and has not been run.** This is the executable form of stages 1 and 2 of the [program review](http://gsv.local:5194/millions-review) (`gsv:~/.agent/moonshine/basemap-research-arcs/content/millions/review.md`). Stages 3 to 5 of the review (hierarchy as navigation, shipping a first version, a 100M demonstration) are not specified here and need their own plan after gate G2.

Every path below was checked to exist on November 9 unless it says "locate". Paths are on `gsv`.

## Prompt to give the agent

```text
Execute the plan at
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md

Read the plan and the review article it links first. Run Part A (R1, R2, R3,
and the preparation half of R4), stop at gate G1 and report. Do not start
Part B until I answer the G1 report.

Ceilings for Part A: 22 GPU-stage hours, 80 CPU-core hours, 30 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first fit of R3 and forecast the rest before
launching them; stop and report if the forecast exceeds the ceiling.

Use only development queries and clean references. Never read confirmation
sets, sealed test queries, predecessor reserves, or OpenAlex 255K-panel store
rows at or above 255000. Do not change earlier gates, scores or artifacts;
write new outputs under /data2/latent-basemap-research/ruler-20261109/.

Keep the process light: one learning page per task with numbers, paths and
what changed our understanding. No per-arm registration or independent audit
for CPU rescoring of saved coordinates. Do keep exact identity checks on
inputs, and persist model.pt and coordinates for every fit.

Long jobs run under systemd-run --user with a completion waiter. Report times
in US Eastern. Log to latent-labs/logs/topics/basemap.md, commit locally after
each task, and do not push. Do not promote or publish any model.
```

## Prompt for Part B (after G1)

```text
G1 is answered: run Part B of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
as amended on November 11. Read "G1 outcome and amendments" first.

Order: B0 (pin the environment), then L0 and W4 side by side. L0 has a stop
rule on topic retention; if it trips, stop and report without running L1 or
L2. W4 and L3 do not depend on L0 and still run. Then L1, L2, L3, and stop at
gate G2.

Ceilings for Part B: 17 GPU-stage hours, 180 CPU-core hours, 60 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first cell of each task and forecast before
launching the rest; stop and report if a forecast exceeds the ceiling.

All the rules in the Part A prompt still apply: development queries and clean
references only, no sealed or protected rows, outputs under
/data2/latent-basemap-research/ruler-20261109/, light process, systemd-run
with a completion waiter, Eastern times, local commits, no push, no promotion.
```

## Prompt for Part C (after G2)

```text
G2 is answered: run Part C of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G2 outcome" and Part C first.

Order: start C4 (the width-4096 fit) on the GPU straight away and leave it
running. On CPU: C0, then C1. C1 has a stop rule; if it trips, stop C2 and C3
and report. Otherwise C2 and C3, then stop at gate G3.

Ceilings for Part C: 13 GPU-stage hours, 200 CPU-core hours, 60 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first cell of each task and forecast before
launching the rest; stop and report if a forecast exceeds the ceiling.

Use the pinned environment from B0 for every job. All the rules in the Part A
prompt still apply: development queries and clean references only, no sealed
or protected rows, outputs under
/data2/latent-basemap-research/ruler-20261109/, light process, systemd-run
with a completion waiter, Eastern times, local commits, no push, no promotion.
```

## Prompt for Part E (after G3 and G4)

```text
G3 and G4 are answered: run Part E of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G3 and G4 outcome" and Part E first.

Order: E0 (disk and input check) before anything else. Then E1. E2 can run
beside E1. E3 and E4 start after E1 has named its arm. Stop at gate G5.

Ceilings for Part E: 4 GPU-stage hours, 150 CPU-core hours, 80 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first cell of each task and forecast before
launching the rest; stop and report if a forecast exceeds the ceiling.

Other agents are archiving old data to /archive while you work. Do not move,
delete or archive anything yourself, and do not read bulk inputs from /archive.

E4 works in the viewer's staging tree only
(/home/enjalot/code/latent-scope-3d-staging, branch staging, port 5302).
Do not touch the live tree on port 5300 and do not deploy or publish.

Use the pinned environment from B0 and the e-means environment from D0. All
the rules in the Part A prompt still apply: development queries and clean
references only, no sealed or protected rows, light process, systemd-run with
a completion waiter, Eastern times, local commits, no push, no promotion.
```

## Prompt for Part F (after G5)

```text
G5 is answered: run Part F of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G5 outcome" and Part F first.

Part F has two lanes that run at the same time.
CPU lane, in order: F0, F1, F2.
GPU lane, in order: F3, F4, F5, then the queue in F6. Start the GPU lane as
soon as F0 is done; do not wait for F1. The GPU should not sit idle while a
GPU task is ready. Stop at gate G6.

Ceilings for Part F: 16 GPU-stage hours, 150 CPU-core hours, 100 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first cell of each task and forecast before
launching the rest. If one task's forecast breaks the ceiling, skip that task,
say so, and carry on with the next; do not stop the whole part.

No viewer work in Part F. Do not change latent-scope-3d, its staging tree, or
anything under ~/code/latent-hunt-lab or /data2/hunt-lab (read-only for F4).

Other agents may be archiving old data to /archive. Do not move, delete or
archive anything yourself, and do not read bulk inputs from /archive.

Use the pinned environment from B0, the e-means environment from D0 and the
cuML environment (/data/latent-basemap/cuml-env) for F4. All the rules in the
Part A prompt still apply: development queries and clean references only, no
sealed or protected rows, light process, systemd-run with a completion waiter,
Eastern times, local commits, no push, no promotion.
```

## Prompt for Part G (after G6)

```text
G6 is answered: run Part G of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G6 outcome" and Part G first. Tasks are named T0 to T5 so they do not
collide with the gate names.

Part G has two lanes that run at the same time.
GPU lane, in order: T1 (the 100M map), T2 (the 6M study), then the queue in
T6. Start it as soon as T0 is done. The GPU should not sit idle while a GPU
task is ready.
CPU lane, in order: T3, T4, then T5 once T1 has written the client file.
Stop at gate G7.

Ceilings for Part G: 24 GPU-stage hours, 150 CPU-core hours, 150 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first cell of each task and forecast before
launching the rest. If one task's forecast breaks the ceiling, skip that task,
say so, and carry on with the next; do not stop the whole part.

Cap GPU score blocks at about 4 GB and take the GPU lease before any
allocation (Part F's incidents). Nothing under ~/code/latent-hunt-lab or
/data2/hunt-lab is changed (read-only for T4). No viewer work.

Do not open sealed test queries or confirmation sets, including for T1. Do not
move, delete or archive anything, and do not read bulk inputs from /archive.
All the rules in the Part A prompt still apply: development queries and clean
references only, light process, systemd-run with a completion waiter, Eastern
times, local commits, no push, no promotion, nothing published.
```

## Prompt for Part H (after G7)

```text
G7 is answered in part: run Part H of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G7 outcome" and Part H first.

Part H has two lanes that run at the same time.
GPU lane, in order: H2's network fit, the rest of H2 (MONET at full size),
H3 (more centroids), then the queue in H4. Start it as soon as H0 is done.
CPU lane: H1 (evenness), developed at 4M first. H1's short GPU steps take the
lease between GPU-lane stages; they do not wait for the lane to finish.
When H1 names an arm, apply it to the 84.7M MiniLM build and to H2's build.
Stop at gate G8.

Ceilings for Part H: 24 GPU-stage hours, 150 CPU-core hours, 150 GiB of new
storage, keeping at least 60 GiB free on /data and /data2. Failures and
preparation count. Measure the first cell of each task and forecast before
launching the rest. If one task's forecast breaks the ceiling, skip that task,
say so, and carry on with the next; do not stop the whole part.

Cap GPU score blocks at about 4 GB and take the GPU lease before any
allocation. No viewer work; H1's pictures are static images. Nothing under
~/code/latent-hunt-lab or /data2/hunt-lab is changed.

The sealed confirmation and publishing are not part of Part H. Do not open
sealed test vectors, truth or results. Do not move, delete or archive
anything, and do not read bulk inputs from /archive. All the rules in the
Part A prompt still apply: development queries and clean references only,
light process, systemd-run with a completion waiter, Eastern times, local
commits, no push, no promotion, nothing published.
```

## Prompt for Part I (after G8)

```text
G8 is answered in part: run Part I of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G8 outcome" and Part I first.

Part I has two lanes that run at the same time.
GPU lane, in order: I2 (nested and finer files), I4's GPU steps, then the
queue in I5. Start it as soon as I0 is done.
CPU lane, in order: I1 (the MONET lookup), I3 (wider neighborhoods and leaves), I4.
Short GPU steps of the CPU lane take the lease between GPU-lane stages.
Stop at gate G9.

Ceilings for Part I: 16 GPU-stage hours, 200 CPU-core hours, 200 GiB of new
storage, keeping at least 300 GiB free on /data2 and 400 GiB on /data.
Failures and preparation count. Forecast storage per task before starting it,
list every output over 1 GiB in the forecast, and do not write a second copy
of an array that already exists under h/ or g/; read it in place. If one
task's forecast breaks a ceiling, skip that task, say so, and carry on.

Cap GPU score blocks at about 4 GB and take the GPU lease before any
allocation. No viewer work; pictures are static images. Nothing under
~/code/latent-hunt-lab or /data2/hunt-lab is changed.

The sealed confirmation and publishing are not part of Part I. Do not open
sealed test vectors, truth or results. Do not move, delete or archive
anything, and do not read bulk inputs from /archive. All the rules in the
Part A prompt still apply: development queries and clean references only,
light process, systemd-run with a completion waiter, Eastern times, local
commits, no push, no promotion, nothing published.
```

## Prompt for Part J (after G9)

```text
G9 is answered in part: run Part J of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G9 outcome" and Part J first.

Part J has two lanes that run at the same time.
GPU lane, in order: J3's items G1 to G5. Start G1 as soon as J0 is done; the
GPU should not sit idle while one of them is ready.
CPU lane, in order: J1 (centroids placed against centroids), J2 (EVoC with
e-means). J1's short GPU steps take the lease between GPU-lane stages.
Stop at gate G10.

Ceilings for Part J: 30 GPU-stage hours, 200 CPU-core hours, 150 GiB of new
storage, keeping at least 300 GiB free on /data2 and 400 GiB on /data.
Failures and preparation count. Forecast storage per task before starting it,
list every output over 1 GiB, and read existing arrays in place. If one
task's forecast breaks a ceiling, skip that task, say so, and carry on.

No refinement for evenness. Every map in Part J is scored with the wider
score (15, 100, 400, 2,000 and 10,000 neighbors), not at 15 alone.

Cap GPU score blocks at about 4 GB and take the GPU lease before any
allocation. No viewer work. Nothing under ~/code/latent-hunt-lab or
/data2/hunt-lab is changed.

The sealed confirmation and publishing are not part of Part J. Do not open
sealed test vectors, truth or results. Do not move, delete or archive
anything, and do not read bulk inputs from /archive. All the rules in the
Part A prompt still apply: development queries and clean references only,
light process, systemd-run with a completion waiter, Eastern times, local
commits, no push, no promotion, nothing published.
```

## Prompt for Part L (after G10 and K1)

```text
G10 is answered: run Part L of
/home/enjalot/code/latent-labs/guides/plan-basemap-ruler-and-reference-layer-20261109.md
Read "G10 and K1 outcome" and Part L first.

Part L has three tasks. L1 (the top level) and L2 (the recipe on fresh
spaces) both need the GPU; L3 (places and names) is mostly CPU with a
local language model on the GPU. Run L1's GPU steps first, then L2, then
L3's labeling, then the queue in L4. Start CPU work for any task as soon as
its inputs exist; the GPU should not sit idle while a GPU step is ready.
Stop at gate G11.

Ceilings for Part L: 30 GPU-stage hours, 200 CPU-core hours, 150 GiB of new
storage, keeping at least 300 GiB free on /data2 and 400 GiB on /data.
Failures and preparation count. Forecast storage per task before starting it,
list every output over 1 GiB, and read existing arrays in place. If one
task's forecast breaks a ceiling, skip that task, say so, and carry on.

Every map is scored with the wider score (15, 100, 400, 2,000 and 10,000
neighbors) and at 0.1% and 1% of the collection, never at 15 alone. No
refinement for evenness.

The MiniLM sealed test queries were used once in K1 and are closed. Do not
open any sealed test vectors, truth or results on any space. L2 draws its own
development queries on the fresh spaces and writes the role manifests.

Cap GPU score blocks at about 4 GB and take the GPU lease before any
allocation, including for the language model. No viewer work. Nothing under
~/code/latent-hunt-lab or /data2/hunt-lab is changed; L3 writes an export
the lab can read. Do not move, delete or archive anything, and do not read
bulk inputs from /archive. All the rules in the Part A prompt still apply:
light process, systemd-run with a completion waiter, Eastern times, local
commits, no push, no promotion, nothing published.
```

## Shared inputs

| Item | Path |
| --- | --- |
| OpenAlex dev queries (6,656 rows, 4,096 families; `vectors`, `ids`, `families`, `source_rows`) | `/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/evaluation-v1/queries.npz` |
| OpenAlex clean reference store rows (6,275,644) | `/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/roles/reference_clean.rows.u32.npy` |
| First 4M reference vectors and ids | `/data2/latent-basemap-research/next-20261105/shared/openalex-reference/scratch/canonical.npy`, `.../retained/ids.npy` |
| Exact truth at 2M and 4M references | `/data2/latent-basemap-research/next-20261105/truth/openalex/retained/2000000`, `/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/truth-clean-v1/4000000` |
| 2M training rows | `/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/roles/train_A_2000000.rows.u32.npy` |
| Saved coordinates for 29 OpenAlex maps (`query.npy`, `reference.npy` at 4M) | `/data2/latent-basemap-research/coarse-20261109/coordinates/openalex/<MAP>/` |
| Window-layout coordinates (16 and 64 windows) | paths under `/maps[*]/coordinates` in `latent-labs/research/campaigns/basemap-coarse-20261109/registrations/measurement-roster-v1.json` |
| OpenAlex labels (`store_row`, `field`, `subfield`, `topic`) | `/data/openalex-denseon/20261012T073823Z/candidate-pool/metadata/*.parquet` |
| Label scorer to generalize | `~/.agent/moonshine/basemap-research-arcs/scripts/review-label-eval.py` |
| Existing scorer for recall budgets and tails | `latent-basemap/basemap/coarse/` (`scoring`, `rank`, `protocol`) |
| MONET equivalents | the `monet` blocks of the same roster JSON |

The roster JSON also names roles, families and components. Join labels through `source_rows` (queries) and `reference_clean.rows` (references). Before scoring, confirm that row `i` of each `reference.npy` is reference `i` of the role file by checking `ids.npy`.

## Part A: fix the ruler

### R1. Label and tolerance scores at scale (CPU)

**Question.** Does the gap between B15 and label agreement seen on the 255K panel hold at 2M, 4M and 6.3M references, and how much of the embedding's label accuracy does each map keep?

**Maps.** `UC_W2048_D3`, `UC_W2048_D2`, `UC_W1024_D3`, `UC_W1024_D2`, `EXISTING_W1024_D3__none`, `BENCH_D2`, `BENCH_D3` (context only; they overlap development rows), the 16- and 64-window layouts, and the best student `W14_SELF_ANCHOR_U458752__none`.

**Method.**
1. Port `review-label-eval.py` into `latent-basemap/basemap/ruler/` so that it takes a query coordinate array, a reference coordinate array, source rows and a truth directory. Keep the existing score definitions.
2. Ceiling: the 15-neighbor label vote in the embedding, from the saved truth at 2M and 4M. Queries or references without a label are left out of that level and counted.
3. Per map and tier (first 1M, 2M, 4M references): 15-neighbor vote accuracy for field, subfield and topic; label agreement among the 15, 250 and 2,000 nearest; share of the 15 nearest map points inside the query's true top 0.1%, 1% and 10% by cosine similarity; similarity retention. The thresholds need one pass of query-by-reference similarities, on GPU (minutes) or chunked CPU.
4. Full population: project the remaining 2.28M clean references through `UC_W2048_D3` and `UC_W2048_D2` (about 13 CPU minutes per 4M rows by the saved manifest), compute exact truth at 6.28M, and score those two maps.
5. Report retention (map score over embedding score) with paired intervals over the 4,096 query families.

**MONET.** There are no topic labels. Score the tolerance measures, and as a second opinion score each DINO map's 15 nearest neighbors by their similarity in CLIP space against the DINO-truth neighbors' CLIP similarity. Locate the row-aligned CLIP vectors first (the September full-corpus work wrote them under `/data2/monet/`); if the alignment cannot be verified, skip this and say so.

**Output.** `ruler-20261109/r1/` with one CSV of all scores, one learning page, and the scorer in `basemap/ruler/`.

**Cost.** CPU only apart from the similarity pass. Roughly 4 to 8 CPU-core hours.

### R2. One panel across eras (CPU)

**Question.** Is the November recipe better than the July and August ones on the same instrument?

Eras used different encoders, so this can only be done within MiniLM. Use the benchmark's MiniLM web-mix panel (`/data2/latent-basemap-research/benchmark-20261019/`, locate the role and truth files for that dataset). Score with the R1 scorer and the proportional recalls:

- the July 150M map (round 0101; locate the checkpoint under `/data/checkpoints/pumap/` or `/data/latent-basemap/runs/`),
- the August champion (`/data/latent-basemap/sandbox/2m-knobs/umap-md000-x4bs16k-winner/`),
- the October benchmark neural maps at 2M and 4M.

Record for each old map whether the panel's queries or references were in its training rows; the 150M map almost certainly trained on them, so label its row "fitted, not unseen". If a checkpoint's identity or preprocessing cannot be established, leave the row out and say why. Do not retrain anything.

**Cost.** 2 to 6 CPU-core hours, plus projection.

### R3. Seed spread (GPU)

**Question.** How far do two fits of the same recipe differ, on every score in R1?

**Fits.** Width 1,024, 2M training rows (`train_A_2000000`), the full 650,874 updates, OpenAlex and MONET.
- 2D: seeds 43, 44, 45, to sit beside the existing seed-42 controls from the structured campaign (`/data2/latent-basemap-research/structured-basemap-20261031/phase-a/`). Confirm the recipe matches those controls field by field before launching.
- 3D: seeds 42, 43, 44.

That is 12 fits. The four controls in the structured campaign cost 8.5 GPU-stage hours across both widths, so expect about 1.3 to 1.6 hours each and 16 to 19 in total. Run the first fit, measure, forecast, and stop if the total would pass 20 hours; in that case drop MONET 3D first.

**Scoring.** R1 scores at 2M and 4M references, plus pairwise between seeds: overlap of the 15, 250 and 2,000 nearest map points, and the share of recovered true neighbors that both seeds recover (as in `scripts/review-seed-agreement.py`).

**Output.** A table of standard deviation per score, dataset and dimension, and a second table that takes every headline contrast from parts 5 to 8 of the series and marks whether it exceeds two seed standard deviations.

### R4. Task study, preparation only

Write 24 tasks on OpenAlex in three kinds: find five papers related to a given one, find a given paper again after 2M more points are added, and name what a boxed region is about. Each task gets a scoring rule that needs no judgment call (label match, exact id, or agreement with the embedding's neighbors). Prepare the materials for two conditions, overview only and overview with a local relayout of the view. People are needed to run it, so stop after the protocol and materials are ready.

### Gate G1 (stop and report)

Report the R1 retention table, the R3 spread table and the R2 comparison. The decision the owner makes here:

- If the global 3D map keeps at least 80% of the embedding's topic accuracy at 4M and at full population, the detail layer is not needed for label-level use, and Part B should not run as written.
- If field retention at full population is below 85%, the overview itself needs work first.
- Otherwise the topic-level gap is the target for Part B.

These thresholds are proposals, to be confirmed or changed at the gate.

### G1 outcome and amendments (November 11)

Part A's records are `r1-learning.md`, `r2-learning.md` and `r3-learning.md` under `latent-labs/research/campaigns/basemap-ruler-20261109/`. The owner's answer at G1 is to run Part B with the changes below.

What G1 showed, on OpenAlex at 4M references:

| Map | B15 | Field kept | Topic kept |
| --- | ---: | ---: | ---: |
| `UC_W2048_D3` global 3D | 2.70% | 89% | 61% |
| `UC_W1024_D3` | 2.04% | 87% | 51% |
| `UC_W2048_D2` | 1.31% | 84% | 46% |
| `DENSE_L64` 64 windows | 4.91% | 85% | 60% |

Global 3D keeps 60% of topic accuracy at the full 6.28M, under the 80% line, and 88% of field accuracy, so the topic-level gap is the target. Two results change how Part B is run:

- The 64-window layout has 1.8 times the global map's B15 and the same topic retention. A B15 gain does not imply a label gain. The only evidence that tiles with fitted references help on labels is the 255K panel (topic retention 87% against 62% for the 3D network), and that has not been measured at 4M references.
- Width 1024 to 2048 in 3D added 10 points of topic retention. The review's reading that network changes are nearly exhausted held for B15 and does not hold on the label measure.

The amendments:

1. **B0** is new: pin the environment before reproducing October numbers.
2. **L0** now scores the R1 measures and has a stop rule on topic retention.
3. **L1** is judged on topic retention and top-1% precision first, B15 second, and gains a no-layout baseline.
4. **W4** is new: one width-4096 global 3D fit as a competing arm.

## Part B: compressed reference points as a detail layer

Run only after the owner answers G1. Seed spread from R3 (`r3-spread.csv`) is the yardstick for every difference reported here: about 1 point of retention and 0.04 to 0.16 points of B15, measured on the global network and a proxy for anything else.

### B0. Pin the environment

On November 9 at 3:20 pm Eastern, 32 packages in the shared `latent-basemap/.venv` were replaced by something outside the Part A run (numpy 2.5.4 with OpenBLAS 0.3.34, torch 2.15). `latent-basemap` has an untracked `uv.lock`, which suggests another session ran a sync. L0 has to reproduce October numbers, so:

- Build a separate environment for Part B under `/data2/latent-basemap-research/ruler-20261109/env/` that matches the October library versions as closely as the October receipts allow (the R3 numpy 2.4.6 overlay holds the OpenBLAS the frozen-PCA digests were written with). Do not modify the shared `.venv`.
- Record the full package list and its hash in each task's learning page, and check it has not changed at the start of every job.
- If the October environment cannot be reconstructed, say which packages differ and treat L0's 0.2-point tolerance as the test of whether that matters.

**Base system.** Use the October tile system, not the November window layouts. The window layouts lose to the global 3D map at every budget above B15 on the coarse measurement, while the tiles with fitted references reached 31 to 32.6% B15 at 4M references, confirmed on fresh queries. Records: `/data/latent-basemap/sandbox/openalex-scale48-20261024/` (`delivery/campaign-handoff.md`, `delivery/query-racing.md`, `delivery/deferred-frozen-support-projections.md`, with `fits/`, `partitions/`, `placements/`, `code/`) and `latent-basemap/experiments/scale_explained_20261026/`.

### L0. Replicate the exact-lookup baseline

Reproduce, from saved artifacts and the saved code, the 512-tile map with a 4M-row parent and 4M fitted references, and its per-query placement (eight starts, best four kept). Target: 32.2% B15 on the 4,096 development queries, within 0.2 points. Also reproduce one frozen-support cell (tiles fitted on 2M training rows, references inserted), target 12.1% B15 at 8M references in 2D. If either cannot be reproduced, stop and report; nothing after this is interpretable without it.

**Score the R1 measures on both cells** (field, subfield and topic retention, share of the map's 15 nearest inside the true top 0.1% and 1%, similarity retention, and CLIP retention on MONET), with paired intervals against `UC_W2048_D3` on the same queries and references. This has not been measured before and decides whether the rest of Part B runs.

**Stop rule.** On OpenAlex at 4M references, the fitted-reference tile system with exact lookup must reach at least 70% topic retention, with the paired interval for its gain over `UC_W2048_D3` (61%) above zero. On MONET it must beat `UC_W2048_D3` on the share inside the true top 0.1% (76.6%) or on CLIP retention (76.5%). If the OpenAlex condition fails, stop Part B's L1 and L2 and report: compressing a lookup that does not help on labels is not worth running. W4 and L3 still run. The 70% line is a proposal placed between the network's 61% and the 255K panel's 87%; report the number either way. Report the frozen-support cell on the same measures without a stop rule; it shows how much of the gain needs the references to be fitted.

### L1. Swap the neighbor lookup for compressed codes

Placement starts from a query's nearest source neighbors among the references in its tile. Replace only that lookup:

| Arm | Lookup |
| --- | --- |
| exact | 768-number vectors (the L0 baseline) |
| pca96-f32 | PCA to 96 numbers, fitted on training rows only |
| pca96-int8 | the same, stored as int8 |
| pq32 | 32-byte product quantization (faiss, trained on training rows only) |

**No-layout baseline.** For each of the four lookups, also score the label vote, top-0.1% and top-1% precision and similarity retention taken straight from the lookup's 15 nearest references, with no map involved. This is what a plain neighbor list built from the same bytes gives. The difference between an arm and its no-layout baseline is what placing the point on the map costs, and the difference between the baseline and the exact embedding is what the compression costs.

Everything else stays fixed, including tile routing, search starts and updates. Score the R1 measures and the six recall budgets at 4M references, the overlap of each arm's source-neighbor sets with the exact ones, the bytes on disk for everything a request needs (codes, coordinates, PCA or codebook, tile metadata), and single-thread CPU latency per point.

**Pass.** An arm keeps at least two thirds of the exact arm's gain over the global 3D network (`UC_W2048_D3`) on topic retention and on the share inside the true top 1% on OpenAlex, and on the share inside the true top 0.1% and CLIP retention on MONET. B15 is reported beside these and does not decide the result. **Fail.** No arm does; then the November 7 set-aside stands and L2 does not run.

### L2. Detail against bytes

With the best passing arm, vary how many fitted reference points are kept: 65K, 262K, 1M, 2M, 4M, chosen uniformly, by farthest-point coverage in the embedding, and as mass-weighted k-means centroids laid out in place of the points they stand for. Points not kept are placed like queries. Plot each measure against bytes on disk, with the 14 MB global network and the 548 MB student (`/data2/latent-basemap-research/compact2-20261108/`) as two reference points on the same axes. Run three layout seeds for the 2M uniform cell.

### L3. Is fine structure a function of the neighbors?

Use the three seeded layouts of the 255K panel under `/data/latent-basemap/sandbox/openalex-windows-20261024/fits/` (`...potts2-s{42,43,44}-...trustfermi_tau0.1-r1-u8192-s{42,43,44}`).
1. Hold out the 5,000 queries, place them by their neighbors in each layout, and measure how many of the neighbor relations all three layouts agree on are recovered.
2. Train one small network per layout to copy it, and score it separately on the relations all three layouts share and on those only its own layout has.

If networks learn the shared relations for unseen points and not the layout-specific ones, a student's ceiling is the shared part (about 27 of 36 points on this panel). If they learn neither, the limit is the function class and lookup is the only route.

### W4. One wider global network (GPU)

Fit one global 3D network at width 4096 with the recipe, training rows, update count and seed of `UC_W2048_D3`, changing only the width (take the recipe from that map's record in the universality and capacity campaign; if the record does not fix all four, stop and report). OpenAlex first. Score the R1 measures at 1M, 2M, 4M and 6.28M references and export size in bytes.

- Measure throughput on the first 5% of updates and forecast. If the fit would take more than 6 GPU-stage hours, stop and report instead of shortening the schedule.
- If OpenAlex topic retention at 4M rises by at least 4 points over `UC_W2048_D3` (about four seed standard deviations), fit the same network on MONET. Otherwise report the null and stop.
- This is one seed, so read it against R3's spread and say so.

The question is whether the label measure is still climbing with width. If it reaches about 70% topic retention, the network alone is a competitor to the reference layer at a known size, and G2 has to weigh them.

### Gate G2 (stop and report)

Report the L0 retention numbers and whether the stop rule tripped, L1 pass or fail per arm with the no-layout baselines beside them, the L2 curve with the W4 network as a third reference point, and the L3 split. Stage 3 of the review is planned only after this.

**Cost for Part B.** L0 and L1 are mostly CPU (the tile fits ran on 16 CPU workers, about 89 minutes for 8M points); allow 60 CPU-core hours and 3 GPU-stage hours. L2 allow 120 CPU-core hours and 6 GPU-stage hours. L3 about 2 GPU-stage hours. W4 at most 6 GPU-stage hours per dataset attempted, and it fits inside the 17-hour ceiling only if L2 stays near its estimate, so forecast before launching the MONET fit. These are estimates from the October records and should be re-measured on the first cell.

## Part C: does the centroid layer hold for unseen points, growth and a second dataset?

Run only after the owner answers G2.

### G2 outcome (November 11)

Part B's records are `b0-environment.md`, `l0-learning.md`, `l1-learning.md`, `l2-learning.md`, `l3-learning.md` and `w4-learning.md` in the campaign folder. On OpenAlex at 4M references, 262K k-means centroids with 32-byte codes (13.9 MB per request) keep 84.2% of topic accuracy and put 83.6% of a point's 15 map neighbors inside its true top 0.1%, against 62.6% and 46.7% for the 50 MB `UC_W2048_D3` network. The owner's answer at G2 is to treat the centroid layer as the candidate detail layer and test what Part B left open:

- The centroids were chosen from the 4M references that were then scored, and those references kept the tile membership they were fitted with. Nothing in L2 was unseen except the queries.
- The centroid count was never held fixed while the population grew.
- Only OpenAlex was run. No MONET tile system exists, so the MONET half of the L0 and L1 rules was not evaluated.
- Every tile cell has R1% of 72.5 to 72.8 against 79.5 for the network, so the tile floorplan costs broad structure. The 15-neighbor label vote may mostly reward points that share a centroid landing together, in which case the tile layout is not what does the work.
- W4 was stopped by its forecast (9.8 hours against a 6-hour limit).

In Part C, "the L2 cell" means `kmeans 262K` from `l2-learning.md` (topic retention 84.2, top 0.1% 83.6, top 1% 96.9, B15 12.72, R1% 72.8), and all placements use `micro_source10` as L2 did. Use R3's and L2's seed spread (about 1 point of topic retention, 0.2 points of B15) as the yardstick.

### C0. A routing function for unseen points (CPU)

L2 read every point's tile from the saved October partition. A point that was not in the partition needs a rule that uses only its vector and what a request ships.

- Find how October assigned tiles to inserted points in the frozen-support cell (`scale2m-N2-metis256-s42-tsne15_heavy-s42`) and record it.
- Define the Part C rule: a point goes to the tile of its nearest kept centroid by pq32 distance. If October's rule is different and also needs only shipped data, score both.
- On the L2 cell, report how often the rule agrees with the saved tile for the 4M references and the queries, and rescore the cell with the rule in place of the saved tiles. This is the cost of routing alone.

### C1. Unseen points and growth (CPU)

Build the layer from training rows only, then add references it has never seen.

- **Build.** Take the 256-tile partition of the frozen-support cell, which was fitted on 2M training rows. Fit the pq32 codebook on training rows only (L1's is). Inside each tile, run k-means on the 2M training rows for 16K, 65K, 262K and 1M centroids in total, allocated as in L2. Lay the centroids out cold with the October recipe and pack them into that cell's floorplan. No reference or query vector is used in any of this; check that by row id and record it.
- **Insert.** Route with C0's rule and place with the pq32 lookup and `micro_source10`: the 4,096 development queries and the first 1M, 2M, 4M and all 8M of `proj_8m`.
- **Score** the R1 measures and the six recall budgets at each tier, with `UC_W2048_D3` and the exact-vector frozen-support cell (83.6% topic at 4M, 84.1% at 8M, from L0) on the same queries and references.
- **Three layout seeds** for the 262K cell at 4M, using L2's seeded initialization.

Report a table of centroid count against references, with points per centroid in each cell. The 16K cell at 8M references has about 490 points per centroid, close to the 380 that 262K centroids would have at 100M, so it is the nearest stand-in for the 100M ratio that this data allows. Say plainly that a ratio is not the same as a population.

**Pass.** With 262K centroids at 4M references, topic retention is at least 81% and the share inside the true top 0.1% at least 78% (within 3 and 5 points of the L2 cell). With the centroid count fixed at 262K, topic retention falls by no more than 3 points from 1M to 8M references. **Stop rule.** If topic retention with 262K centroids at 4M is below 75%, the L2 result depended on choosing centroids from the scored references; stop C2 and C3 and report. Between 75% and 81%, continue and report the gap as the cost of unseen points.

### C2. MONET (CPU)

Repeat C1's build on MONET with the same code: a 256-tile partition and layout fitted on 2M training rows (build the partition with the October recipe, since none is saved for MONET), 262K and 65K centroids, pq32 fitted on training rows, insertion of the development queries and 4M clean references. Add one exact-vector arm (the same centroids and layout, with the lookup on full vectors) so the share of the exact arm's gain can be computed. Use the frozen-PCA inputs and the digest check that R3 used.

**Pass.** With 262K centroids, the layer beats `UC_W2048_D3` on the share inside the true top 0.1% (76.6% on R1's instrument) and on CLIP retention (76.5%), with paired intervals above zero, and the pq32 arm keeps at least two thirds of the exact arm's gain on both. Report B15, R0.1% and R1% beside them; the network's R0.1% of 84.7% on MONET is high, so say what the layer does to it.

### C3. Centroids on the global map (CPU)

Test whether the tile floorplan is needed. Use C1's 262K centroids and codes, and no tiles: lookup is the 15 nearest centroids by pq32 over all centroids.

| Arm | Where the centroids sit |
| --- | --- |
| net2 | each centroid projected through `UC_W2048_D2` |
| net3 | each centroid projected through `UC_W2048_D3` |
| refit2 | one global 2D t-SNE of the 262K centroids, exact top-15 graph among centroids, initialized from the net2 positions |
| tiles | C1's 262K cell (the comparison) |

Points are placed with `micro_source10` against their 15 nearest centroids' positions. Score at 4M and 8M references. Also report, for each arm, how far a placed point lands from where the network alone puts it, as a multiple of the network's 15-neighbor radius, so we know whether the layer keeps the overview's positions.

**Pass.** An arm without tiles keeps topic retention within 3 points of the tiles arm and has R1% of at least 77%. If net2 or net3 passes, the product is the network plus a centroid file, with no floorplan and no seams. If only refit2 passes, the centroid layout matters and the network is only its initializer. If none passes, the tiles stay and the R1% loss is a known cost.

### C4. Width-4096 global 3D network (GPU)

W4's recipe is verified in `w4-learning.md`: `UC_W2048_D3`'s registration cell with only `hidden_dim` changed to 4096. Run it to completion on OpenAlex. Resume from the saved checkpoint at update 40,366 only if the trainer restores optimizer, schedule and sampler state exactly; otherwise restart from zero. The forecast is 9.8 GPU-stage hours; stop if a fresh forecast at 5% of updates exceeds 12.

Score the R1 measures at 1M, 2M, 4M and 6.28M references on R1's instrument, and the export size. No MONET fit in Part C; if topic retention at 4M rises by 4 points or more over `UC_W2048_D3`, say so at G3 and the owner decides. One seed, read against R3's spread.

### Gate G3 (stop and report)

Report C0's routing agreement, C1's table with pass, gap or stop, C2 pass or fail, C3 per arm, and C4's retention against width. The decision at G3 is whether to plan a 100M MiniLM build of network plus centroid layer, and with or without tiles. Include a measured forecast for that build from C1's costs: CPU hours to cluster, lay out and insert, and bytes per request, at 100M points.

**Cost for Part C.** From L2: layout is about 0.8 CPU-hours per 262K kept points and insertion 4 to 13 minutes per 4M points on 12 processes. C0 and C1 allow 90 CPU-core hours (k-means on 2M rows and the 8M insertions dominate), C2 60, C3 40. C4 about 10 GPU-stage hours. Re-measure on the first cell of each.

## Part D: e-means for the centroid layer

**Run November 11 and 12; results are in `g4-report.md` and summarized under Part E.** It was added while Part C was running. Reference: `latent-labs/research/markdowns/0309-e-means.md` (faiss `contrib/e_means`, arXiv:2611.09501).

**Why here.** The centroid layer is a k-means problem: L2 and C1 fit 16K to 1M centroids with 15 Lloyd steps inside each tile. e-means claims the same loss in about 2 passes over the data, with no subsampling, a streaming loop for data that does not fit on the GPU, and a spherical mode. Three things in this plan would change if that holds on our data:

- The 100M build's clustering stage becomes a few passes over the memmaps on one GPU.
- A global fit over the whole corpus becomes affordable, which is what C3's no-tile arms need: centroids that do not depend on a tile partition.
- A centroid tree (coarse to fine) can be fitted on every row at every level, giving one object for routing unseen points, for the level of detail a viewer draws, and for the search index's coarse quantizer.

One property to watch: e-means revives small clusters by splitting large ones, so cluster masses come out fairly even. That suits a quantization grid and a detail layer. It is the opposite of what a density method like EVoC does, so e-means cells are not topics and should not be labeled as if they were.

### D0. Environment (CPU, minutes)

A separate environment with `faiss-cpu` 1.16.0 or later, torch and Triton; do not change the pinned October environment or the shared `.venv`. Confirm `from faiss.contrib.e_means import Emeans` imports, record `recipe["assignment_backend"]` on the 5090 (the README does not list RTX 50; if it falls back to plain PyTorch, measure that and say so), and assert all inputs are finite before every fit, since the GPU kernels do not check.

### D1. Same problem, three fitters (OpenAlex)

On C1's 2M training rows, unit vectors, 65K and 262K centroids:

| Arm | Fit |
| --- | --- |
| tiles-lloyd | C1's centroids as built (15 Lloyd steps inside each of 256 tiles) |
| global-lloyd | `faiss.Kmeans`, spherical, 20 iterations over all rows at once; record how many rows its subsampling actually trains on |
| emeans-2, emeans-5 | global spherical e-means, 2 and 5 epochs, default scaling laws |

Report for each: mean cosine to the assigned centroid on the 4M unseen references, wall time and device, share of clusters under a tenth of the mean mass, and the spread of cluster mass. Then swap each global arm's centroids into the best arm from C3 (or into C1's tiles, giving each centroid the tile most of its members fall in, if no C3 arm passed) and score the R1 measures at 4M references.

**Pass.** An e-means arm is within 1 point of tiles-lloyd on topic retention and on the share inside the true top 0.1% (the seed spread), at lower wall time than global-lloyd. If e-means is clearly worse downstream while better on quantization loss, report that; it would mean the even masses hurt the layer.

### D2. Does it run at corpus size (MiniLM, GPU)

Fit global spherical e-means on 100M MiniLM rows read from the memmaps under `/data/embeddings/` with the streaming loop, for 2^18 and 2^21 centroids, 3 epochs. Serve shards lazily and keep RSS bounded. Record seconds per epoch, read throughput, GPU memory, and whether the 2^21 fit needs the IVF-assisted assignment. Stop if a forecast from the first 10% of an epoch exceeds 3 GPU-stage hours in total. This is the first stage of a 100M build and is useful whatever G3 decides about tiles.

### D3. A centroid tree for routing and level of detail (OpenAlex)

Build three levels, about 2^9, 2^13 and 2^18 centroids, two ways: top-down (cluster, then cluster within each cell) and bottom-up (cluster the 2^18 centroids themselves, weighted by mass). For each:

- **Routing:** how often greedy descent reaches the same leaf as a flat nearest-centroid search, with beam widths 1, 4 and 16. The September cluster tree's 93.9% and 86.3% are the comparison.
- **Level of detail:** at each level, topic and field purity of a cell and the share of a point's true top 1% that falls in its own cell, so we know what a viewer drawing one mark per cell at that level would be showing.

### Gate G4

Report D1 pass or fail, D2's measured cost at 100M, and D3's routing and purity table. **Cost.** D1 about 1 GPU-stage hour and 20 CPU-core hours; D2 at most 3 GPU-stage hours; D3 about 10 CPU-core hours.

## Part E: drop the tiles, find the ceiling, repeat on MONET, and look at it

Run only after the owner answers G3 and G4. The owner's answer (November 12) is to run C3 on the e-means centroids and the three follow-ups below, once the disk has room.

### G3 and G4 outcome (November 12)

Records: `c0-learning.md`, `c1-learning.md`, `c4-learning.md`, `d1-learning.md`, `d2-learning.md`, `d3-learning.md`, `g3-report.md` and `g4-report.md`.

- **The layer holds on unseen points at a cost.** Built from training rows only, with routing, 262K centroids keep 75.0% of topic accuracy at 4M references (L2: 84.2%; `UC_W2048_D3`: 62.6%). Nearest-centroid routing to a tile accounts for about 6 of the lost points (C0).
- **It loses broad recall.** R1% is 61 to 67 in every C1 cell against 75 to 81 for the network.
- **The stop was noise.** C1's rule stopped at 74.96 against a 75 line, with three seeds at 74.3 to 75.2. C2 and C3 were skipped on a 0.04-point margin. Part E's gates use seed means (see E0).
- **Global e-means centroids are at least as good as per-tile ones** (75.6 topic, 77.2 top 0.1%, 9.24 B15 at 262K) and fit in seconds. 100M MiniLM rows cluster in 0.2 to 0.7 GPU-hours.
- **A centroid tree gives level of detail, not routing.** Greedy descent needs beam 16; flat GPU search is cheap. Coarse levels read as fields.
- **Width is closed.** Width 4096 gave +1.2 points of topic retention at 4M for 10.2 GPU-hours.
- **A pattern to test.** Across C1's cells, topic retention falls with references per centroid, almost regardless of centroid count: about 75 to 76 at 4 to 8 per centroid, 73 to 75 at 15, 73 at 31, 71 to 72 at 61, 69 to 70 at 122, 65 to 67 at 243 to 487. The 1M-centroid cells sit a little below this. If it holds, 262K centroids at 100M points (about 380 per centroid) would be near 66%, and a 100M layer needs about 2 million centroids or more. E1 and E3 test this.

In Part E, "the tiles arm" means D1's `emeans-5` 262K swap cell (topic 75.6, top 0.1% 77.2, top 1% 95.2, B15 9.24, B2000 48.0, R1% 64.4), and "the e-means centroids" are D1's `emeans-5` centroids fitted on the 2M training rows. Placement is `micro_source10` unless a task says otherwise.

### E0. Disk, inputs and the gate rule (minutes)

- **Disk.** Record free space on `/data` and `/data2`. If `/data2` has under 140 GiB free, write Part E outputs under `gsv:/data/latent-basemap/ruler-20261109-overflow/e/` with the small records under `ruler-20261109/e/`, as Part C did. Stop and report if neither volume can hold 80 GiB above its 60 GiB floor.
- **Inputs.** For every path in "Shared inputs" and every Part C and D asset that Part E reads, check that it resolves to an NVMe volume and not to `/archive`. If one has been archived, stop and report which; do not stage it yourself.
- **Gate rule for Part E.** Every pass, gap or stop is read on the mean of three seeds where an arm has any randomness. A result within one seed spread of a line (about 1 point of topic retention, 0.2 of B15) is reported as "at the line" and never triggers a stop by itself.

### E1. Centroids without tiles (OpenAlex)

This is C3, run on the e-means centroids. There is no tile routing: lookup is the 15 nearest centroids by pq32 over all 262K, searched on the GPU as in D1.

| Arm | Where the centroids sit |
| --- | --- |
| tiles | the tiles arm (the comparison) |
| net2 | each centroid vector projected through `UC_W2048_D2` |
| net3 | each centroid vector projected through `UC_W2048_D3` |
| mean3 | each centroid at the mean of its training members' `UC_W2048_D3` positions |
| refit2 | one global 2D t-SNE of the centroids, exact top-15 graph among centroids, initialized from net2 |
| refit3 | the same in 3D, initialized from net3 |

- **Score** the R1 measures and the six recall budgets on the L0 instrument at 1M, 2M, 4M and 8M references, with `UC_W2048_D2`, `UC_W2048_D3` and the exact frozen-support cell beside them. Three seeds for the refit arms at 4M.
- **Overview kept?** For each arm, report how far a placed point lands from where the same network alone puts it, as a multiple of that network's 15-neighbor radius.
- **Points per centroid.** For the best arm without tiles, also build 65K and 1M centroids (e-means, 5 epochs) and score all four reference counts, so the table of retention against references per centroid can be redrawn without tiles.
- Measure the first refit before launching the second; a global t-SNE of 262K points should take well under an hour.

**Pass.** An arm without tiles keeps topic retention within 3 points of the tiles arm and has R1% of at least 77. If net2, net3 or mean3 passes, the design is the network plus a centroid file, with no floorplan and no seams, and the 3D arm is the one E3 and E4 use. If only a refit arm passes, the centroid layout matters and the network is its initializer. If none passes, say how much R1% each arm recovers over the tiles arm; the owner decides at G5 whether tiles stay. **Name one arm for E3 and E4** before starting them: the passing 3D arm if there is one, otherwise the arm without tiles that has the highest topic retention.

### E2. What sets the ceiling near 75% (OpenAlex)

The exact frozen-support cell keeps 83.6% of topic accuracy on the same 256 tiles; the tiles arm keeps 75.6%. Change one thing at a time between them, at 4M references:

| Cell | Change from the tiles arm | Isolates |
| --- | --- | --- |
| a | none (the tiles arm) | |
| b | each point's tile comes from October's rule on exact training anchors, not from its nearest centroid | routing |
| c | lookup and placement use the centroids' full vectors, not pq32 codes | the 32-byte codes |
| d | each centroid sits at the mean of its members' positions in the fitted 2M layout, with no separate centroid layout | the centroid layout |
| e | 262K randomly chosen training points with their positions from the fitted 2M layout and exact vectors, in place of centroids | centroids against real points |
| f | the exact frozen-support cell (from L0) | |

Report a table that attributes the 8 points between a and f, with intervals paired on queries. Cells need not add up; say where they interact. If E1 names an arm without tiles, repeat c and e on that arm (e uses the network's positions for the sampled points), since routing and the tile layout no longer apply there.

### E3. MONET with the arm E1 names

C2's inputs are prepared and checked (`g3-report.md`). Fit e-means (5 epochs) on the 2M MONET training rows at 65K and 262K centroids, pq32 on training rows only, and build the arm E1 named with MONET's `UC_W2048_D3` (or `D2`) as the network. If E1 named no arm without tiles, build C2's tile system as written there instead.

- **Insert and score** the development queries and 1M, 2M and 4M clean references, with the network alone on the same queries.
- **Exact arm.** The same centroids and positions with the lookup on full vectors, so the share of the exact arm's gain can be computed.
- **Full population.** If the forecast is under 30 CPU-core hours, insert all 69.7M clean references with 262K centroids and score them with the full-population truth the universality campaign used. That is about 266 references per centroid, the closest test this data allows of the pattern above. Predict the number from E1's table before scoring and record the prediction.

**Pass.** With 262K centroids at 4M references, the arm beats `UC_W2048_D3` on the share inside the true top 0.1% (76.6% on R1's instrument) and on CLIP retention (76.5%), with paired intervals above zero, and the pq32 arm keeps at least two thirds of the exact arm's gain on both. Report B15, R0.1% and R1% beside them; the network's R0.1% on MONET is 84.7%, so say what the layer does to it.

### E4. The layer in the viewer (OpenAlex)

The measured design has never been looked at. Build one dataset for the 3D viewer in its staging tree, from E1's named 3D arm (use net3 if E1 named a 2D arm, and say so):

- **Points:** the 4M clean references at their placed positions, with title and field from the metadata parquets for the item view.
- **Levels:** D3's bottom-up tree (512, 8,192 and 262K cells). For each cell at each level: the mass-weighted mean position of its members, its mass, its majority field and subfield with their purity, and its three most common topics.
- **Labels:** field names on the 512 level and subfield names on the 8,192 level, shown only where purity is at least 50%. e-means cells are a grid, not topics, so a label is a description of a cell and the page should say that.

Read the viewer's own build documentation first and follow the path existing datasets use. If showing the levels needs changes to viewer code beyond adding a dataset, stop and report the options with their size; do not redesign the viewer inside this task. No user study and no task protocol.

**Deliverable.** A link on port 5302, and a learning page with a screenshot at each of four zoom levels (whole collection, region, neighborhood, one item) saying what is drawn at each and what it took to load. The owner looks at it at G5.

### Gate G5 (stop and report)

Report E1 per arm with pass or not and the named arm, the redrawn table of retention against references per centroid, E2's attribution table, E3 pass or fail with the full-population prediction beside its result, and the E4 link. The decision at G5 is whether to plan a 100M MiniLM build, with which design and with how many centroids. Update G3's forecast for the named design, and give the expected topic retention at 100M for 2^18, 2^21 and 2^23 centroids from the table, with how far E3's full-population check supports it.

**Cost for Part E.** From Part C and D: a GPU search over 262K centroids is about 13 seconds per million points, placement about 140 seconds per million on 8 threads, a centroid layout about 0.4 CPU-core hours per 262K. E1 about 40 CPU-core hours and 1 GPU-stage hour, E2 about 20 and 0.5, E3 about 60 (half of it the full population) and 1.5, E4 about 10. Re-measure on the first cell of each.

## Part F: fix the code, measure containers, test MiniLM, and keep the GPU busy

Run only after the owner answers G5. The owner's answer (November 12): run the code round, do not judge the 3D viewer map (the owner is exploring a different visual design in `latent-hunt-lab`), and have GPU work ready at all times.

### G5 outcome (November 12)

Records: `e1-learning.md` to `e4-learning.md` and `g5-report.md`.

- **The tiles go.** Centroids projected through the 3D network (net3) keep 75.8% of topic accuracy at 4M references against 75.9 for the tiles arm, and R1% rises from 64.4 to 71.9. There is no partition, floorplan, routing or centroid layout.
- **The 32-byte codes set the ceiling.** net3 with full centroid vectors keeps 86.2% (top 0.1% 85.2, B15 14.1, R1% 76.8). That is above the exact frozen-support cell (83.6, R1% 73.9).
- **MONET agrees.** With full vectors the layer gains 16.5 points of top 0.1% over the network and loses 3.3 of R0.1%. With pq32 it gains 11.2 and loses 11.3. E3's fail is the code.
- **Every E cell used one lookup for both sides.** References and queries were both placed with pq32, or both with full vectors. A build holds full vectors for every point and centroid, so references can be placed exactly at no cost in bytes. Only a client that places a new query needs a small code. That mixed cell was not run.
- **The layer costs mid-range structure.** B2000 falls from 55.0 to 46.2 on OpenAlex and from 79.8 to 65.6 on MONET with pq32 (75.7 with full vectors). Part F reports B2000 beside R1% in every table.
- **The references-per-centroid table is flat, and its peak is not established.** Its cells differ by 1 to 2 points with a single-cell interval of about ±2.5, and the 1M-centroid row had two training rows per centroid. F3 separates the two counts.
- **E3's full-population check did not run** (30 to 44 CPU-core hours). With 2^21 centroids a 100M map has 48 points per centroid, inside the measured range, so the check moves to the queue (F6).
- **E4 stays as built.** The link works, but the 3D view is not the test of this design, and no further viewer work is planned here.

In Part F, "net3" means E1's arm: D1's `emeans-5` 262K centroids at their `UC_W2048_D3` positions, 15 nearest centroids, `micro_source10`. "Exact" means full float32 centroid vectors for search and for placement weights.

### F0. Disk and inputs (minutes)

As E0: record free space, check that every input resolves to NVMe and not `/archive`, and stop if one has been archived. Outputs go under `ruler-20261109/f/`. Gates use three-seed means where an arm has randomness.

### F1. A lookup a client can afford (OpenAlex, CPU with short GPU searches)

All cells are net3 at 4M references on the L0 instrument, with paired intervals against the first row.

| Cell | References placed with | Queries placed with |
| --- | --- | --- |
| a | pq32 | pq32 (E1: 75.8 topic, 71.9 R1%) |
| b | exact | exact (E2: 86.2, 76.8) |
| c | exact | pq32 |
| d15 | exact | pq32 picks the 15, exact vectors weight them |
| d50, d100, d200 | exact | pq32 shortlist of 50, 100 or 200, reranked to 15 with exact vectors |
| e64, e96 | exact | pq64, pq96 |
| e8 | exact | 8-bit scalar codes |
| a100 | pq32 shortlist of 100 with exact rerank | the same |

- **Bytes.** For each cell report the file a client must hold and what it fetches per query. A reranked candidate is one float16 vector fetched by range request: 1,536 bytes at 768 dimensions.
- **What d15 isolates.** If d15 recovers most of the gap, the loss is in the weights and not in which centroids are found.
- **Network seeds.** If R3 saved more than one `UC_W2048_D3` model, repeat cells a and b on two other network seeds, so the spread across frames is known.

**Pass.** A query-side cell keeps topic retention within 2 points of cell b and R1% of at least 75, and fetches under 1 MB per query on top of a code file no larger than pq32's. Name the cheapest passing cell; F2 and F5 use it. If none passes, name the best and report what it costs.

### F2. The named lookup on MONET (CPU)

E3's 262K centroids and positions, with exact references and F1's named lookup for queries, at 4M references. Report top 0.1%, CLIP retention, B15, B2000, R0.1% and R1% beside E3's pq32 and exact rows.

**Pass.** The cell keeps at least two thirds of the exact arm's gain over `UC_W2048_D3` on top 0.1% and on CLIP retention, and R0.1% stays within 5 points of the network's 84.7.

### F3. Training rows per centroid against references per centroid (OpenAlex, GPU)

E1's 1M-centroid row had two training rows per centroid and was the worst row. At 100M a fit sees every row, so that cell does not predict it.

- **Rows.** List every OpenAlex row that is in no query, reference, sealed, confirmation or reserve role, and report the count before using any. If fewer than 8M such rows exist, stop this task and report.
- **Fits.** e-means, 5 epochs, at 262K, 1M and 2M centroids on 8M training rows (31, 8 and 4 training rows per centroid), and 262K on 2M rows as the link to E1.
- **Score** net3 with exact references and F1's named lookup at 1M, 2M, 4M and 8M references. If F1 has not named a lookup yet, use cell b's exact lookup and say so.

**Decides** whether a 100M build wants 2^21 or 2^23 centroids. Report the table with training rows per centroid and references per centroid as separate columns, and give paired intervals for the differences between neighboring cells, not single-cell intervals.

### F4. Containers on the ruler (OpenAlex and MONET, GPU)

The owner's visual work is in `latent-hunt-lab`: a two-level world where the top level is 100 to 200 containers and entering one shows a fresh layout of its members (`latent-labs/logs/process/2026-11-11_latent-hunt-lab.md`). Its studies were on 1.08M British Library images and CPU only. This task measures the same choices at ruler scale with the ruler's instrument. It builds nothing for the prototypes.

- **Which containers keep neighbors together.** On the 4M references of each dataset, at 150, 512, 2,048 and 8,192 containers: flat e-means; the D3 bottom-up tree cut at that level; Leiden on the exact 15-neighbor graph with giants split and dwarfs merged, as the hunt-lab cluster study did, run on the GPU (cuGraph in the cuML environment; if it will not install in an hour, run Leiden on CPU at 2M and say so). Report the share of each query's true 15 nearest and true top 0.1% that share its container, container sizes (median, largest, Gini), and on OpenAlex field and subfield purity.
- **Leiden over centroids.** Fit e-means at one centroid per 500 references (8,192 at 4M), build the exact 15-neighbor graph among those centroids with edges weighted by similarity, and run Leiden on that graph with centroid masses as node weights, at resolutions that give about 150, 512 and 2,048 containers, with the same giant and dwarf rule. A point's container is its centroid's. This needs no graph over the points, so it scales with the centroid count and not the population. Report it beside the three methods above, with two seeds, and say how much of point-level Leiden's lead over e-means it keeps. Repeat once at one centroid per 5,000 references to show how coarse the centroids can be.
- **Two homes.** The same shares when a point is also listed in its second-nearest container, with the growth in total membership.
- **What to draw inside.** For 20 containers at the 150 level, sampled across sizes, compare three interiors for the same members: a fresh 3D UMAP of the members (cuML on the GPU), the members' net3 positions with exact lookup, and the members' `UC_W2048_D3` positions alone. Score topic retention (OpenAlex), top 0.1% and B15 among members only, with queries that fall in the container.
- **Scale.** Assign the largest population each dataset allows to the 150-level e-means containers and report sizes, so the need for a third level is stated with numbers.

**Deliverable.** A learning page written for the hunt-lab work: which container method and count keep the most neighbors at 4M, what a second home buys, and whether a fresh interior beats positions the global design already has. No pass line; the owner reads it against what they see in the prototypes.

### F5. MiniLM: instrument, network and layer (GPU)

Every number so far is OpenAlex DenseOn or MONET DINO. The planned 100M build is MiniLM, which has no instrument on the ruler and no `UC_W2048_D3` network.

- **Roles.** Draw 2M training rows, 4,096 development queries and 4M references from the MiniLM corpus, disjoint, from rows outside every existing protected or sealed role. Write a manifest with the row ids and the check that shows they are clean. If that cannot be shown, stop this task and report.
- **Truth.** Exact neighbors of the queries among 1M, 2M and 4M references on the GPU.
- **Network.** Train `UC_W2048_D3` with the universality recipe on the 2M training rows. Persist `model.pt` and coordinates.
- **Layer.** e-means, 5 epochs, 262K centroids on the training rows; net3 with exact lookup, with pq32 on both sides, and with F1's named lookup.
- **Score** the R1 neighbor measures (MiniLM has no labels): top 0.1%, top 1%, B15, B2000, R0.1%, R1%.

**Pass.** With exact lookup the layer beats the network on top 0.1% with a paired interval above zero, and the named lookup keeps at least two thirds of that gain. MiniLM is 384-d, so report whether pq32 costs less here than on the 768-d spaces.

### F6. GPU queue (run in order whenever the GPU is free and F3 to F5 are done or blocked)

Each item stands alone, writes its own learning page and is safe to stop between cells.

| Item | What | Why | Rough GPU |
| --- | --- | --- | --- |
| Q1 | e-means on 100M MiniLM at 2^21 centroids, 3 epochs, saving centroids, assignments and masses (D2 timed this fit; check whether its outputs were kept before refitting). Then at 2^23 if F3 favors more centroids. | The centroid file of the 100M build, and its mass distribution. | 0.7 h, then about 3 h |
| Q2 | A frame trained on more rows: `UC_W2048_D3` on the 8M OpenAlex training rows from F3, then net3 with exact lookup on it. | Whether a better frame lifts R1% and B2000, which the layer lowers. | 3 to 6 h |
| Q3 | F4's container measures at 24M OpenAlex and 19M MONET, e-means and the tree only. | Whether the 4M ranking of container methods holds as containers grow. | under 1 h |
| Q4 | E3's full-population MONET check with F1's named lookup. The search is 20 GPU-minutes; reading and scoring are 30 to 44 CPU-core hours, so run it only if the CPU ceiling has room. | The one test of the layer far above 60 references per centroid. | 0.3 h |
| Q5 | F5's layer on MiniLM at 8M and 16M references with 262K and 1M centroids. | Growth on the space the build will use. | 1 to 2 h |
| Q6 | Seeded refinement of interiors at scale. For F4's 20 containers per dataset, and for 5 containers of 100K to 650K members drawn from the largest allowed population: start the members at their net3 positions and run a 3D UMAP of the members only (cuML, 15 neighbors, `min_dist` 0.1) for 20, 50 and 200 epochs. Compare with net3 positions and a fresh UMAP. Add a variant that refines only the container's centroids (the centroids whose members fall in it), then places members against their 15 nearest refined centroids. Report F4's interior scores, Q7's evenness measures, the axis agreement with net3 (rank correlation per axis), and for the centroid variant the scores of queries placed after refinement. | The hunt-lab follow-up found that 200 seeded epochs match a fresh UMAP on 7K-member British Library containers, remove clumping and keep the global orientation. It was CPU only and never placed a new point. | 1 to 2 h |
| Q7 | Evenness on the ruler, and F4's interior test again. Add leaf occupancy to every interior score: with the hunt-lab leaf rule (smallest grid whose mean occupied leaf holds at most 74 members), the share of members in leaves of more than 300 and the largest leaf. Rerun F4's three interiors with three UMAP seeds and `min_dist` 0.1 and 0.5, and score members as well as queries. | F4 measured a tie between net3 and a fresh UMAP; hunt-lab measured net3-like positions 4.4 to 4.8 points behind and far clumpier (72% of images in leaves over 300 against 6%). The ruler has no evenness measure. | under 1 h |
| Q8 | Container stability. At 4M references on both datasets, the adjusted Rand index between three seeds for e-means and for Leiden over 8,192 centroids at 150 and 512 containers. Then EVoC over the 8,192 and the 262K centroids with masses as weights (if EVoC takes no weights, repeat each centroid in proportion to its mass, capped): cluster counts per layer, share of mass left as noise, seed ARI, field purity on OpenAlex, and the share of the true 15 nearest kept when noise goes to the nearest core. | Hunt-lab found seeds move a third of the boundaries (ARI 0.54) while EVoC cores are stable (0.92) but cover a third of the images. Stable cores over centroids could carry names. Mostly CPU. | under 0.5 h |
| Q9 | A third level from centroids. Inside each 150-level container, make leaves from centroids with a size bound: split any centroid holding more than 150 members, merge those under 20 into their nearest. Compare with the uniform leaf grid on the same interiors: leaf sizes, the share of the true 15 nearest in the same leaf, and in the same or an adjacent leaf (adjacent = among a leaf's 26 nearest leaves by centroid position, to match a grid's touching cells). Run at 4M and at the largest allowed population. | Hunt-lab calls the uniform grid its weak part and needs a third level above about 2M items. Mostly CPU. | under 0.5 h |

Q6 to Q9 were added on November 12 after the hunt-lab follow-up to F4 (`~/code/latent-hunt-lab/studies/cluster/README.md`, last two sections). They are read-only on the lab, like F4, and write one page each for it.

If the queue empties before G6, report that at once so more can be added.

### Gate G6 (stop and report)

Report F1's table with bytes and the named lookup, F2 pass or fail, F3's table and the centroid count it supports, F4's page, F5 pass or fail, and whatever of the queue has run. The decision at G6 is whether to write the 100M MiniLM build plan: the network, a global e-means centroid file, exact placement of references at build time, and F1's lookup for queries. Update G5's forecast table for that design.

**Cost for Part F.** From Part E: a GPU search over 262K centroids is 15.6 seconds per million points and 85 at 1M centroids; placement is 8M points in 270 seconds on 8 processes. F1 about 15 CPU-core hours, F2 about 2, F3 about 12 and 1 GPU-hour, F4 about 20 and 2 to 3 GPU-hours, F5 about 15 and 3 to 5 GPU-hours. The queue takes what is left. Re-measure on the first cell of each.

## Part G: build the 100M MiniLM map, and compare OpenAlex and MiniLM at 6M

Run only after the owner answers G6. The owner's answer (November 14): write this plan, and add a 6M experiment so OpenAlex can be compared.

Tasks in this part are named T0 to T6, because "G1" to "G6" are gate names.

### G6 outcome (November 12 to 13)

Records: `f1-learning.md` to `f5-learning.md`, `q1-learning.md` to `q9-learning.md` (no Q2) and `g6-report.md`.

- **The design passed on three spaces.** Network, a global e-means centroid file, references placed exactly at build time, and the d50 lookup for queries (pq32 shortlist of 50, reranked with fetched float16 vectors). d50 equals the exact lookup on OpenAlex, MONET and MiniLM.
- **More references per centroid help.** MONET at 266 per centroid gained more than at 15 (Q4). E3's predicted decline was wrong in direction.
- **Two things are untested because OpenAlex ran out of rows.** F3 (training rows per centroid) and Q2 (a network trained on more rows) both asked for 8M free rows, and 6,762,527 exist.
- **The networks compared so far were not trained alike.** OpenAlex's `UC_W2048_D3` saw 4M rows and MiniLM's saw 2M, both for 650,874 updates. MiniLM's network is much weaker alone (top 0.1% 35.7), and the row count is confounded with the space.
- **Centroids fitted on too few rows are worse.** 1M centroids on 2M rows lost 4 to 10 points on OpenAlex and MiniLM. The 100M file at 2^21 has a median of 44 rows per centroid (Q1).
- **Open costs:** R1% is 1 to 3 points under the network on every space, and positions are clumpy (76 to 82% of members in leaves over 300).

In Part G, "the design" is the G6 design above. "6M" is the first 6,000,000 rows of a dataset's free-row permutation, and "2M" is the first 2,000,000 of the same permutation, so the sizes nest.

### T0. Disk and inputs (minutes)

As F0. Outputs go under `ruler-20261109/g/`. Record free space on `/data` and `/data2`, and check that Q1's centroids, assignments and masses, F5's network and roles, and F3's row file resolve to NVMe.

### T1. The 100M MiniLM map (GPU)

- **Population.** Q1's 99,996,872 rows, minus every row the benchmark's `minilm-mix` allocation excludes from a projection role: the protected registry, the prior held-out registries, the invalid-vector quarantine, and any row sharing an identity component with a query role. Use the allocation's own eligibility mask. If excluding the sealed test queries would need their role file opened, stop this task and report. Write a manifest with the count removed by each rule.
- **Queries.** The 4,096 development queries. D2 fitted the 2^21 centroids on all 100M rows, so a development query inside those rows was one of about 44 rows behind its centroid. Report every score for queries inside and outside D2's rows separately, and treat the outside group as the clean number.
- **Centroids.** Q1's 2^21 file as it is. A second file at 2^18: e-means, 3 epochs, on the same 100M rows, with assignments and masses. Report what the 99,405-row centroid contains (20 sampled chunks) and leave it in.
- **Network.** F5's `model-u650874.pt`. Centroid positions by projection.
- **Placement.** For each centroid count: the exact 15 nearest centroids of every population row (float32 if the forecast allows, TF32 otherwise, and say which), then `micro_source10`. **Save the neighbor ids and the source-chart offsets,** so a different network can re-place 100M rows without a new search.
- **Truth and score.** Exact neighbors of the queries in the population on the GPU. R1's measures at 1M, 4M, 8M, 32M and the full population, where the smaller sets are prefixes of a seeded permutation of the population that contains `proj_8m`'s order for its first 8M. Maps: network alone, layer exact, layer d50, at both centroid counts.
- **Client file.** For each count: pq32 codes, float32 positions, the codebook, and the float16 centroid vectors as a separate range-readable file. Report bytes.
- **Occupancy.** Q7's leaf measures on the full map, and per 150-level container for 20 containers.

**Pass.** At the full population the d50 layer beats the network on top 0.1% with a paired interval above zero and keeps at least 95% of the exact layer's gain, on the outside queries. **Decides** 2^18 against 2^21 at 100M, from the paired difference between them on top 0.1%, B15, B2000 and R1% beside the two client-file sizes.

### T2. The 6M study: training rows for centroids and for the network (OpenAlex and MiniLM, GPU)

One size, one recipe, two spaces. This replaces F3 and Q2.

- **Rows.**
  - **OpenAlex:** the first 6M of F3's permutation (`f/f3/train-rows.u32.npy`). The universality clean references stay unused.
  - **MiniLM:** a seeded permutation of rows outside every role and outside T1's query components, with F5's `train_2m` as its first 2M so F5's fits remain the 2M arm. If that nesting cannot be kept clean, draw a fresh permutation and refit the 2M arm.
  - **Manifests:** one per dataset with the checks. Report how many of OpenAlex's 6M were training rows of `UC_W2048_D3`.
- **Centroids.** e-means, 5 epochs: 262K and 1M centroids on 2M and on 6M rows, and 2M centroids on 6M rows. That gives 8, 23, 2, 6 and 3 training rows per centroid. Position them with the existing network of each space. Score the layer with exact references and d50 at 1M, 2M, 4M and 8M references (`proj_8m` on both).
- **Network.** `fit_seed.py` at width 2048, 3D, seed 42, 650,874 updates, the F5 constructor, on both spaces:
  - **N2:** 2M rows. MiniLM has it (F5). OpenAlex needs one fit.
  - **N6:** 6M rows, the same update count.
  - **N6-long:** 6M rows with twice the updates, on MiniLM only, and only if N6 does not beat N2 on top 0.1% by its paired interval.
  - Exact 15-neighbor graph on the GPU in blocks. Persist `model.pt` and query, reference and training coordinates for each.
- **Score each network** alone and under the layer (262K centroids fitted on the same rows, exact and d50) at 4M references. OpenAlex reports topic retention as well.

**Decides.**
- **Centroid count against training rows.** The table has training rows per centroid and references per centroid as separate columns, with paired intervals between neighboring cells. It says whether the 1M-centroid loss in E1 and Q5 was the training rows.
- **Whether more rows make a better frame.** N6 against N2 on each space, paired: the network's own top 0.1% and R1%, and the layer's R1% and B2000.
- **Whether MiniLM's weak network is the rows or the space.** The same recipe at the same sizes on both, side by side.

**If N6 (or N6-long) beats N2 on MiniLM,** re-place T1's map from its saved neighbor ids with that network and rescore. Record this as a second build, not a replacement.

### T3. Recovering broad recall (CPU, saved data)

On OpenAlex, MONET and MiniLM at 4M references, exact references and d50 queries. One change at a time against the G6 design:

- **Centroids per point:** 15, 30 and 50.
- **Radius:** 0.3, 0.45, 0.6 and 0.8 of the nearest centroid's gap.
- **Center:** the nearest centroid's position (as now), or the similarity-weighted mean of the nearest 3 or 5.
- **Blend:** the placed position moved 25% and 50% of the way to the point's own network position. A client would need the network for this, so report its bytes.

Report top 0.1%, B15, B2000, R0.1%, R1%, label retention where labels exist, and Q7's leaf occupancy.

**Pass.** One setting brings R1% within 1 point of the network on all three spaces and costs no more than 1 point of top 0.1%. Name at most one. Many settings are read on the same development queries, so the named one is a candidate for T1's rescoring and not a result.

### T4. An interior that is even and takes new items (CPU with short GPU runs, for hunt-lab)

On Q6's containers (20 per dataset and the 5 large ones). Q6 found that refining members is even but places new points poorly, and refining only the centroids takes new points well but stays clumpy.

- **a.** Centroids refined, then members placed against them with T3's radius and center settings.
- **b.** Centroids refined, members placed, then 20 and 50 seeded epochs on the members. New points are still placed against the refined centroids.
- **c.** Q6's 200-epoch member refinement, with a new point placed from the positions of its 15 nearest members. This needs member vectors on a server, so it is a reference arm.
- **Leaves.** On the best of a to c, the uniform grid against Q9's centroid leaves: sizes, and the share of the true 15 nearest in the same leaf and in the same or an adjacent leaf.

Score members and new points on F4's interior measures and Q7's occupancy. **Deliverable:** one page for hunt-lab that names an interior meeting both lines if one does (members within 1 point of a fresh UMAP, under 20% of members in leaves over 300, new points within 1 point of the centroid-refined arm), or the closest and what it gives up.

### T5. Someone else's vectors through the client file (CPU)

Nothing so far has placed data from outside the training corpus.

- **Data.** The MiniLM Common Corpus sets already embedded under `gsv:/data/embeddings/common-corpus-*-chunked-120-all-MiniLM-L6-v2` (science, government, culture, web, code, and the Latin, Danish and Cebuano sets as far-out cases), up to 200K rows each. Confirm none is in the 100M population.
- **Path.** A script that reads only T1's client file and fetches centroid vectors by byte range from the float16 file. No access to the corpus, the full centroid vectors or the network. Report bytes read and time per 1,000 points.
- **Score.** For 2,000 sampled points per set: R1's measures against the set's own exact neighbors after placement; the share of each point's true 15 nearest in the 100M population that lie among its map neighbors there; and the mean cosine to the nearest centroid beside the corpus's 0.745, as a measure of how far outside each set sits.
- Compare d50 with the exact lookup on every set.

**Deliverable.** A table per set, and a statement of which kinds of outside data the map places well. No pass line.

### T6. GPU queue (run in order whenever the GPU is free and T1 and T2 are done or blocked)

| Item | What | Why | Rough GPU |
| --- | --- | --- | --- |
| Q10 | Leiden over centroids at the largest allowed populations (18.27M OpenAlex, 19M MONET) and on T1's 100M map with centroids at one per 500 rows; F4's shares and sizes. | Q3 checked e-means and the tree at scale but not the best method. | under 1 h |
| Q11 | Two more seeds of N2 on MiniLM (width 2048, 2M rows), scoring network and layer. | Only one width-2048 network exists per space, so the spread across frames is unknown. | 5.8 h |
| Q12 | T2's N2 and N6 on MONET, if at least 6M free rows exist. | A third space for the row-count question. | 5.8 h |
| Q13 | T1's layer with 8-bit and float16 centroid files at 2^18. | Whether a 100 to 200 MB file with no per-query fetch is an option at the smaller count. | under 0.5 h |
| Q14 | Q8's EVoC cores over T1's 2^18 centroids with masses. | Stable names at corpus size. Mostly CPU. | under 0.5 h |

If the queue empties before G7, report that at once.

### Gate G7 (stop and report)

Report T1 pass or fail and the centroid count it supports, with the inside and outside query groups; T2's two tables and the three answers; T3's named setting or none; T4's page; T5's tables; and whatever of the queue has run. The decisions at G7:

1. **Which build is the 100M MiniLM map:** centroid count, network, and T3's setting if one passed.
2. **Whether to confirm it once on sealed queries.** Prepare, without opening anything sealed, a frozen manifest of the build and the exact scoring command. Queries drawn from rows outside D2's 100M have never touched the centroids or the network; say how many of the sealed queries are of that kind if it can be known without opening them.
3. **Whether to publish the client file and a placement package.** Nothing is published in Part G.

**Cost for Part G.** From Part F: a network fit at 650,874 updates is 2.8 to 2.9 GPU-hours; e-means at 2^21 on 100M is 0.74; an assignment pass over 100M at 2^21 is 0.61 with TF32; placement is 8M points in 270 seconds on 8 processes; R1 at 69.7M is 4.5 to 6.5 minutes per map. T1 about 3 GPU-hours and 25 core-hours for two centroid counts, T2 about 9 GPU-hours (15 with N6-long) and 15 core-hours, T3 about 20 core-hours, T4 about 10 and under 1 GPU-hour, T5 about 5. The queue takes what is left. Re-measure on the first cell of each.

## Part H: even out the map, build MONET at full size, and test more centroids

Run only after the owner answers G7. The owner's answer (November 15): find out how well the map can be evened out, build MONET at full size, and say whether more centroids are worth trying. The sealed confirmation and publishing were not answered and stay closed.

### G7 outcome (November 14)

Records: `t1-learning.md` to `t5-learning.md`, `q10`, `q11`, `q13`, `q14` and `g7-report.md`.

- **The 100M MiniLM map is built and passes.** 84,674,573 rows. On queries the centroid fit never saw, d50 at 2^21 puts 97.2% of map neighbors in the true top 0.1% (network 39.3) and is 1.5 points above the network on R1%. At 2^18 it is 93.7%.
- **Working build:** T2's N6 network with 2^21 centroids (`g/t1-n6/`), until the owner says otherwise.
- **The count follows references per centroid.** 2^18 wins up to 8M references and 2^21 from somewhere between 32M and 84.7M. B15 peaks near 15 references per centroid at both counts (14.9 and 13.0) and falls after it: 9.9 at 2^21 and 4.0 at 2^18 at full size.
- **The map is clumpy.** 69% of rows are in leaves over 300 at 2^21, 51% at 2^18, and 73% for the network alone. T3's placement settings do not change this.
- **Seeded refinement evens out a container.** 200 epochs from the global positions leave 7 to 12% of members in leaves over 300, beat a fresh UMAP, and keep half the orientation (Q6, T4). It has only been run on members inside one container, never on the centroids of the whole map.
- **MONET at full size was only ever scored with 262K centroids** (Q4), which is 266 references per centroid and far past the B15 peak.
- **A 2^21 by 768-d e-means fit does not fit the GPU** (T2: about 30 GB of state). MiniLM at 384-d did.

In Part H, "occupancy" is Q7's leaf rule: the share of rows in leaves of more than 300 and the largest leaf. "Local scores" are top 0.1% and B15; "broad scores" are B2000, R0.1% and R1%.

### H0. Disk and inputs (minutes)

As F0. Outputs go under `ruler-20261109/h/`. Check that T1's neighbor ids, offsets and client files, T3's 4M cells on three spaces, Q4's MONET population and E3's centroids resolve to NVMe.

### H1. Evening out the map (CPU with short GPU steps)

Only centroid positions change. A point is still placed against its 15 nearest centroids by `micro_source10`, so the client file has the same size and the client code does not change. Every arm is a new set of positions for the same centroids, and the map is re-placed from saved neighbor ids.

**Development at 4M references** on T3's three cells (OpenAlex, MONET, MiniLM; 262K centroids; exact references, d50 queries). Arms:

- **base:** network positions.
- **refine-E:** a 3D UMAP of the centroids only, started at their network positions, for E = 20, 50 and 200 epochs, as Q6 ran it for members. The graph is the exact 15-neighbor graph among centroids in the embedding. `min_dist` 0.1 and 0.5. Two seeds at 200 epochs.
- **refine-mass:** refine-200 with each centroid's edges weighted by its reference mass, so heavy centroids get more room. If the UMAP in use takes no weights, repeat each centroid in proportion to its mass (capped at 8, as Q14 did) and take the mean position of its copies.
- **equalize-D:** no optimizer. A k-d transform of the base positions: split the mass-weighted centroids at the mass median along the widest axis, recursively to depth D = 6, 9, 12 and 15, and map each cell onto an equal-volume box of a regular grid, linearly inside the cell. It is monotone along each split and even by construction to depth D.
- **refine-200 then equalize-D** at the best D, and **blend:** positions a quarter and a half of the way from base to the best arm.

**Measures** for every arm:

- occupancy on the whole map, and inside 20 containers at the 150 level;
- local and broad scores, and topic retention on OpenAlex, paired against base;
- axis agreement with base (rank correlation per axis) and the median displacement of a placed query in neighborhood radii (E1's measure);
- for the two seeds of refine-200, axis agreement between them;

**Pass.** An arm leaves under 20% of rows in leaves over 300 on all three spaces, with top 0.1%, B15 and R1% each within 1 point of base (or better). If one passes, name the cheapest. If none does, report the frontier of occupancy against R1% and name the arm closest to the line.

**At full size.** Apply the named arm (or the closest) to the 84.7M MiniLM working build at 2^21 and 2^18: recompute centroid positions, re-place from T1's saved ids and offsets, and rescore T1's table and occupancy on the outside queries. Then apply it to H2's MONET build.

**Pictures.** For base and the named arm at 84.7M, three static images each (the three axis-aligned projections of a 2M-row sample, drawn as density), and one image of 20 containers colored. They are to see whether the clumps changed, and are not a design to be judged.

**Deliverable.** A learning page with the arm table per space, the full-size table, and the pictures.

### H2. MONET at full size (GPU)

- **Population and queries.** Q4's 69.7M clean references and the R1 development queries. No query is a reference.
- **Network.** T2's recipe on MONET: width 2048, 3D, seed 42, 650,874 updates, on the first 6M of a seeded permutation of MONET's free stream rows (Q12 counted 19.0M). Write the manifest and the role checks. Persist `model.pt` and coordinates. The existing `UC_W2048_D3` MONET network is the comparison.
- **Centroids.** e-means, 3 epochs, spherical, fitted on the 69.7M references: 2^18, 2^20 and 2^21 (266, 66 and 33 references per centroid). E3's 262K centroids, fitted on 2M training rows, stay as a fourth file so Q4's cell can be reproduced.
  - **If a flat fit does not fit the GPU** (2^21 at 768-d did not in T2), fit in parts: assign every row to one of 1,024 coarse e-means cells, then fit an equal share of the centroids inside each cell in proportion to its mass. Fit 2^20 both ways, flat and in parts, and report the paired difference, so a fit in parts is known to cost nothing before it is relied on at 2^21.
- **Placement.** Exact float32 top 15 for every reference at each count, in one pass over the vectors. Save neighbor ids and source-chart offsets. `micro_source10` at the 6M network's positions.
- **Truth and score.** Exact neighbors on the GPU at 1M, 4M, 16M and 69.7M (prefixes of one seeded permutation). For the network alone, the exact layer and d50 at each count: top 0.1%, CLIP similarity kept, B15, B2000, R0.1%, R1%, and occupancy.
- **Client files** at each count, with bytes.
- **Containers.** Q10's Leiden over centroids at one per 500 rows on the 69.7M, at 150, 512 and 2,048 containers, with sizes.

**Pass.** At 69.7M, d50 at the best count beats the network on top 0.1% with a paired interval above zero, keeps at least 95% of the exact layer's gain, and loses no more than 2 points of R0.1% against the network. **Decides** the MONET count, from the paired differences between counts on local and broad scores, and says whether MiniLM's rule (15 to 40 references per centroid) holds on images.

### H3. More centroids (MiniLM at 84.7M, GPU)

At full size 2^21 has 40 references per centroid, past the B15 peak. This task tests one step finer, and a way to deliver a fine file without a large download.

- **flat-22:** 2^22 centroids (20 references per centroid), e-means on the same 100M rows, flat if it fits the GPU and in parts as in H2 if not.
- **nested-22:** 16 child centroids under each of T1's 2^18 centroids, fitted on that centroid's rows (fewer children where a centroid has under 160 rows, none under 20). A point's 15 nearest are searched among the children of its 8 and of its 32 nearest parents.
- **Score** both on T1's instrument at 8M, 32M and 84.7M, exact and through a client path, paired against T1's 2^21 and 2^18 cells, with occupancy.
- **Client bytes.**
  - flat-22 with d50: the pq32 file (about 185 MB) and the fetch per query.
  - nested-22: T1's 11.9 MB file, plus what is fetched per query to read the children of the shortlisted parents (codes or float16 vectors, and positions). Report it for 8 and 32 parents.
- Do not fit 2^23. It would have 10 references per centroid, below the measured peak, and its state does not fit the GPU.

**Decides** whether a finer file is worth it: B15 above 2^21's 9.9 with a paired interval above zero, and what it costs in top 0.1%, R1% and bytes. And whether a nested file reaches the flat file's scores within 1 point, which would make the small client file enough at any count.

### H4. GPU queue (run in order whenever the GPU is free and H2 and H3 are done or blocked)

| Item | What | Why | Rough GPU |
| --- | --- | --- | --- |
| Q15 | T2's N2 on MONET (2M rows, same recipe), scored alone and under a 262K layer at 4M beside H2's 6M network. | The third space for "more rows make a better frame" (Q12, skipped). | 2.9 h |
| Q16 | nested children under H2's best MONET count, if H3's nested file is within 1 point of flat. | The same delivery on images. | under 1 h |
| Q17 | H1's named arm with three refinement seeds at 84.7M: scores and axis agreement between seeds. | How much a shipped set of positions depends on the seed. | under 1 h |
| Q18 | The 84.7M MiniLM population grown to every eligible row of the first 200M, with T1's 2^21 centroids unchanged: assignment, placement, T1's table at 170M. | Whether a centroid file fitted at 100M serves a collection twice the size, and what a 2x build costs. | 2 to 3 h |

If the queue empties before G8, report that at once.

### Gate G8 (stop and report)

Report H1's arm table, the named arm and the full-size result with the pictures; H2 pass or fail and the MONET count; H3's two answers; and whatever of the queue has run. The decisions at G8:

1. **Which positions ship:** network positions or H1's arm, for MiniLM and for MONET.
2. **Which centroid count and which delivery** (flat with d50, 8-bit, or nested) for each space.
3. The two decisions left open at G7: the sealed confirmation and publishing.

**Cost for Part H.** From Part G: a network fit is 2.8 to 3.0 GPU-hours; the exact top 15 of 100M 384-d rows at two counts was 2.1 GPU-hours, so 69.7M 768-d rows at three counts is forecast at 3 to 5; e-means at 2^21 on 100M 384-d rows was 0.74; placement of 84.7M rows is 20 minutes on 12 processes; Q4's read of the MONET population was 79 minutes. H1 about 30 core-hours and 1 GPU-hour, H2 about 10 GPU-hours and 40 core-hours, H3 about 4 GPU-hours and 20 core-hours. The queue takes what is left. Re-measure on the first cell of each.

## Part I: fix the MONET lookup, test nested files, and build a world from centroids at full size

Run only after the owner answers G8. The owner's answer (November 15): review, update the articles, and plan the next step. The sealed confirmation, publishing and the storage cleanup were not answered and stay closed.

### G8 outcome (November 15)

Records: `h1-learning.md`, `h2-learning.md`, `q15-learning.md` and `g8-report.md`.

- **The map can be evened out by moving the centroids.** refine-200-md0.5 takes the 84.7M MiniLM map from 69.5% of rows in leaves over 300 to 4.4% at 2^21, and MONET at 69.7M from 72.7% to 17.5%, with local scores and R1% held. It costs 2 to 3 points of R0.1%.
- **The even map is a near-uniform ball.** The filaments and gaps of the network's map are gone. Occupancy does not see that, and the ruler has no measure of whether regions can be told apart.
- **Only one arm was run at full size.** At 4M, refine-200-md0.1 raised every score and halved occupancy. Occupancy fell much further at full size than at 4M for md0.5 (4.4% against 11.6%), so md0.1 may reach the line there with no broad loss. Not run.
- **Containers stay clumpy inside** at 2^21 after global refinement (69 to 75%).
- **MONET at 69.7M:** d50 gains 21 to 22 points of top 0.1% and fails the R0.1% line by under a point (−2.6 to −3.1 against −2). The exact layers pass (−1.0 to −1.4). d50's 15 share only 49 to 72% with the exact 15; the codebook is C2's, fitted on 2M training rows.
- **Counts:** MONET is best at 2^20 (66 references per centroid) on top 0.1%; B15 peaks at 8 to 15 per centroid on both spaces. Fitting in parts matches a flat fit.
- **H3 and Q18 did not run:** the storage ceiling ended the round with 10 GPU-hours unused. The nested children exist (`h/h3/nested/`, 4,164,098 centroids under the 2^18 parents).
- **Storage.** 162 GiB was written against 150. About 80 GiB is duplicate or staging (`h/h1/full/monet-k{21p,18}/centroids.npy`, `h/h2/ref-tail.f16.npy`). Deleting it is the owner's call and is not part of Part I.

In Part I, "separation" and the "wider score" are the measures defined in I3.

### I0. Disk and inputs (minutes)

As F0. Outputs go under `ruler-20261109/i/`. Record free space and the storage forecast for each task.

### I1. The MONET lookup (CPU, short GPU searches)

On H2's 69.7M build at 2^20 and 2^21p, queries only; references stay exactly placed. Paired against the exact lookup and the network:

- **d100, d200, d400:** longer shortlists with C2's codebook.
- **refit:** pq32 fitted on 500K rows of the population (as T1 did for MiniLM), then d50 and d100.
- **OPQ:** a learned rotation before pq32, fitted on the same rows, d50.
- **pq64:** d50 with 64-byte codes.
- For each: the share of the exact 15 found, T1's scores, the client file and the fetch per query.
- Repeat the best cell at 4M references with E3's 262K centroids, to check it does not undo F2's pass.

**Pass.** A cell loses no more than 2 points of R0.1% against the network at 69.7M, keeps at least 95% of the exact layer's top-0.1% gain, and fetches under 1 MB per query. Name the cheapest. This closes H2's line or says what closing it costs.

### I2. Nested and finer files (MiniLM at 84.7M, GPU)

H3 as written in Part H, with two changes that fit it under the storage ceiling:

- Score at 32M and 84.7M only, and keep top-15 ids for the full population once per file (two files, about 10 GiB), not per tier.
- The parent search keeps each row's 32 nearest parents as a top-32 file only if the 8-parent cell is more than 1 point behind the 32-parent cell on a 4M-row sample; otherwise use 8 and keep top 8.

Arms: **flat-22** (2^22 centroids, fitted in parts as H2 did) and **nested-22** (the existing children under the 2^18 parents). The decisions are H3's: whether B15 rises above 2^21's 9.9, what it costs in top 0.1%, R1% and bytes, and whether nested is within 1 point of flat.

### I3. Wider neighborhoods, and leaves that follow density (CPU)

Changed on November 16 after the owner looked at the maps. Evening out by refinement is dropped: at 400 and 2,000 neighbors it is 8 to 10 points worse than the network's positions, and it mixes containers. The positions stay as the network gives them. Density is treated as information, and a dense leaf is handled by splitting it, not by moving points. No refinement arm runs in Part I.

- **The wider score, on everything already built.** The share of a query's nearest k map rows in its true top 0.1% and top 1%, at k = 15, 100, 400 and 2,000, from saved positions: MiniLM 84.7M (network alone, 2^18, 2^21, both networks), MONET 69.7M (network alone, 2^18, 2^20, 2^21p), and OpenAlex and MiniLM at 4M with 262K. All outside queries, paired. Report where each map falls off and whether the count or the network moves the 100 to 2,000 range. `zoom/chk15.log` has the first numbers (2^21: 96.6 / 69.3 / 46.9 / 39.1).
- **Separation,** as defined before: the share of a query's 15 and 400 nearest map rows that are in its own container (Q10's Leiden at about 150 and 2,048), beside the share of its true 15 and true 400 there. For the same maps.
- **Leaves that follow density.** On the network-position maps, three leaf rules with the same target of about 74 rows per leaf:
  - the uniform grid (the current rule, as the reference);
  - an octree that splits any cell holding more than 150 rows, to any depth;
  - Q9's centroid leaves.
  For each: leaf sizes (median, largest, share of rows in leaves over 300), depth, the share of a query's true 15 in its leaf and in its leaf or a touching leaf, and how many leaves a view of one level-2 container holds.

**Decides** whether dense regions are a problem once leaves adapt to them, and which of count, network and placement to work on for the 100 to 2,000 range. No pass line.

### I4. A world from centroids at full size (CPU with short GPU steps, for hunt-lab)

Global refinement does not even out the inside of a container, and T4's even interior needs member vectors. This task builds the three levels from the centroid file alone, at full size, and measures them. It builds nothing for the prototypes.

On MONET 69.7M (2^20) and MiniLM 84.7M (2^21):

- **Level 1:** Q10's Leiden containers at about 150.
- **Level 2:** inside each level-1 container, Leiden over its own centroids to about 14 sub-containers (about 2,048 in all), with the same balance rule. Compare with Q10's flat 2,048: the share of a query's true 15 kept, sizes, and whether nesting costs anything.
- **Interiors:** for 20 level-2 containers across sizes, the global positions as they are, cut by each of I3's three leaf rules. For 5 of the 20, add T4's server arm (members refined, new items placed against their 15 nearest members) as the reference. No refinement of centroids.
- **Measures:** T4's (members and new items: B15 and top 0.1% among members at 15, 100 and 400 neighbors), leaf sizes and same-leaf shares, and the bytes a client needs to open one level-2 container (its centroids' codes, positions and vectors).

**Deliverable.** One page for hunt-lab: what a three-level world built from the centroid file alone looks like in numbers at 70M to 85M items, how far its interiors are from the server arm, and what a client downloads at each step. No pass line.

### I5. GPU queue (run in order whenever the GPU is free and I2 is done or blocked)

| Item | What | Why | Rough GPU |
| --- | --- | --- | --- |
| Q18 | As in Part H: the MiniLM population grown to every eligible row of the first 200M on T1's 2^21 centroids, T1's table at about 170M. Keep one top-15 file (about 10 GiB). | Whether a file fitted at 100M serves twice the collection. | 2 to 3 h |
| Q16 | Nested children under MONET's 2^20, if I2's nested file is within 1 point of flat. | The same delivery on images. | under 1 h |
| Q19 | OpenAlex at the largest allowed population (18.27M) with centroids sized by the rule, scored with topic retention and I3's wider score. | The falloff past 15 neighbors on the one space with labels. | under 1 h |
| Q20 | A MONET network at width 2048 trained on all 19.0M free rows, same update count, under H2's 2^20 layer. | Whether the row gain continues past 6M. | 3.5 h |

If the queue empties before G9, report that at once.

### Gate G9 (stop and report)

Report I1's named lookup or the cost of closing the line; I2's two answers; I3's wider-score table, separation and the three leaf rules; I4's page; and the queue. The decisions at G9:

1. **Leaves:** which rule the world uses, and what to work on for the 100 to 2,000 neighbor range.
2. **Delivery:** flat with a shortlist, or nested.
3. **Whether hunt-lab should take the centroid-only world** or keep member vectors on a server.
4. The sealed confirmation, publishing and the storage cleanup, still open.

**Cost for Part I.** From Part H: a centroid refinement is 24 CPU-minutes at 2^21 and under 4 at 2^18; a full placement is about 20 minutes on 12 processes; the exact top 15 of 69.7M 768-d rows at three counts was 4.2 GPU-hours; e-means in parts at 2^21 was about 20 minutes. I1 about 15 core-hours and under 1 GPU-hour, I2 about 5 GPU-hours and 25 core-hours, I3 about 25 core-hours, I4 about 40 core-hours and 1 GPU-hour. Storage: I2 about 30 GiB, I3 under 5, I4 about 10, Q18 about 12.

## Part J: place centroids against centroids, combine EVoC with e-means, and test what sets the far range

Run only after the owner answers G9. The owner's answer (November 16): update the article, plan the next step, have GPU work ready, and find out whether EVoC and e-means can be combined, since EVoC's cores are good where they exist and leave most points as noise.

### G9 outcome (November 16)

Records: `i1-learning.md` to `i4-learning.md`, `q18-learning.md`, `q19-learning.md` and `g9-report.md`.

- **The map has three ranges.** The share of a query's nearest k map rows in its true top 0.1%, MiniLM 84.7M: network 41 / 41 / 41 / 39 at k = 15 / 100 / 400 / 2,000; 2^18 94 / 93 / 81 / 46; 2^21 97 / 68 / 46 / 38. MONET and OpenAlex order the same way.
  - Inside one centroid's rows the layer decides. Out to a few centroids' rows the centroid size decides. Past that the map is the network's, and the network is flat across k.
  - Under the layer the network makes no difference (N6 against N2 within 0.4 at every k).
- **Why.** Every centroid is positioned by the network, so the arrangement of neighboring centroids is only as good as the network. No flat file holds both 15 and 400 neighbors.
- **A kNN-graph layout holds the middle range.** Inside a container, members refined on their own graph find 27.2% (MONET) and 23.1% (MiniLM) of the true 400, against 21.7 and 13.1 at global positions (I4).
- **Dense regions are handled by leaves.** Q9's centroid leaves leave under 0.01% of rows in leaves over 300 and keep the grid's same-leaf share. Refinement for evenness is closed.
- **Delivery:** MONET's lookup is pq64-d50 at 2^20. 2^22 is not worth it. Nested8 under 2^18 matches 2^21 on B15 and R0.1% from an 11.9 MB file and loses 3.2 of top 0.1% at 15. A file fitted at 100M serves 171M except for B15.
- **EVoC so far.** Cores over 8,192 centroids are stable across seeds (ARI 0.83 to 0.90) with 35 to 48% of mass as noise (Q8). Over 2^18 centroids they are as stable with 62 to 66% noise (Q14). Sending noise to the nearest core kept 74.4% of the true 15 at about 100 clusters on MiniLM, against 72.8 for Leiden at 150 (Q14, Q10); the stability of that completed partition was not measured. Leiden's seed ARI is 0.46 to 0.65.

In Part J, the "wider score" is I3's, extended to k = 10,000. "Level b" is a spherical e-means file of 2^b centroids fitted on the build's population. A "chain" names the levels from fine to coarse, as in 21-18-15.

### J0. Disk and inputs (minutes)

As F0. Outputs go under `ruler-20261109/j/`. Record free space and the storage forecast for each task.

### J1. Centroids placed against centroids (CPU with short GPU steps)

Today every centroid gets its position from the network. In a chain, only the coarsest level does. Each finer centroid is placed against its 15 nearest centroids of the next coarser level by the rule that places a point: the center is the nearest parent's position, the radius is 0.45 of that parent's nearest-neighbor gap, and the offset comes from `micro_source10`. Points are then placed against the finest level as now, from saved neighbor ids. The client file has the same size and the client code does not change, because it only holds the finest level's positions.

- **Levels.** MiniLM 84.7M: 12, 15, 18, 21 (18 and 21 exist; fit 12 and 15 on the population, 3 epochs). MONET 69.7M: 12, 15, 18, 20 (fit 12 and 15). The centroid-to-parent searches are exact and take seconds.
- **Development at 4M** on T3's three cells (OpenAlex with labels, MONET, MiniLM), finest level 262K: flat 18; chains 18-15 and 18-15-12; and flat 15, as the coarse reference. Wider score at k = 15, 100, 400, 2,000, B15, R0.1%, R1%, topic retention on OpenAlex.
- **Full size.** Flat 21 and flat 18 (existing); chains 21-18, 21-18-15 and 21-18-15-12 on MiniLM; 20-18, 20-18-15 and 20-18-15-12 on MONET. Re-place from T1's and H2's saved ids. Outside queries, d50 on MiniLM and pq64-d50 on MONET.
- **Rule variants,** on the best chain only: the parent radius at 0.3 and 0.6; 30 parents in place of 15; and a point placed against its 15 nearest fine centroids as now, or against the children of its nearest coarse centroids (I2's nested search), so the two ideas are scored together.
- **Measures.** The wider score at k = 15, 100, 400, 2,000 and 10,000; T1's table; I3's separation at 15 and 400; occupancy only as a record; and the same-leaf share for centroid leaves.

**Pass.** At full size on both spaces a chain is within 1.5 points of the flat fine file at 15 neighbors and on B15, within 5 points of the flat coarse file at 100 and 400, and not below either flat file at 2,000. Name the shortest chain that passes. If none does, report which range each chain moves and where the errors enter (score each level's centroids as if they were points: the wider score of level b's positions against level b's own true neighbors).

### J2. EVoC with e-means (CPU, short GPU steps)

e-means covers every point and has no notion of a place. EVoC finds places that survive a new seed and leaves the rest as noise. This task asks why the noise is so high over centroids, and whether cores can anchor a partition that covers everything.

On MiniLM 84.7M, MONET 69.7M and OpenAlex 18.27M (labels), with Q10's centroids (one per 500 rows) as the common unit:

- **Why so much noise.** e-means spreads centroids to cover the space, which flattens the density EVoC looks for, and Q14's mass weights were capped at 8 copies. Run EVoC three ways and report noise share, cluster counts per layer and core ARI over three seeds:
  - over centroids with capped copies (Q14's rule, the reference);
  - over centroids with uncapped copies in proportion to mass, at 8,192, 32,768 and Q10's count;
  - over a uniform sample of 2M raw rows of the population (and 8M if 2M runs in under 20 minutes), with each centroid then taking the majority label of its sampled rows.
- **Completing the partition.** With the best core set at about 150 and about 2,048 clusters, give every noise centroid a container three ways:
  - **nearest core:** the core with the nearest mean (Q14's rule);
  - **spread:** labels spread from core centroids along Q10's similarity-weighted 15-NN graph, each noise centroid taking the label that reaches it first by weighted shortest path;
  - **seeded Leiden:** Leiden CPM over the same graph started from the core labels with core centroids fixed, noise free to move, and F4's balance rule.
- **Score** each completed partition beside Q10's Leiden and mass-weighted k-means at the same counts: the share of a query's true 15 and true top 0.1% in its container, sizes and Gini, seed ARI of the whole partition and of its core part over three seeds, field and subfield purity on OpenAlex.
- **Is noise where the map is weak?** Split I3's wider score, B15 and the cosine to the nearest centroid by whether the query's centroid is core or noise. If the map is good on cores and poor on noise, noise is a property of the data and should be shown as such.
- **Levels.** Whether EVoC's layers nest: the share of each layer's clusters that fall inside one cluster of the next coarser layer. If they nest, they are a candidate for the levels of a world, with e-means centroids as the leaves.

**Decides** whether a partition anchored on cores is both stable (whole-partition seed ARI of at least 0.8, against Leiden's 0.46 to 0.65) and within 1 point of Leiden on the true-15 share. Deliver a page that says which of the three completions to use, how much of a collection is honestly "between places", and whether cores should name places while centroids carry the detail.

### J3. GPU lane

Each item stands alone and writes its own page. Run in order.

| Item | What | Why | Rough GPU |
| --- | --- | --- | --- |
| G1 | Level fits for J1 (2^12 and 2^15 on both populations) and the exact 15-NN graphs among each level's centroids. | J1's inputs. | under 1 h |
| G2 | **A fitted layout for the coarsest level.** cuML UMAP in 3D of the 2^15 and the 2^18 centroids of each space (15 neighbors, `min_dist` 0.1, three seeds), fresh and started from network positions. Use each as the top of J1's chains in place of the network, and score the whole map with the wider score. | I4 showed a kNN-graph layout holds the range the network does not. If a layout of 32K centroids can replace the network, the far range no longer depends on network quality and a map needs no network. E1 scored fresh centroid layouts only at 15 neighbors. | under 1 h |
| G3 | **A wider network.** MiniLM at width 4096, 3D, on T2's 6M rows, same recipe and update count. W4 forecast 9.8 hours at this width; allow 11. Score it alone with the wider score, and as the top of J1's best chain. | The network is flat at about 40% on MiniLM at every depth. Rows add 1 to 2 points. Width is the untested lever. | 11 h |
| G4 | **All eligible MiniLM rows.** T1's population rule over the full corpus (about 343M eligible), on T1's 2^21 file with J1's named chain, as Q18 did for 171M: search for the new rows only, placement, truth for the development queries, T1's table and the wider score. Forecast first; skip if storage would pass 60 GiB. | The cost and the scores of a build four times the size on a fixed file, and whether a 2^21 file still holds at 160 rows per centroid. | 5 to 7 h |
| G5 | A network trained on centroids. T2's recipe with the 2^18 MiniLM centroids as its training rows and their own 15-NN graph, then used to position 2^18 and 2^21. | Whether the network is better spent on the units it has to place. | 3 h |

If G1 and G2 finish before J1 needs the lease, start G3 at once. If the lane empties before G10, report that at once.

### Gate G10 (stop and report)

Report J1's chain table at 4M and at full size with the named chain or the per-level error table; J2's page; and G2 to G5. The decisions at G10:

1. **How centroids get their positions:** the network for all, a chain, or a chain on a fitted layout with no network.
2. **Containers:** Leiden over centroids, or EVoC cores completed over centroids.
3. **Whether the build is redone** with the named design at 84.7M and 69.7M as the working builds.
4. The sealed confirmation, publishing, the remaining storage cleanup, and the note on Part F's four OpenAlex rows, still open.

**Cost for Part J.** From Parts H and I: a full placement is about 20 minutes on 12 processes; a wider-score map is about 1.2 core-hours; EVoC on 508K points took under a minute; Leiden on 169K centroids takes 2.5 to 13 minutes per resolution; e-means at 2^15 on 100M rows is minutes; Q18 searched 86.5M new rows in 1.7 GPU-hours. J1 about 80 core-hours (some 30 placements and 40 wider scores), J2 about 40, G1 and G2 about 2 GPU-hours, G3 11, G4 5 to 7, G5 3. Storage: J1 about 40 GiB (layers per chain, 1 GiB each per space), J2 under 5, G4 up to 60.

## Part L: the top level and the far range, the recipe on fresh spaces, and places with names

Run only after the owner answers G10. The owner's answer (November 17): adopt the chained builds and run the sealed confirmation (done, K1), and plan the top-level work, the no-network recipe on a fresh space, and places and names for another agent.

### G10 and K1 outcome (November 17)

Records: `j1-learning.md`, `j2-learning.md`, `g2-learning.md` to `g5-learning.md`, `g10-report.md`, `k1-learning.md`.

- **The chain works.** With the network positioning only the 2^15 level, MiniLM 84.7M scores 97.5 / 88.9 / 76.6 / 57.6 / 33.6 at 15 / 100 / 400 / 2,000 / 10,000 neighbors (flat 2^21: 97.1 / 68.2 / 45.7 / 37.8 / 32.4). MONET 69.7M: 99.4 / 97.2 / 91.4 / 81.7 / 64.7. The client file and code are unchanged.
- **It costs the widest scale.** R1% −3.5 (MiniLM) and −1.6 (MONET) against the flat fine file; MONET −3.8 at 10,000, where the network alone is best (71.2).
- **Working builds:** `k/builds/minilm-84m` (c21-18-15) and `k/builds/monet-69m` (c20-18-15, pq64-d50).
- **Confirmed once on sealed MiniLM queries:** 97.5 / 89.4 / 77.6 / 58.8, all five pre-set lines held, within 1.6 points of development. Those test queries are spent.
- **The top can be a fitted layout.** A cuML UMAP of the 2^15 centroids equals the network to 2,000 neighbors and loses 1.1 (MiniLM) and 4.8 (MONET) at 10,000 (G2).
- **A network trained on centroids places them much better** (2^18: 71.1 against 50.8 at 15), but only the level it was trained on (G5). A top trained on the 2^15 centroids under the chain was not run.
- **Width is not a lever** (G3). **The 2^21 file serves 343M rows** except for B15 (G4).
- **EVoC:** noise is in the data (58 to 98% over raw rows); cores are stable (0.77 to 0.93) and nest exactly; no completion beats Leiden over centroids (seed ARI 0.66 to 0.89 at full size). Containers are Leiden's; cores are candidates for named places.
- **Hunt-lab (November 17):** in the British Library map, whole clusters are not convex (median hull purity 1.3 to 1.7%), and the prototype draws the hull of each cluster's densest 30%.
- **Scoring code.** `confirm.py` computes the wider score, B15 and the share at 0.1% of the collection with two exact GPU passes and no vector gathers, in about 10 minutes for five maps at 84.7M. Use its `truth` and `map_scores` for full-size scoring in Part L; it reproduces J1's numbers to 0.1 point. Do not call `run test`.

In Part L, "the chain" is fine-18-15 with 15 parents and radius 0.45. "Share at 0.1%" is the share of a query's true top 0.1% found within its nearest 0.1% on the map, and "share at 1%" the same at 1%.

### L0. Disk and inputs (minutes)

As F0. Outputs go under `ruler-20261109/l/`. Record free space and the storage forecast for each task.

### L1. The top level and the far range (GPU and CPU)

- **A yardstick: what a 3D layout can hold.** Nobody has scored a fitted layout at wide depths. On a uniform sample of each population (MiniLM and MONET at 4M and 8M rows; OpenAlex 4M with labels), fit cuML UMAP in 3D (15 neighbors, `min_dist` 0.1, two seeds) and score the sample against its own exact truth: the wider score with k scaled to the sample (the same shares of the collection as 15, 100, 400, 2,000 and 10,000 at full size, and the plain k as well), and the shares at 0.1% and 1%. Score the same sampled rows at their working-build positions and at their network positions the same way. This says how much of the far range is missing from our maps and how much no 3D layout holds.
- **Tops for the chain,** each used as the 2^15 level of the chain on MiniLM 84.7M and MONET 69.7M:
  - **net-rows:** the N6 network (the working build).
  - **net-centroids:** G5's recipe trained on the 2^15 centroids and their own 15-NN graph, at 650,874 updates and at 100,000.
  - **umap-fresh** and **umap-from-net:** G2's two layouts, here with three seeds.
  - **umap-from-net-centroids:** UMAP of the 2^15 centroids started from net-centroids.
  - **umap-wide:** UMAP with 50 and 200 neighbors, since the far range is what a 15-neighbor graph sees least.
- **A second chain rule for the wide scale.** In J1 a child's offset inside its parent's ball comes from the embedding chart. Add one arm where the offset is the network's own displacement of the child from the parent, rescaled into the ball, so the network's order is kept inside each parent. Score it on the working chain.
- **Scores:** the wider score, shares at 0.1% and 1%, B15, per-level error for levels 15 and 18, and three seeds wherever an arm has a seed.

**Pass.** A top keeps the working chain within 1 point at 15, 100, 400 and 2,000 neighbors on both spaces, recovers at least half of the chain's loss against the flat fine file in the share at 1%, and is not below the network alone at 10,000. Name the cheapest. If none passes, report the best trade and how far each map sits from the yardstick.

### L2. The recipe with no network, on fresh spaces (GPU)

Everything so far is OpenAlex, MONET and MiniLM web text, all studied for weeks. This task runs one frozen recipe, with no tuning, on embeddings the ruler has never used.

- **Freeze the recipe first** in `l/l2/recipe.json`, before reading any fresh data:
  - **levels:** spherical e-means, 3 epochs, at 2^15, 2^18 and a finest level of the power of two nearest to rows / 40, fitted in parts when a flat fit does not fit the GPU;
  - **top:** L1's named top if it needs no trained network, otherwise cuML UMAP of the 2^15 centroids, seed 0;
  - **chain:** 15 parents, radius 0.45;
  - **points:** exact top 15 at the finest level, `micro_source10`;
  - **lookup:** pq32 with a shortlist of 50 and float16 rerank; if that finds under 80% of the exact 15 on 2,000 held-out rows, pq64;
  - **leaves and containers:** Q9's centroid leaves and Q10's Leiden over one centroid per 500 rows.
- **Spaces,** in order. Confirm each with `datacat status`, and use the whole set:
  1. `fineweb-edu-sample-10BT-chunked-500-jina-v5-nano` (a different model, 768-d float16, about 25M rows);
  2. `jina30m-multilingual-v1` (the same model across languages, about 30M rows);
  3. `wikipedia-en-chunked-120-all-MiniLM-L6-v2` (a familiar model on a new corpus, about 20M rows);
  4. `laion2b-en-clip768v2-sisap`, if its size and format allow (a third modality).
- **Roles.** For each space, hold out 4,096 rows drawn uniformly as development queries, and remove from the population every row whose vector equals a query's (exact digest) or whose cosine to a query is above 0.999. Write a manifest with the counts. Nothing sealed exists on these spaces and none is to be created.
- **Scores:** the wider score, shares at 0.1% and 1%, B15, client bytes, and the wall and GPU time of each stage. For the multilingual space, also report the scores by language of the query.
- **Two references per space,** so the recipe is read against something:
  - the same chain with a network at the top (T2's recipe on 6M rows, 2.9 GPU-hours), on spaces 1 and 2 only;
  - L1's yardstick on a 4M sample.

**Pass.** On every fresh space the recipe is within 2 points of the network-topped chain at 15, 100, 400 and 2,000 neighbors (where that reference was run), and its wider score at 15 is at least 90. Report the build time per million rows. If a space fails, say which stage broke and do not tune on that space.

### L3. Places and names (CPU, and a local language model on the GPU)

Containers cover everything and have unstable edges. Cores are stable and cover half. This task lays cores over the working builds as places, measures their shape on the map, and names them.

- **Places.** J2's stable core sets at about 150 and about 2,048 on MiniLM 84.7M, MONET 69.7M and OpenAlex 18.27M, with their nesting. A row is in a place if its Q10 centroid is a core centroid of that place.
- **Shape on the map,** at working-build positions, and at flat and network positions for comparison:
  - hunt-lab's measures: the purity of each place's convex hull (the share of rows inside the hull that belong to it), the share of rows inside three or more hulls, and the same for the hull of the densest 30%;
  - the same for Leiden containers, so cores and containers are compared;
  - whether a container's densest 30% on the map is its core: the overlap between the two sets of rows;
  - a non-convex outline with no hull: the set of Q9 centroid leaves a place owns, with the share of each leaf's rows that are the place's.
- **Names** (MiniLM and OpenAlex, which have text). For each place, 30 passages: 15 nearest its mean and 15 drawn at random from it. Ask the local model (`qwen2.5:32b` under `OLLAMA_MODELS=/data/ollama`, holding the GPU lease) for a name of at most five words and one sentence. Name the 150 level and the 2,048 level; a child's prompt includes its parent's name.
- **Are the names right?**
  - **Membership test:** for each place, 10 held-out passages from it and 10 from other places at the same level, shuffled; the model sees only the name and sentence and marks which belong. Report accuracy per level, and the same test with the name of a random other place as the floor.
  - **OpenAlex:** agreement between a place's name and its majority field and subfield, scored by the label scorer used in the review.
  - **Seeds:** name each place from two different samples of passages and report how often the two names pass each other's membership test.
- **MONET:** no text. For the 150 level, write contact sheets of 36 thumbnails per place from the 19.3M pool (`lsvoxel.monet_thumbs`) for the owner to look at. No names.
- **Export for hunt-lab:** `l/l3/<space>/places.json` with, per place: id, level, parent, name and sentence, row count, core centroid ids, mean position and extent on the working build, and its leaves. The lab reads it; nothing in the lab is changed.

**Deliverable.** One page: how much of each collection sits in named places at each level, how compact a place is on the map against a container, the membership accuracy of the names, and the export. No pass line.

### L4. GPU queue (run in order whenever the GPU is free and L1 and L2 are done or blocked)

| Item | What | Why | Rough GPU |
| --- | --- | --- | --- |
| Q21 | **A finer file for 343M.** Fit 2^23 in parts on the 343M eligible MiniLM rows, chain c23-21-18-15 with L1's named top, exact top 15 for all rows, and the wider score. Forecast first; skip if storage would pass 60 GiB. | G4 found the 2^21 file loses B15 at 164 rows per centroid. The rule says 343M wants about 8 million centroids. | 8 to 10 h |
| Q22 | L1's named top on OpenAlex 18.27M with a chain c20-18-15, scored with the wider score and topic agreement at each depth. | The chain has no result on the one space with labels. | under 1 h |
| Q23 | L2's recipe on `twitter100m-chunked-120-all-MiniLM-L6-v2` if it holds 50M rows or more. | The recipe at 100M on short, noisy text. | 3 to 5 h |
| Q24 | Three seeds of the whole no-network recipe on space 1, from the level fits down. | How much a map built from scratch moves with the seed. | 2 h |
| Q25 | **A network trained on the finest centroids** (added November 18 at the owner's request). T2's recipe (width 2048, 3D, seed 42, 650,874 updates) with the finest level's centroids as its training rows and their own exact 15-NN graph: MiniLM's 2^21 on the 84.7M build, then MONET's 2^20 on the 69.7M build, then OpenAlex's 2^20 on Q19's 18.27M build if the ceiling allows. Position that level with the network alone (no chain), place every point from the saved neighbor ids, and score with the wider score, B15, the shares at 0.1% and 1%, and the per-level error of the finest level. Compare, paired, with the flat file under the row-trained network, with the working chain, and on MiniLM with G5's 2^18 result. Persist each model and the centroid positions. | G5 trained a network on the 2^18 centroids: it placed that level much better (71.1 against 50.8 at 15 neighbors) and did nothing for 2^21, which it had not seen. Nobody has trained on the finest level and placed the full set. If it matches the chain from 15 to 2,000 neighbors, one network replaces the chain's levels; if it also holds 10,000 and the share at 1%, it beats the chain where the chain is weakest. | 3 h per space |

If the queue empties before G11, report that at once.

### Gate G11 (stop and report)

Report L1's yardstick table and the named top or the best trade; L2's table per space with times, and pass or fail; L3's page and export; and the queue. The decisions at G11:

1. **The top of the chain** for the working builds, and whether they are rebuilt with it.
2. **Whether the recipe is ready to be written up as a method** that needs no network, and on which spaces it is shown.
3. **Whether places and names go to hunt-lab** as they are.
4. Publishing, the remaining storage cleanup, and the note on Part F's four OpenAlex rows, still open.

**Cost for Part L.** From Parts J and K: a full-size score of five maps is about 10 GPU-minutes with `confirm.py`; a chain placement is 20 to 50 minutes on 12 processes; e-means at 2^21 in parts is about an hour for 85M rows at 384-d; an exact top-15 pass is about 1.3 GPU-minutes per million 384-d rows and about 3.6 per million 768-d rows; a network fit is 2.9 GPU-hours; cuML UMAP of 32K points is a second and of 4M points is minutes. L1 about 5 GPU-hours and 50 core-hours, L2 about 14 GPU-hours (four builds and two network fits) and 60 core-hours, L3 about 4 GPU-hours for the model and 40 core-hours. Storage: L1 about 30 GiB, L2 about 60, L3 under 5.

## Standing rules

- Development queries and clean references only. No confirmation sets, sealed test queries, predecessor reserves, or 255K-panel rows at or above 255,000.
- 2M training rows is the minimum for any evaluated fit; pilots at 256K or 512K are for plumbing only.
- Persist `model.pt` and coordinates for every fit, and write scores from saved coordinates so they can be recomputed on CPU.
- Report B15 beside label retention and top-1% precision every time. Do not select on B15 alone.
- One learning page per task under `latent-labs/research/campaigns/basemap-ruler-20261109/`, a dated entry in `logs/topics/basemap.md`, a local commit after each task, no push.
- From Part E on, read every gate on the mean of three seeds where an arm has randomness, and report a result within one seed spread of a line as "at the line", never as a stop.
