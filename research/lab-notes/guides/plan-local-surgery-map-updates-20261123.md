# Plan: local surgery for updating a chained 3D map (in-distribution, near-novel and far-novel arrivals)

Owner's draft of 2026-11-23, rewritten the same day with the review fixes (listed at the end). **Not launched. It starts when the owner says so.** Written to run overnight without check-ins and stop at one gate at the end.

## Why

Two ways of updating a centroid-chain map have been measured:

- **Frozen append.** N8 placed 33,994,015 unseen MONET rows on the older 70M map's 1M-centroid file: no old row moved, 89.2% within one centroid gap, under 0.1 point from exact. Lance P4 doubled Wikipedia (21M to 42M) and MONET (9.7M to 19.3M) with no old row moved and under 1 point between new and old rows. Halving the fine-centroid resolution cost 3.1 points (Wikipedia) and 0.5 (MONET) at 15 neighbors, and retraining without anchors moved 46 to 56% of partitions.
- **Anchored full rebuild.** MONET 70M to 104M refitted every centroid level and reused the frozen top network, which kept the large regions in place.

Not measured: the case in between. New rows arrive, some like what the map already holds and some unlike anything in it. Can the map be repaired only where it needs it (new centroids for the new material, splits for overloaded cells, new rooms, spacing, shells, names) so the new material forms its own rooms while most existing rooms stay where they are?

## What the owner should be able to say at the end

1. How much frozen append degrades when new kinds of images arrive.
2. Whether the PCA-768 fitted on web photos keeps enough of the signal for engravings and for microscopy.
3. Whether a cheap test separates "new kind of image" from "more of the same" and from "this cell is now too full".
4. Whether local surgery matches an anchored rebuild on the new material while leaving old positions, rooms, tiles and names mostly unchanged.
5. Which rule for placing new centroids works best.
6. What an update costs per million new rows in GPU time, CPU time, tiles rebuilt and naming spend.

## Terms used below

- **T0**: the map before the update. **T1**: the batch that arrives.
- **Top network**: the small network that gives the coarsest centroids their 3D positions.
- **Room**: a container in the hunt world, cut over the finest centroids on the map.
- **Old rows / new familiar rows / new novel rows**: the three groups every score is split by.

## Three tiers

All three run through the same T0 to T1 harness.

| Tier | T0 | T1 | Space | What it isolates |
| --- | --- | --- | --- | --- |
| **1. Withheld MONET** (no downloads, exact reference) | about 15.3M MONET rows | about 4.0M: about 2.0M from 12 withheld domains, about 2.0M familiar rows, with 3 domains deliberately doubled | DINOv2 ViT-g, PCA-768 (on disk) | The algorithm alone. The full 19.3M world is the reference for what the result should look like. |
| **2B. MONET + British Library** | the existing 19.3M MONET world if its centroid tables and positions are on disk (check in S0), otherwise Tier 1's T0 | 250K British Library images embedded with DINOv2 ViT-g and the frozen PCA | same as Tier 1 | Real outside material that borders MONET's book and illustration regions. |
| **3. MONET + microscopy** | same T0 as 2B | RxRx1 (125,510 wells) first, then RxRx3-core (222,601 wells) | 6-channel image to 3-channel colour, then as Tier 1 | Material far from anything in the map, with labels (cell type, gene, compound) to check that structure survives inside the new rooms. |
| **2A. SigLIP pilot** (optional, last) | 2.0M MONET SigLIP 2 vectors | 1.08M British Library SigLIP 2 vectors | SigLIP 2, 1152-d, no PCA | A second encoder. Runs only if S0 confirms the two sets used the same checkpoint and normalisation, and only if time remains. |

### How the withheld domains are chosen (Tier 1)

The 12 withheld domains are taken from the 145 containers of `world-monet-v1-leaf16`, which were cut by vector similarity without consulting the map. They are picked with seed 0: four each from the most isolated, middle and least isolated third, where isolation is the cosine between a container's mean vector and its nearest other container's. The three doubled domains are picked the same way from the remainder.

This has a consequence the report must state: the withheld domains are separable in vector space by construction, so Tier 1's capture rates are an upper reading. Tier 1 tests the machinery; Tiers 2B and 3 test real novelty. Report Tier 1 capture separately for the four least isolated domains, which are the closest it gets to a hard case.

### Top networks (who has seen what)

- **Tier 1:** the existing top network was trained on centroids of all of MONET, including the withheld domains, so it cannot be used. Train a small top network on T0's 2^15 centroids only (the T2 recipe at reduced width, about 30 GPU-minutes; record its wider score against the existing one on T0 rows). Every Tier 1 arm that uses "the frozen top" uses this one. As a labelled side reading only, also place the new centroids with the existing network to show what leakage is worth.
- **Tiers 2B and 3:** the existing top network has never seen British Library or microscopy images, so it is used as is.
- **Tier 2A:** no top network exists in SigLIP space. Train a small one on the T0 SigLIP centroids (about 10 GPU-minutes), with levels 2^12 and 2^15 for 2M rows.

### Microscopy preprocessing and the PCA check

- Each well's six fluorescence channels become one 3-channel image. Use the channel colours from Recursion's published code if they can be found; otherwise a fixed matrix written into the record. Clip each channel at its 1st and 99.5th percentile. The encoder, the room mosaics and the naming sheets all read the same image.
- **PCA check (S0).** For held-out MONET, British Library and microscopy: the share of each unit vector's squared length kept by `gsv:/data2/monet/random-dino-6m/pca768-model.npz`, and the overlap of the 15 nearest neighbors in 1536-d against PCA-768. If RxRx3-core ships OpenPhenom embeddings, also compare label purity of the 15 nearest neighbors against them; if it does not, drop that comparison and say so. Do not download a model for it.
- If the PCA drops more than 35% of microscopy length or its 15-neighbor overlap is under 60%, Tier 3 still runs, and a 2M MONET + RxRx comparison of native 1536-d against PCA-768 is added. This does not stop the plan.

## Four arms, run on every tier

Every arm starts from the same T0 (chain 2^15, 2^18, and 2^20 where the row count supports it; `micro_source10`; rooms cut on the placement centroids; spacing 1.5; tight shells) and receives the same T1.

| Arm | Centroids | Positions | Rooms | Role |
| --- | --- | --- | --- | --- |
| **0. Frozen append** | T0's, unchanged | lookup plus `micro_source10` on T0 centroids; no old row moves | each new row takes its nearest centroid's room; nothing else changes | The baseline. |
| **1. Local surgery** | T0's kept, plus new centroids for the novel pool, plus splits of overloaded cells | old rows stay (variant `1-pin`, the default; `1-resplit` re-places rows inside split cells and is reported beside it); new centroids placed by the sub-arms below | untouched rooms keep their seeds; overloaded rooms split; new rooms on the new centroids; spacing warm-started from T0; shells and names redone for touched rooms only | The candidate. |
| **2. Anchored rebuild** | every level refitted on T0 and T1 together | the frozen top network, then the chain and every row re-placed | seeded from T0's room centres plus seeds for the new mass | The quality reference. |
| **3. Unanchored rebuild** | refitted | a fresh cuML UMAP top and a fresh chain | fresh | How much moves when nothing is held. |

### Arm 1 in five steps

1. **Novelty and overload test.** Score each T1 row against T0's finest centroids (nearest 15).
   - Novel: nearest-centroid cosine below T0's own 1st percentile, or the local novelty ratio from `latent-basemap/experiments/metrics/ood_confidence.py` above a threshold swept over 1.15, 1.30, 1.50.
   - Overloaded: among rows not flagged novel, any T0 finest centroid whose count passes 2.0 times the median cell, or any room whose mass passes 2.0 times the target.
   - Only make a new centroid where flagged rows form a group of at least 30; stragglers fall back to frozen append.
2. **New centroids and splits.** Spherical e-means on the novel pool only: about one fine centroid per 64 rows, and one coarse anchor per 32 fine ones (at least 8) when the pool is over 100K. Their ids are appended; no T0 id changes. Each overloaded cell splits into 2 to 4 children under its existing parent.
3. **Placing the new centroids.** Three rules compared:
   - `1a`: coarse anchors through the frozen top network, fine ones chained below them (radius 0.45).
   - `1b`: as `1a`, then any anchor that lands inside an existing room's bounding sphere is pushed out to 1.2 times that room's radius before its children are chained.
   - `1c`: each anchor starts at the weighted mean position of its 15 nearest T0 centroids in vector space, then the same push as `1b`.
   - In all three, every new row and every row of a split cell is placed against the exact appended centroid table, and rooms are cut on those same centroid ids.
4. **Rooms and spacing.** Untouched rooms keep their seeds and members. Overloaded rooms get a balanced split. New centroids get balanced 3D k-means into about (novel rows ÷ target room size) rooms. Spacing starts from T0's spaced centres and removes overlap (1.5, gap 1.3), with and without a spring holding untouched rooms.
5. **Shells, tiles, names.** Rebuilt for split and new rooms only. Names for touched rooms only, with the captions of the 5 nearest existing rooms given as context.

### Settings are fixed after Tier 1

The novelty threshold, the overload factor, the minimum group size, the placement rule and the spring weight are chosen on Tier 1 and written to `frozen-settings.json` with a hash. Tiers 2B, 3 and 2A use that file unchanged. If a tier clearly needs a different value, run it as a separate, labelled extra and report both.

### Seeds

Seed 0 everywhere. On Tier 1, the cheap stages of Arms 1 and 3 (new centroids, splits, placement, room cuts) are repeated with seeds 1 and 2 and the spread is reported. A difference between arms counts only if it is larger than that spread.

## Scores (every arm, every tier)

1. **Neighborhoods**, by group: the wider score at 15, 100, 400, 2,000 and 10,000 neighbors, and B15.
   - old rows: no more than 0.5 point below T0 alone;
   - new familiar rows: within 1.0 point of old rows;
   - new novel rows: within 2.0 points of Arm 2 at 15, 100 and 400; plus label purity of the 15 nearest (withheld domain in Tier 1, British Library against MONET in Tier 2, cell type and perturbation in Tier 3).
2. **Stability:** share of T0 rows whose position did not change (target over 95%); median and 95th-percentile displacement of untouched rooms in room radii; rank correlation of distances between old rooms (target at least 0.995); share of each untouched room's 5 nearest rooms kept (target at least 90%).
3. **Containment:** share of novel rows that end in new rooms (target at least 85% on Tier 3, 75% on Tiers 1 and 2); share of familiar T1 rows wrongly flagged novel (under 5%); voxel purity at 512³ (at least 95%); rows more than 30 units from where their neighbors are (under 0.1%).
4. **What changed for a visitor:** share of T0 shells, tiles and names that are byte-identical; a 3D page per tier showing unchanged rooms grey, split rooms amber and new rooms cyan, with names on the new rooms.
5. **Cost:** GPU minutes, CPU core-hours, share of tiles rebuilt, naming spend, each also per million new rows.

Targets are for reading the result. Missing one is a finding to report, not a reason to stop.

## Steps

Order of priority: S0, S1, S2B, S3, S6, S4, S5. Tier 2A runs last and only if time remains.

- **S0. Checks and staging.**
  1. Confirm every named input exists and record free space. Decide the T0 for Tiers 2B and 3 (existing 19.3M world, or Tier 1's T0).
  2. Check the SigLIP checkpoint and normalisation of the two SigLIP sets (decides whether 2A can run).
  3. Download RxRx1, then RxRx3-core (`hf:recursionpharma/rxrx3-core`, CC-BY-NC-SA-4.0). Check each listed size first and do not start a download over 25 GiB.
  4. Make the 3-channel images. Embed RxRx1, RxRx3-core and 250K British Library images (`gsv:/data/images/british-library-book-images/thumbs`) with DINOv2 ViT-g; keep the 1536-d vectors and apply the frozen PCA.
  5. The PCA check above.
- **S1. Tier 1.** Build T0 and its top network. Run Arms 0, 1 (`1a`, `1b`, `1c`), 2, 3. Choose and freeze the settings. Reading G1: Arm 1 against Arm 0 and Arm 2 on novel rows, share of T0 rows unmoved, far-flung rows.
  - If Arm 1 does not beat Arm 0 on novel rows at 15 and 100 neighbors by more than the seed spread under any placement rule, spend at most one more hour finding out why, write it down, and continue to S2B and S3 with Arms 0 and 2 plus the best Arm 1 variant. The later tiers still answer questions 1 and 2.
- **S2B. Tier 2B.** Arms 0, 1 (frozen settings), 2. Does the push in `1b` keep British Library rooms from landing inside MONET's book rooms?
- **S3. Tier 3.** RxRx1 first, then RxRx3-core. Arms 0, 1, 2. Label purity inside the new rooms; displacement of distant rooms. The 1536-d comparison if the PCA check called for it.
- **S4. Pages and names.** Shells, mosaics, names for touched rooms, and the three-colour 3D page for Tier 1 and Tier 3 (and 2B if time allows), served on the LAN only.
- **S2A. SigLIP pilot,** if S0 allowed it and time remains.
- **S5. Report.** `latent-labs/research/campaigns/local-surgery-20261123/report.md`: one table per tier, the six answers, failures, cost per million rows, what was not run. A dated entry in `logs/topics/basemap.md`.

- **S6. Growth replay (added 2026-11-23 at the owner's request; runs after S3, before S4).** The question: does surgery hold up when applied round after round, and what does the map look like as it grows?
  1. Cut Tier 1's arriving batch (3.77M rows) into 8 rounds with seed 0. Familiar rows are spread evenly. Each withheld domain gets a start round (two domains start in each of rounds 1 to 6) and then arrives over the following three rounds, so some rounds bring a new kind of image and some only grow what earlier rounds started. The three doubled domains arrive in rounds 2 to 5.
  2. Apply surgery after each round with the frozen settings, each round starting from the previous round's map. No setting changes between rounds.
  3. After every round record: the centroid table and positions added; each new row's position; the room table (id, centre, radius, row count, state, round of birth, parent room for a split); and the scores on one fixed query set (old rows, familiar arrivals so far, novel arrivals so far), plus the stability measures against round 0.
  4. Compare the end state with the single-shot Arm 1 and with Arm 2. Report drift: do scores, room displacement or the count of rooms get worse with the number of rounds?
  5. Write `growth/rounds.json` (the per-round tables and scores) and a 2M-row sample of positions with each row's arrival round, in the output folder. Add a round slider to the three-colour 3D page: rooms and rows appear at their round, new rooms teal in the round they are born, split rooms amber.
  - Limits: 1 GPU-stage hour and 10 CPU-core hours inside the plan's totals. If Tier 1's single shot took 2 minutes, eight rounds should take under 30.

### Names

- Untouched rooms are not renamed. In Tier 1, T0's rooms take the name of the full-data world's room they overlap most, at no cost.
- Only split and new rooms are sent to the naming pipeline. Cap: **$5** in total across tiers. If the cap would be passed, name the largest touched rooms first and list the rest as unnamed.

### The article

Do not change the article. Write the proposed change to the "Local surgery" status in `gsv:~/.agent/moonshine/basemap-recipes/src/figures/MapUpdates.tsx` as a patch file beside the report, with the numbers it would cite. The owner applies it.

## Limits

- **Disk.** Outputs under `gsv:/data2/latent-basemap-research/local-surgery-20261123/`; worlds and tiles where the hunt builders write them (`gsv:/data2/hunt-lab/cluster/`), in folders prefixed `surgery-`. **90 GiB new in total, keeping 150 GiB free on `/data2`** (343 GiB free when this was written; the archive of old rounds is freeing more). Nothing on `/` or `/tmp`. Check `df` before each step and forecast its output.
- **GPU:** 10 stage-hours. One GPU job at a time, through the lease with the fail-closed wait; 26 GiB cap per process; stop and report if free memory falls under 1 GB while allocating.
- **CPU:** 120 core-hours. Long jobs through `systemd-run --user` with a memory limit.
- **Money:** $5, naming only.
- **Network:** the two RxRx downloads and nothing else. Nothing uploaded or published. RxRx3-core is non-commercial share-alike: its images and thumbnails stay on this machine and the LAN.
- **Time:** 12 hours from launch. At 12 hours, finish the step in hand, skip the rest, and write the report on what was done.
- **Code:** `gsv:~/code/latent-basemap/experiments/local_surgery_20261123/`. Hunt-lab changes in a new worktree `gsv:~/code/latent-hunt-lab-surgery` on branch `surgery-20261123`; another session is working in `latent-hunt-lab`, so do not edit its tree, merge to master, or restart its servers. Local commits by path at the end of each step in `latent-labs`, `latent-basemap` and the worktree; no push.
- Existing worlds, the ruler campaign folders, `/data2/monet` and `/data/images` are read-only.
- Development queries only.

## Stop gate

**Stop at once and report** on any of: a kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; `/data2` under 150 GiB free; a limit above reached; an input that fails its check in a way that makes a whole tier meaningless (then skip that tier, not the plan).

**Do not stop** for: a missed target, a failed sub-arm, the PCA check, or phone and browser checks beyond one automated screenshot per page. Record and continue.

**The gate is the end of S5.** Stop there for the owner. No 104M run, no change to a served world, no article edit, no upload.

No interim check-ins. One message at the end, or one at a hard stop.

## Not known going in

1. Whether the web-photo PCA keeps microscopy structure. S0 measures it.
2. Whether the top network sends unfamiliar centroids to empty space or onto existing rooms. `1a` against `1b` and `1c` measures it.
3. Whether the novelty test splinters ordinary odd photos into junk rooms. The minimum group size is the guard; the false-flag rate measures it.
4. Whether inserting 20 to 40 new rooms at the edge shifts distant rooms. The spring comparison measures it.
5. Whether the small Tier 1 top network is as good as the existing one. S1 records the difference; if it is more than 2 points on T0 rows, say so beside every Tier 1 number.
6. Sizes of the RxRx downloads and whether OpenPhenom embeddings ship with RxRx3-core are from the draft and unchecked.

## Changes from the draft

1. Tier 1 no longer uses the existing top network, which had seen the withheld domains; it trains one on T0 only.
2. The SigLIP pilot gets its own top network, becomes optional and runs last.
3. Naming cap raised from $2 to $5, and only touched rooms are named.
4. Outputs moved to `/data2` (space was freed), with the hunt builders' own output folders allowed and counted.
5. The withheld domains are defined from containers cut without the map, and the report must say Tier 1 capture is an upper reading.
6. Settings are frozen after Tier 1.
7. Added: the stop gate, the 12-hour limit, seeds, and the GPU safety rules.
8. The article is not edited; a patch is proposed.
9. Steps renumbered consistently; licence note for RxRx3-core; the OpenPhenom comparison and the channel colours are conditional on what is actually available. A third placement rule (`1c`) is defined, since the draft's question 5 named three.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-local-surgery-map-updates-20261123.md
steps S0, S1, S2B, S3, S4, (S2A if allowed and time remains), S5, then stop
at its gate. It runs overnight with nobody watching: no interim check-ins,
one message at the end or at a hard stop.

Read first: that plan in full; in latent-labs/research/campaigns/
basemap-ruler-20261109/: g11-report.md, n1-monet-104m-learning.md,
q25-learning.md, t6-local-placement-learning.md; in
research/campaigns/lance-maps-20261119/: p4-learning.md; in
research/campaigns/hunt-tiles-20261122/: e3-c18-cuts.md, e3-worlds.md,
tile-format.md. Reuse their code for e-means levels, the top network, the
chain, micro_source10, the wider score, the room cut, spacing, shells,
tiles and naming rather than rewriting it.

Limits: 90 GiB new keeping 150 GiB free on /data2, 10 GPU-stage hours,
120 CPU-core hours, $5 naming, 12 hours wall clock, two RxRx downloads and
no other network use, nothing uploaded. GPU through the lease with the
fail-closed wait and the 26 GiB cap, one GPU job at a time; long jobs
through systemd-run --user with MemoryMax; nothing on / or /tmp. Stop and
report on any nvidia_uvm, soft lockup or general protection kernel line,
or under 1 GB of GPU memory free while allocating.

Hunt-lab work goes in a new worktree ~/code/latent-hunt-lab-surgery on
branch surgery-20261123; do not touch the latent-hunt-lab tree or its
servers. Do not edit the basemap-recipes article; write a patch file.
Persist per-row and per-room results, write a page as each step ends, and
commit locally by path (no push) at the end of each step.
```
