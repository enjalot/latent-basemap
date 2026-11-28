# Plan: local surgery, round 2 (fix the record, then test the four weak spots)

Written 2026-11-24. **Not launched. It starts when the owner says so.** For an executing agent, to run unattended and stop at one gate at the end.

Follows `plan-local-surgery-map-updates-20261123.md`. Its report is `research/campaigns/local-surgery-20261123/report.md`; the owner's review of it is in `logs/topics/basemap.md` (entry of 2026-11-24) and in the article at `gsv:/data2/moonshine-articles/local-surgery/content/surgery.md`.

## Why

Round 1 showed that local surgery keeps the existing map still and rescues unfamiliar material that plain appending ruins. It also left four weak spots, and its report describes some results more favourably than its tables do. This plan corrects the record first, then runs one experiment per weak spot.

**What the owner should be able to say at the end.**
1. Whether a domain that arrives over several rounds can get back the mid-range quality it loses today, and what that costs in moved rows.
2. Whether existing rooms can be kept from creeping over many rounds.
3. Whether far-novel material can be sent to open space instead of the middle of the map, without hurting near-novel material that belongs beside its relatives.
4. Whether the mid-range gap to a rebuild on near-novel material can be closed by where new anchors are placed.
5. Whether the second-pass rule holds on data it was not chosen on.
6. What one real updated hunt world costs to build, and a world ready for the owner to fly.

## Part A. Correct the record (no compute; do this first)

Edit the round 1 pages in place and mark each change with "Revised 2026-11-24".

1. **Report summary.** Replace "Local surgery works across…" with a statement that matches the tables: it keeps the old map fixed in every setting; it matches or beats a rebuild at 15 neighbors in four of five tiers; it misses the 2-point target at 100 and 400 neighbors on British Library in both encoders, on RxRx1 at 15 and 100, and after eight rounds.
2. **"Drift" in the growth replay.** The loss on new rows at 100 and 400 neighbors is present by round 3 and flat afterwards (82.8, 80.8, 79.2, then 79.0 to 79.6 at 400). Say that. What accumulates is room displacement, about 0.36 radii a round, and five-nearest rooms kept, 99.9% down to 93.8%. Say that separately.
3. **The second-pass rule.** State that "second pass when the first leaves over 100 rows per new centroid" was chosen after seeing the four datasets it is judged on, and is unconfirmed until Part B5.
4. **The push.** Add to the Tier 3 page that the 22 RxRx3 rooms overlap no existing room and sit in one clump at the centre of the map (`gsv:/data2/hunt-lab/cluster/surgery-view/shots/t3-rxrx3.png`). Zero overlap is not the same as a visible island.
5. **"Worlds".** Wherever S4 says shells, tiles or worlds were rebuilt, say what was built: room-level 3D pages and names. No picture tiles or mosaics were rebuilt, and tile shares are counted from changed rooms.
6. **The proposed article patch.** Change the badge from "Measured · Local Surgery (5 Tiers)" to wording that carries the scope: measured at room level on a 19M map, one update and eight rounds. Keep the mid-range line. Still do not apply it.

## Part B. Experiments

**Rule for all of them: choose on Tier 1 and the growth replay, freeze, then confirm on the outside tiers.** Round 1's settings stay the baseline and are rerun where a comparison needs it. Any new setting is chosen using only withheld MONET (one shot and replay), written to `frozen-settings-r2.json` with a hash, and then applied unchanged to British Library, RxRx1, RxRx3 and the fresh datasets of B5. A setting tuned on an outside tier is reported as a labelled extra and cannot become the recommendation.

Three seeds wherever a stage is cheap (new centroids, placement, room cuts, spacing). A difference counts only if it is larger than the seed spread.

Scores are round 1's: the wider score at 15, 100, 400 and 2,000 neighbors and B15 by group (old, new familiar, new novel); rows unmoved; room displacement; five-nearest rooms kept; novel rows in new rooms and inside existing room spheres; label purity.

### B1. A domain that arrives in parts

**Problem.** In the replay, a domain's centroids are fitted on its first third and later rows are absorbed by splitting cells. Result after eight rounds: 79.2 at 400 neighbors against 85.8 in one shot, 45 new rooms and 164 from splits against 176 and 27.

**Test.** Same eight-round schedule and seed. After a round, refit the coarse and fine centroids of a *new-origin region* (centroids created after round 0) on all rows it holds so far, place them again with the frozen placement rule, and re-place only that region's rows. Rows and centroids from round 0 never move.

| Variant | When a new-origin region is refitted |
| --- | --- |
| baseline | never (round 1's replay, rerun) |
| every | after every round in which it received rows |
| grown | when its row count has reached 1.5 times the count at its last fit |
| final | once, after round 8 |

**Report.** Scores per round and at round 8 against one shot and against the baseline; the share of new-origin rows whose position changed in each round and how far, since this is the price; room counts; time.

**Line.** At round 8, new rows within 2.0 points of one-shot surgery at 100 and 400 neighbors, with every round-0 row unmoved. If two variants pass, prefer the one that moves fewer new-origin rows.

### B2. Rooms that creep

**Problem.** Existing rooms shifted 2.9 radii (95th percentile) by round 8, about 0.36 a round. Eight rounds stayed above the 90% line for five-nearest rooms kept; many more would not.

**First, find out why.** Check whether each round's spring pulls rooms toward their positions in the previous round or toward round 0. If it is the previous round, that alone explains steady creep.

**Test.** A 24-round replay (the same 3.77M batch cut into 24, same rule for when domains start) with:

| Variant | Spacing rule |
| --- | --- |
| baseline | round 1's, as run |
| home | the spring always pulls toward round-0 positions |
| pinned | round-0 rooms cannot move at all; new and split rooms find space around them |
| reset | baseline, plus every 8 rounds re-solve spacing with round-0 rooms returned to their round-0 positions |

**Report.** Displacement and five-nearest kept per round for each; remaining shell overlap, since pinning may leave overlap; scores of old and new rows (expected unchanged, verify).

**Line.** At round 24: 95th-percentile displacement under 1.0 radius, five-nearest kept at least 95%, shell overlap no worse than baseline.

### B3. Far-novel material lands in the middle

**Problem.** The 1.2× push only moves an anchor out of the room it hit. Microscopy ends as a clump at the centre of the map.

**Test.** Two new placement rules, compared with `1b` and `1c`:

- `1d` (by distance): start from `1c`. Then set each new region's distance from its nearest existing relatives by how unlike them it is in vector space: a region as close to its relatives as existing neighbors are to each other stays adjacent; a region with no close relative is moved outward along the direction from the map's centre of mass through its starting point until it has clear space of at least two room radii on all sides.
- `1e` (local layout): start from `1c`, then run a short layout optimisation over the new anchors only, with attraction to their vector-space neighbors (old and new) and repulsion from everything, while every round-0 centroid stays fixed.

Choose settings on Tier 1 (the four most isolated withheld domains should move out; the four least isolated should stay beside their relatives). Freeze. Then run on British Library, RxRx1 and RxRx3.

**Report.** Scores; for each new room, the distance to the nearest existing room in room radii and the count of existing rooms within three radii; overlap; displacement of existing rooms; one screenshot per tier and rule from the same camera.

**Line.** RxRx1 and RxRx3 rooms have a median of at most 2 existing rooms within three radii (measure today's value first and report it), with no loss over 1.0 point at 15 or 100 neighbors on any tier and British Library rooms still adjacent to MONET's book and illustration rooms (at least half of British Library rooms have one within three radii).

### B4. Mid range on near-novel material

**Problem.** British Library trails the rebuild at 100 and 400 neighbors in both encoders (2.3 and 4.2 points in DINOv2; 3.0 and 8.1 in SigLIP). `1c` recovered 1.9 points at 400 in one run with one seed.

**Test.**
1. `1b` against `1c`, three seeds, on all four DINOv2 tiers, so the default is chosen on evidence. (`1d` and `1e` from B3 are scored on the same table.)
2. A fairer rebuild to compare against: Arm 2 with the top network briefly trained further on the new coarse centroids while its outputs for round-0 centroids are held fixed. Round 1 showed that a rebuild with a network that predates the new material can fall apart at range (47.3 at 2,000 on Tier 1), so the "quality reference" needs this version beside it.
3. For the best rule from step 1: where is the remaining gap? Split British Library queries by whether their true 100 nearest are all British Library or mixed with MONET, and score each group. If the gap is all in the mixed group, it is the price of not blending, and no placement rule inside surgery will remove it.

**Line.** A rule chosen on Tier 1 that brings British Library within 2.0 points of the rebuild at 100 and 400 with three seeds. If none does, step 3's split is the result, stated plainly.

### B5. The second pass, on data it was not chosen on

**Pre-registered rule, fixed now:** run a second pass (refit the new centroids on every arriving row that prefers them) if and only if the first pass leaves more than 100 rows per new fine centroid.

**Test.**
1. Three seeds of one pass and two pass on British Library, RxRx1 and RxRx3 (round 1 ran one seed).
2. At least two image datasets not used in round 1. First look for what is already on this machine and can be embedded with DINOv2 ViT-g (candidates to check: the Prelinger frames under `gsv:/data/moments`, a second British Library sample disjoint from round 1's 250K and drawn from one sub-collection only, the LEGO images under `gsv:~/code/le-gobot`). If fewer than two are usable, one public download of at most 25 GiB is allowed; record the licence. For each: both versions, three seeds, and the rule's prediction written down before the two-pass run is scored.

**Line.** On every fresh dataset the rule's choice is within 0.5 point of the better version at 15 and 100 neighbors. If it fails, report the rows-per-centroid of every dataset beside which version won, and do not propose a replacement threshold from the same data.

### B6. One real updated hunt world

**Problem.** Round 1 built room-level pages. Nobody has seen an updated world with pictures, and the tile-rebuild figure is a count of changed rooms.

**Test.** For British Library on the 19.33M map, with the settings frozen after B1 to B4: build an actual hunt world from the existing `world-monet-v1-e3dbal` family in the surgery worktree. Rebuild shells, mosaics and tiles only for touched rooms. Compare every other tile file with the original by hash.

**Report.** Files and bytes rebuilt against the total, measured; build time; share of untouched tiles that are byte-identical (if under 100%, find out what changed them); automated screenshots at the new rooms and at three untouched rooms, desktop and phone widths; the LAN link. Do the same for RxRx3 if time allows.

This step produces the world. Whether it looks right is the owner's to judge afterwards; do not wait for it.

## Order and report

A, then B5 step 1 and B4 step 1 (seeds, cheap), B1, B2, B3, the rest of B4, B5 step 2, B6. One page per experiment in `research/campaigns/local-surgery-20261123/` named `r2-<id>-learning.md`. Then `r2-report.md`:

- the six answers at the top, each with its line and whether it was met;
- one table per experiment;
- a section "What this does not show";
- the recommended recipe, written as the difference from round 1's frozen settings, with every changed setting traced to the Tier 1 result that chose it.

Write misses in the summary, not only in the tables. Do not use "works", "robust" or "validated" for a result with a missed line or one seed.

After each experiment, rerun `scripts/build-data.py` in `gsv:/data2/moonshine-articles/local-surgery` so existing charts stay current. Do not edit the article's text or figures; new charts are added after the gate.

## Limits

- **Disk:** 60 GiB new under `gsv:/data2/latent-basemap-research/local-surgery-20261123/r2/` and `gsv:/data2/hunt-lab/cluster/surgery-r2-*`, keeping 150 GiB free on `/data2` (906 GiB free when written). Nothing on `/` or `/tmp`.
- **GPU:** 8 stage-hours. One GPU job at a time through the lease with the fail-closed wait; 26 GiB cap per process; stop and report under 1 GB free while allocating.
- **CPU:** 100 core-hours. Long jobs through `systemd-run --user` with a memory limit.
- **Money:** $3, naming only (B6).
- **Network:** at most one dataset download for B5, and naming calls. Nothing uploaded or published. RxRx images stay on this machine and the LAN.
- **Time:** 14 hours from launch. At the limit, finish the experiment in hand, skip the rest, and write the report on what was done.
- **Hangs.** Round 1 lost 17 hours to a job that waited on a dead thread. Every background job gets a wall-clock timeout of three times its forecast. A job whose log has not grown for 20 minutes is killed, the cause found, and the job rerun once; a second hang is reported and that experiment skipped.
- **Code:** `gsv:~/code/latent-basemap/experiments/local_surgery_20261123/` (new files prefixed `r2_`); hunt work in the existing worktree `gsv:~/code/latent-hunt-lab-surgery`. Do not touch `~/code/latent-hunt-lab`, any served world, or `~/.agent/moonshine/basemap-recipes/`. Local commits by path after each experiment; no push.
- Round 1 outputs are read-only except the pages revised in Part A.
- Development queries only.

## Stop gate

**Stop at once and report** on: a kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; `/data2` under 150 GiB free; a limit reached.

**Do not stop** for a missed line, a failed variant or a dataset that turns out unusable. Record it and continue.

**The gate is the end of `r2-report.md`.** No 104M run, no change to a served world, no article edit, no upload. One message at the end or at a hard stop; no interim check-ins.

## Not known going in

1. Whether refitting a growing region moves most of its rows every round. If it does, "new material is unstable until it stops growing" is the finding.
2. Whether pinned rooms leave enough space for new ones, or leave overlap.
3. What "outward" should mean in a 3D map whose rim is not empty everywhere.
4. Whether the mid-range gap on British Library is a placement problem at all (B4 step 3).
5. Which fresh datasets on disk are usable for B5.
6. Whether the existing world builder can rebuild a subset of rooms without touching the rest.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-local-surgery-round2-20261124.md
Part A, then Part B in the order it gives, then r2-report.md, and stop at
its gate. It runs unattended: no interim check-ins, one message at the end
or at a hard stop.

Read first: that plan in full; the round 1 report and step pages in
latent-labs/research/campaigns/local-surgery-20261123/; the basemap log
entry of 2026-11-24 in latent-labs/logs/topics/basemap.md (the owner's
review); and the round 1 code you will extend.

Choose every new setting on Tier 1 and the growth replay only, freeze it
in frozen-settings-r2.json, then confirm on the outside tiers. The B5 rule
is fixed in the plan; do not adjust it.

Limits: 60 GiB new keeping 150 GiB free on /data2, 8 GPU-stage hours, 100
CPU-core hours, $3 naming, 14 hours wall clock, at most one dataset
download of 25 GiB, nothing uploaded. GPU through the lease with the
fail-closed wait and the 26 GiB cap, one GPU job at a time; long jobs
through systemd-run --user with MemoryMax; nothing on / or /tmp. Every
background job has a timeout of three times its forecast, and a job whose
log is silent for 20 minutes is killed and investigated. Stop and report
on any nvidia_uvm, soft lockup or general protection kernel line, or under
1 GB of GPU memory free while allocating.

Report misses in the summary of every page, not only in tables. After each
experiment rerun scripts/build-data.py in
/data2/moonshine-articles/local-surgery; do not edit that article. Commit
locally by path after each experiment; no push.
```
