# Task: balanced leaves and room sizes for new rooms in surgery worlds

Written 2026-11-26. **Not launched. It starts when the owner says so.** A short task for an executing agent: a builder fix, one small change to the room cut, one rebuilt world, one page. No new experiments on the map.

Follows `plan-local-surgery-round4-20261125.md`. The settled recipe is `gsv:/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-final.json`.

## What the owner saw

In the round 4 world (`surgery-r4-seq-e3dbal-flat`), the new room "Heraldic Civic Seals" (id 1805, 43,347 images) has one leaf holding 24,693 of them.

## What was found (measured on that world, 2026-11-26)

**Cause.** Existing rooms get their leaves from the standard interior builder, `pipeline/cluster/interior.py`: a short layout of that room's own images, a blend toward equal mass, and a grid size chosen so the mean leaf is at most 74 images. New rooms are built by the surgery world builder (`pipeline/cluster/r4_d4_seq_hunt_world.py`, and the round 2 and 3 builders before it), which takes each image's position on the big map, scales the room's 1st-to-99th-percentile box to a cube, and cuts a fixed 8×8×8 grid. Map positions are clumped around centroids by design, so most of a room lands in a few cells. In room 1805, 52% of images sit within one sixteenth of the cube's width of the median on every axis, and 26 of its 63 leaves hold ten images or fewer.

**Extent.**

| | Existing rooms (1,805) | New rooms (93) |
| --- | --- | --- |
| Largest leaf as a share of its room, median | 11% | 26% |
| Same, 95th percentile | 25% | 70% |
| Largest leaf anywhere | 3,737 | 24,693 |

14 new rooms have one leaf with over half their images; 49 have one with over a quarter; 17 have a leaf over 5,000 images.

**It is fixable without touching the map.** Applying only a per-axis rank transform to the stored positions, grid unchanged, takes room 1805's largest leaf from 24,693 to 2,696 and the median largest-leaf share across new rooms from 26% to 7%.

**Room sizes, a smaller and separate issue.** New rooms over 20,000 images: 12%, against 9% of existing rooms, with similar maxima (45,758 and 43,591). But 16 new rooms have under 2,000 images, down to 156 and 194, and no existing room does. The new-room cut (`cut_rooms_kmeans` in `surgery_core.py`, mass-weighted k-means) has no size balancing; the base world's cut merges dwarfs and splits giants (`pipeline/cluster/balance.py`).

## What to do

### 1. New rooms go through the standard interior builder

Make the surgery world builder produce each new or split room's interior the way existing rooms get theirs: the room-level layout from the room's own vectors, the same equal-mass blend the base world `world-monet-v1-e3dbal-flat` was built with (read the value from that world's build record; do not guess it), and the grid size chosen by the 74-image target. Prefer calling `interior.py`'s functions over copying them. The vectors for arriving datasets are their frozen-PCA files under `…/s0/` and `…/r3/holdouts/`.

Keep unchanged: every existing room's files, the room list order, the names, and where each room sits on the map. Only files of new and split rooms may differ from the round 4 world.

If the room-level layout is too slow or cannot run for some room, fall back to the rank-transform blend on map positions with the grid chosen by the same target, and list which rooms used the fallback.

### 2. Balance the new-room cut

After the k-means cut of an arriving dataset's new centroids, apply the base world's balancing with its own thresholds: merge a room below the dwarf threshold into its nearest new room of the same arrival on the map, and split a room above the giant threshold. Rooms are only merged or split within the same arriving dataset, never with existing rooms. Read the thresholds from `balance.py` and the base world's build record, and state them in the page.

This changes which centroids belong to which new room, so it changes room centres and spacing for new rooms. Existing rows must still not move, and existing rooms must stay where the spring holds them. Add the balancing as a named setting to a new settings file produced by code from `frozen-settings-final.json` (as round 4 did), with the diff printed.

### 3. Rebuild and compare

Rebuild the seven-dataset forward world as `surgery-r5-seq-e3dbal-flat`, leaving the round 4 world in place.

Report, generated from the two worlds' files by a script:

- the table above for the round 4 world and the new one, plus: leaves per room (median), leaves with ten images or fewer, rooms with a leaf over half, over a quarter, and over 5,000 images;
- room sizes before and after: count under 2,000, over 20,000, minimum, median, maximum, per arriving dataset;
- the standard scores for the seven-dataset sequence before and after the balancing change (new rows at 15, 100 and 400 per dataset, existing rows, share of existing rows unmoved, existing-room displacement). Interiors do not affect these; the room cut should barely affect them. If any new-row score moves by more than 0.3 or any existing row moves, stop and report it;
- untouched tiles byte-identical (expect 1,815 of 1,815), and which shared files changed;
- room 1805 (or whatever it becomes) before and after: image count, leaves, largest leaf;
- build time for the new interiors against the old shortcut;
- automated screenshots inside the same rooms as round 4's set, desktop and phone, plus inside the former room 1805, the histopathology room that had 9 leaves, and the largest galaxy room.

### Lines

Check each on the round 4 world first and say that it fails there (it should).

- No new room has a leaf with more than 25% of its images, unless the room has fewer than 300 images.
- The largest leaf in any new room is at most 4,000 images (the existing rooms' largest is 3,737).
- The median largest-leaf share of new rooms is at most the existing rooms' 11%.
- No new room has fewer than the base world's dwarf threshold, except where an arriving dataset has too few images to make one room.

## Limits

- **Disk:** 10 GiB new under `gsv:/data2/hunt-lab/cluster/surgery-r5-*` and `gsv:/data2/latent-basemap-research/local-surgery-20261123/r5/`, keeping 150 GiB free on `/data2`. Nothing on `/` or `/tmp`.
- **GPU:** 1 stage-hour, through the lease with the fail-closed wait and the 26 GiB cap; one GPU job at a time. The interiors are CPU work.
- **CPU:** 30 core-hours. Long jobs through `systemd-run --user` with a memory limit; every job with a timeout of three times its forecast; a job silent for 20 minutes is killed and investigated.
- **Money:** $1, naming only, for rooms whose membership changed. Images under non-commercial licences are named from metadata and not sent anywhere.
- **Time:** 4 hours.
- **Code:** hunt work in `gsv:~/code/latent-hunt-lab-surgery`; room-cut change in `gsv:~/code/latent-basemap/experiments/local_surgery_20261123/` (new files prefixed `r5_`). Do not touch `~/code/latent-hunt-lab`, any served world, earlier surgery worlds, or either moonshine article. Tables from files by script; settings files by code; every run logs the settings it used. Local commits by path; no push.
- Stop and report on any `nvidia_uvm`, `soft lockup` or `general protection` kernel line.

## Deliverables

- `research/campaigns/local-surgery-20261123/r5-interiors-learning.md` with the tables, the lines, and what was not done.
- The LAN link to the rebuilt world.
- A dated entry in `logs/topics/basemap.md`.

Stop there. One message at the end.

## Prompt for the executing agent

```text
Run the task at
/home/enjalot/code/latent-labs/guides/plan-local-surgery-interiors-20261126.md
and stop when its page is written. One message at the end; no check-ins.

Read first: that file in full; pipeline/cluster/interior.py,
pipeline/cluster/balance.py and pipeline/cluster/r4_d4_seq_hunt_world.py in
~/code/latent-hunt-lab-surgery; r4-d4-learning.md in
latent-labs/research/campaigns/local-surgery-20261123/.

This is a builder fix and one room-cut change, not an experiment on the
map. Existing rows must not move and existing rooms' files must stay
byte-identical. Reuse the standard interior builder; do not copy it.

Limits: 10 GiB, 1 GPU-stage hour, 30 CPU-core hours, $1 naming, 4 hours.
GPU through the lease with the fail-closed wait and the 26 GiB cap; long
jobs through systemd-run --user with MemoryMax and a timeout; nothing on /
or /tmp. Tables are generated from files; settings files are built by code
from frozen-settings-final.json. Commit locally by path; no push.
```
