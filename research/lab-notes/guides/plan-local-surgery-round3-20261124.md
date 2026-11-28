# Plan: local surgery, round 3 (fix the placement record, run the recipe whole, test what round 2 could not)

Written 2026-11-24. **Not launched. It starts when the owner says so.** For an executing agent, to run unattended and stop at one gate at the end.

Follows `plan-local-surgery-round2-20261124.md`. Round 2's report is `research/campaigns/local-surgery-20261123/r2-report.md`. The owner-side review of it is the entry "Local surgery round 2: owner-side review" in `logs/topics/basemap.md`; read it before anything else, because this plan is built on it.

## Where round 2 left things

| | State after review |
| --- | --- |
| Spring anchored to round-0 positions (`home`) | Holds. Adopt. |
| One refit after a domain finishes arriving (`final`) | Holds on one schedule and one seed. Promising. |
| British Library mid-range gap is in queries mixed with MONET | Holds on seed 0 only. |
| A real hunt world for British Library | Built; untouched tiles byte-identical. Not yet flown by the owner. |
| "Rule `1e` is the best placement" | **Not supported.** From the raw 3-seed files `1c` is equal or better (British Library 92.25 / 82.06 against 92.42 / 82.50; RxRx1 92.85 / 90.40 / 83.75 against 92.49 / 90.10 / 82.81). The report's table has wrong numbers. |
| Far-novel material moved to open space | **Not answered.** The line was already met by the old rule, and the RxRx3 screenshot under `1e` still shows the rooms inside the map. |
| Second-pass rule | **Untested.** No fresh dataset reached the threshold. On RxRx3 the second pass loses 2.8 points at 100. |
| The recommended recipe | **Never run as a whole.** Each piece was tested alone; the "settled" trigger was not tested. |

**What the owner should be able to say at the end.**
1. Which placement rule to use, on enough seeds to tell.
2. Whether the whole recipe, run together, does what its pieces did separately, including on datasets it has never seen.
3. Whether far-novel material can be put where a visitor would see it as separate, measured with something that can fail.
4. What to do when the novelty test under-supplies centroids, tested on data that triggers it.
5. Whether surgery holds up when different kinds of data arrive one after another.
6. What a 104M update would cost, as a forecast.

## Two working rules for this round

**Tables come from files.** Round 2's report had hand-carried numbers that did not match its own outputs. Write `r3_tables.py` that builds every table in every round 3 page from the JSON summaries. No number goes into a page by hand. Each page ends with the command that regenerates its tables.

**Check a line can fail before using it.** Before any variant runs, measure each pass line's quantity on the existing baselines. If a baseline already meets the line, the line says nothing: report that and use the fallback named in the step.

Carried over from round 2: choose settings on Tier 1 and the growth replay only, freeze them in `frozen-settings-r3.json` with a hash, then confirm elsewhere. A difference counts only if it is larger than the seed spread. Misses go in the summary of every page. Do not write "works", "robust", "validated" or "best" for anything with a missed line or a difference inside the spread.

## Part A. Fix the round 2 record (no new compute)

Mark each change "Revised 2026-11-24 (round 3)".

1. Regenerate the B3 and B4 tables from `r2/b3_placement/*.json` and `r2/b4b5_seeds/*.json` with `r3_tables.py`. Find out how the report's RxRx1 rows for `1c` and `1d`, the swapped British Library rows, and the room-distance columns came to differ from the files, and write down the cause.
2. Replace "`1e` is the best overall placement rule" and "`1e` beats `1b` on every external tier" with what the regenerated table supports.
3. In the B3 answer, state that the room-count line was already met by `1b` and so decided nothing, and that the screenshots show RxRx3 inside the map under every rule.
4. In the B5 answer, replace "MET on all 3 fresh datasets" with: the rule chose one pass on all three and one pass was fine; the second-pass branch was not exercised.
5. Withdraw the recommended-recipe diff from the report and point to this plan. Keep `home` marked as adopted.
6. Note in the B4 page that the query split is seed 0 only (C5 repeats it).

## Part C. Experiments

### C1. Placement, decided properly

Five seeds each of `1b`, `1c` and `1e` (round 2's frozen `1e` settings) on Tier 1, British Library, RxRx1 and RxRx3, the same five seeds for every rule so differences are paired.

**Decision rule, fixed now.** `1c` is the default because it is simpler and needs no tuned gate. `1e` replaces it only if it beats `1c` by more than the paired seed spread at 100 or 400 neighbors on at least two of the four tiers and loses on none. `1b` is retired if both others beat it on at least two tiers.

Report the paired differences with their range, not only the means.

### C2. Where does far-novel material sit, and can it be moved out?

**Measures (replace round 2's room count).** For each new room:
- *Radial rank:* the percentile of its centre's distance from the map's centre of mass among all rooms. 50 is the middle of the pack; 95 is the rim.
- *Open sky:* from the room's centre, the share of 256 evenly spread directions along which a ray reaches the edge of the map without passing through any existing room's sphere.

First measure both for `1b`, `1c` and `1e` on all four tiers, and for the existing rooms themselves as the reference. The RxRx3 clump should score low on both; if it does not, the measures are wrong: stop this step, say so, and fall back to reporting the three fixed-camera screenshots only.

**New rule `1r` (rim).** Start from the C1 winner. A new region counts as *unrelated* if its isolation (cosine distance to its nearest existing coarse centroids over the usual spacing there) is above a gate. Set the gate without looking at any arriving dataset: the 99th percentile of the same isolation score computed for the map's own coarse centroids, each against the rest. An unrelated region is moved outward along the line from the map's centre of mass through its starting point, to two room radii beyond the last existing room on that line. Related regions are left where the C1 winner put them.

**Report.** Both measures, scores at 15, 100, 400, 2,000 and 10,000 (moving material far away may change the large sizes either way), how many regions each tier had moved, displacement of existing rooms, and screenshots from three fixed cameras per tier and rule.

**Line.** RxRx1 and RxRx3 new rooms reach a median radial rank of at least 90 and median open sky of at least 0.5; no British Library or Tier 1 region is moved (their isolation should fall under the gate; report the count); no loss over 1.0 point at 15 or 100 on any tier.

Whether microscopy at the rim is what the owner wants is theirs to decide from the screenshots and the C7 world. This step makes the option available and prices it.

### C3. When the novelty test under-supplies centroids

Round 2 could not test this because nothing fresh triggered it. Two changes make it testable.

**A development case that triggers.** On Tier 1, raise the novelty threshold to 1.50. Round 1 showed this keeps about 65% of the withheld rows, so the first pass leaves too many rows per new centroid. Use this case, and only this case, to choose between:

| Variant | What happens after the first pass |
| --- | --- |
| one pass | nothing |
| two pass (round 2's) | refit coarse and fine new centroids on every arriving row that prefers them |
| fine only | keep the coarse anchors and their positions; refit only the fine centroids, at one per 64 rows |
| top up | keep everything from pass one; add fine centroids inside the overfull new cells by splitting them, as overloaded old cells are split |

Also find out why the second pass cost RxRx3 2.8 points at 100: compare the coarse anchors and their positions before and after the refit. If the loss comes from the coarse layer moving, `fine only` or `top up` should avoid it.

**Trigger, fixed now:** apply the chosen variant when the first pass leaves more than 100 rows per new fine centroid. Freeze the variant from the Tier 1 development case.

**Confirm** on RxRx1 and RxRx3 (five seeds, both trigger) and on the holdout datasets of C6 that trigger.

**Line.** Where the trigger fires, the chosen variant is no worse than one pass by more than 0.5 point at 15, 100 or 400, and better at 15. If no variant meets that on RxRx3, the recommendation is one pass with the shortfall stated.

### C4. The whole recipe, together

The recipe: the C1 winner for placement (plus `1r` only if C2 met its line), spring anchored to round 0, the C3 variant with its trigger, and consolidation of a new region once it has finished arriving.

"Finished arriving" has to be decided without knowing the future, so test the trigger round 2 named and never ran:

| Consolidation | Refit a new-origin region when |
| --- | --- |
| none | never |
| final | once after the last round (needs hindsight; the reference) |
| settled-1 | it received no rows in the latest round |
| settled-2 | it received no rows in the latest two rounds |

Run the 8-round and the 24-round replay with the full recipe under each, three seeds, and two more arrival schedules besides round 2's (one where every domain trickles in over all rounds, so nothing ever settles; one where each domain arrives whole in a single round).

**Report.** Per round: scores by group, rows of new-origin regions moved and how far, existing-room displacement, five-nearest kept. At the end: against one shot and against `final`.

**Line.** With a settled trigger, at the last round new rows are within 2.0 points of one shot at 100 and 400 on round 2's schedule, existing rooms have moved under 1.0 radius (95th percentile), and every round-0 row is unmoved. For the trickle schedule, report what happens; no line, since nothing settles.

### C5. The British Library gap, on three seeds, and one attempt at it

1. Repeat round 2's split of British Library queries (true top-100 all British Library, lightly mixed, heavily mixed) on three seeds with the C1 winner.
2. For the heavily mixed queries, look at how each row was placed: how many of its 15 placement centroids are old and how many new, and how far apart those two groups sit on the map. If mixed rows are being placed between two distant groups, that is a concrete cause.
3. One variant, only if step 2 shows that cause: for each arriving row, place it using only the side (old or new centroids) that holds the majority of its 15 nearest, so no row is stretched between the two. Score all three query groups.

**Line.** None for closing the gap; this is a diagnosis. The variant is kept only if it improves the heavily mixed group at 100 and 400 by more than the spread without costing the other two groups more than 0.5.

### C6. Datasets the recipe has never seen, and arrivals in sequence

**Holdouts.** Up to three public image datasets unlike web photos and unlike round 1's, at most 25 GiB each and 60 GiB together. Suggested kinds: histopathology patches, satellite tiles, chest X-rays or astronomy. Check licence and size before downloading and record both. Each should have at least 50,000 images and a label. Embed with DINOv2 ViT-g and the frozen PCA as before. These are touched once, with the recipe frozen after C1 to C4; nothing may be tuned on them.

**Each alone** onto the 19.33M map: frozen append, the full recipe, and the anchored rebuild with the fine-tuned top network from round 2. Report the standard scores and stability, the two C2 measures, and whether the C3 trigger fired.

**In sequence.** Onto one 19.33M map, with the full recipe after each: British Library, RxRx1, the first holdout, RxRx3, the Prelinger frames, the remaining holdouts. Then the same datasets in reverse order. Report after each arrival: scores for every dataset already on the map (does a later arrival hurt an earlier one?), where each new region sits relative to earlier new regions, existing-room displacement, and whether the two orders end with the same regions beside the same neighbors.

**Line.** On each holdout alone, new rows within 2.0 points of the rebuild at 15 (the mid-range line is reported, with the C5 split to explain a miss); existing rows within 0.5 of before; every existing row unmoved. In sequence, no earlier arrival loses more than 1.0 point at 15 or 100 after later ones.

### C7. A world to fly

Build one real hunt world from the end state of the first C6 sequence, the way round 2's B6 did (touched rooms only, every other tile compared by hash). Report files and bytes rebuilt after each arrival, cumulatively, including the shared sidecar files round 2 found are rewritten whole. Automated screenshots at each new region and at three untouched rooms, desktop and phone. LAN link in the report. Do not wait for the owner to fly it.

### C8. Forecast for 104M (paper only)

No 104M run. From the measured timings and sizes of rounds 1 to 3, write a forecast for adding British Library (250K) and for adding 34M familiar rows to the 103.6M map: memory, GPU and CPU time per step, the size of the appended centroid table, tiles and bytes to rebuild. For each figure give the measurement it is scaled from and name the steps whose scaling is a guess. List what would have to be checked first on a 104M run.

## Order and report

A, C1, C2, C3, C4, C5, the downloads and embedding for C6 (these can run on the GPU while CPU steps of C4 and C5 run, one GPU job at a time), C6, C7, C8. One page per step, `r3-<id>-learning.md`, then `r3-report.md`:

- the six answers at the top, each with its line, whether it was met, and whether the line could fail on the baseline;
- the recipe as a diff from round 1's frozen settings, each line traced to the Tier 1 or replay result that chose it and to the holdout result that confirmed or contradicted it;
- "What this does not show";
- limits used.

After each step rerun `scripts/build-data.py` in `gsv:/data2/moonshine-articles/local-surgery`. Do not edit the article.

## Limits

- **Disk:** 90 GiB new (60 of it for holdout downloads and their embeddings) under `gsv:/data2/latent-basemap-research/local-surgery-20261123/r3/` and `gsv:/data2/hunt-lab/cluster/surgery-r3-*`, keeping 150 GiB free on `/data2` (896 GiB free when written). Delete raw downloads once thumbnails and embeddings are verified. Nothing on `/` or `/tmp`.
- **GPU:** 10 stage-hours (about 3 of them embedding holdouts). One GPU job at a time through the lease with the fail-closed wait; 26 GiB cap per process; stop and report under 1 GB free while allocating.
- **CPU:** 120 core-hours. Long jobs through `systemd-run --user` with a memory limit.
- **Money:** $3, naming only.
- **Network:** the holdout downloads and naming calls. Nothing uploaded or published. Images under non-commercial licences stay on this machine and the LAN.
- **Time:** 16 hours from launch. At the limit, finish the step in hand, skip the rest, write the report.
- **Hangs:** every background job gets a timeout of three times its forecast; a job whose log is silent for 20 minutes is killed, diagnosed and rerun once.
- **Code:** `gsv:~/code/latent-basemap/experiments/local_surgery_20261123/` (new files prefixed `r3_`); hunt work in `gsv:~/code/latent-hunt-lab-surgery`. Do not touch `~/code/latent-hunt-lab`, any served world, the 104M world's files, or `~/.agent/moonshine/basemap-recipes/`. Local commits by path after each step; no push.
- Development queries only. Rounds 1 and 2 outputs are read-only except the pages revised in Part A.

## Stop gate

**Stop at once and report** on: a kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; `/data2` under 150 GiB free; a limit reached.

**Do not stop** for a missed line, a failed variant, a measure that turns out uninformative, or a holdout that cannot be used. Record it and continue.

**The gate is the end of `r3-report.md`.** One message at the end or at a hard stop; no interim check-ins.

## Not known going in

1. Whether five paired seeds separate `1c` from `1e` at all. "No difference; use the simpler one" is an acceptable result.
2. Whether "the rim" exists in a useful sense on a 3D map, and whether placing material there hurts the large neighborhood sizes.
3. Whether the Tier 1 development case for C3 behaves like the real under-supplied case (RxRx1), since it is made by turning a threshold.
4. Whether any settled trigger works when domains trickle in for ever.
5. Which holdout datasets are obtainable within the size limit, and whether DINOv2 separates their labels at all.
6. Whether arrival order matters.

## Not in this plan

- Any run on the 104M map (C8 is a forecast).
- Splitting the hunt viewer's shared sidecar files so they need not be rewritten whole; C7 measures the cost, and the change belongs to hunt-lab.
- A second encoder. SigLIP was not rerun in round 2 and is not rerun here.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-local-surgery-round3-20261124.md
Part A, then C1 to C8 in the order it gives, then r3-report.md, and stop at
its gate. It runs unattended: no interim check-ins, one message at the end
or at a hard stop.

Read first: the entry "Local surgery round 2: owner-side review" in
latent-labs/logs/topics/basemap.md; that plan in full; r2-report.md and the
r2 step pages in latent-labs/research/campaigns/local-surgery-20261123/.

Two rules above all. Every table is generated from the JSON summaries by
r3_tables.py; no number is typed into a page. Before using a pass line,
measure it on the existing baselines and say whether it could fail.

Choose settings on Tier 1 and the growth replay only, freeze them in
frozen-settings-r3.json, then confirm. The holdout datasets are touched
once, after the freeze. The decision rules in C1 and C3 are fixed in the
plan; do not adjust them.

Limits: 90 GiB new keeping 150 GiB free on /data2, 10 GPU-stage hours, 120
CPU-core hours, $3 naming, 16 hours wall clock, holdout downloads of at
most 25 GiB each and 60 GiB together, nothing uploaded. GPU through the
lease with the fail-closed wait and the 26 GiB cap, one GPU job at a time;
long jobs through systemd-run --user with MemoryMax; nothing on / or /tmp.
Every background job has a timeout of three times its forecast, and a job
whose log is silent for 20 minutes is killed and investigated. Stop and
report on any nvidia_uvm, soft lockup or general protection kernel line,
or under 1 GB of GPU memory free while allocating.

After each step rerun scripts/build-data.py in
/data2/moonshine-articles/local-surgery; do not edit that article. Commit
locally by path after each step; no push.
```
