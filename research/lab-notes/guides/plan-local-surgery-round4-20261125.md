# Plan: local surgery, round 4 (rerun at the intended threshold, replace the novelty gate, confirm one-sided placement)

Written 2026-11-25. **Not launched. It starts when the owner says so.** For an executing agent, to run unattended and stop at one gate at the end. Short on purpose: three experiments and a closing recipe.

Follows `plan-local-surgery-round3-20261124.md`. Read the entry "Local surgery round 3: owner-side review" in `logs/topics/basemap.md` first.

## Why

Round 3 settled placement (`1c`), the spring (anchored to round 0), and what to do when new centroids are under-supplied (`top_up`). Three things are left.

1. **A protocol error.** `frozen-settings-r3.json` carried a novelty threshold of 1.35 and an overload factor of 2.5. Every step before it used 1.15 and 2.0, and nobody chose the new values. The holdouts, both arrival sequences and the seven-dataset world all ran at 1.35, so they did not test the intended recipe.
2. **The novelty gate under-flags the most unfamiliar material.** The score divides a row's distance by the local centroid spacing, and far-novel rows land in sparse cells where that spacing is large. At 1.35 on the bare map it flagged 6% of RxRx1, 4% of chest X-rays and 6% of histopathology. At 1.15 in round 1 it flagged 36% of RxRx1. This is a design weakness, not only a threshold.
3. **One-sided placement** (`majority_side`) lifted British Library's heavily mixed queries by 3.5 and 7.3 points at 100 and 400 neighbors. It was found on British Library, so it is unconfirmed.

**What the owner should be able to say at the end.**
1. What the holdouts and sequences score with the intended settings.
2. Whether a gate-free novelty step removes the under-flagging and the order effects.
3. Whether one-sided placement is a general improvement or a British Library fix.
4. The recipe, one file, every value traced.

## Rules carried over, and one new one

- Every table is generated from result files by a script (`r4_tables.py`); no number is typed into a page.
- Before using a pass line, measure it on the baselines and say whether it could fail.
- Settings are chosen on Tier 1 and the growth replay only, then frozen, then confirmed.
- Misses go in the summary. No "works", "robust", "validated" or "best" for a missed line or a difference inside the seed spread.
- **New: settings are read, not retyped.** Find out how 1.35 and 2.5 got into `frozen-settings-r3.json` and write the cause down. From now on a frozen file is produced by code that copies the previous frozen file and applies a named list of changes; the page that introduces it prints the diff. Every run logs the hash of the settings file it loaded and the values of every setting it used, and `r4_tables.py` refuses to build a table from runs whose logged values differ from the frozen file.

## D0. Settings file (no compute)

Write `frozen-settings-r4a.json` from round 1's `frozen-settings.json` with exactly these changes: placement `1c`; spring anchor round 0; `top_up` when a first pass leaves over 100 rows per new fine centroid; rim rule off; consolidation by operator only. Novelty threshold 1.15 and overload factor 2.0, unchanged from round 1. Print the diff in the page.

## D1. Rerun what ran at the wrong threshold

State at the top of the page that this is a rerun after a protocol error and that the holdouts have now been seen once at 1.35. Nothing is tuned between the two runs; the settings are the ones every earlier step used.

With `frozen-settings-r4a.json`, three seeds:
- each holdout alone onto the 19.33M map (histopathology, galaxies, chest X-rays): frozen append, the recipe, and the fine-tuned rebuild;
- the seven-dataset sequence in both orders.

Report beside round 3's numbers: flag rate, rows per new centroid, whether `top_up` fired, scores at 15, 100 and 400, share of rows left on existing centroids, and for the sequences the worst loss of an earlier arrival and the spread of each dataset's score across the two orders.

**Lines (round 3's, unchanged).** Alone: new rows within 2.0 points of the rebuild at 15; existing rows within 0.5; every existing row unmoved. Sequence: no earlier arrival loses more than 1.0 at 15 or 100. Added: each dataset's score at 15 differs by at most 2.0 between the two orders (round 3 saw 12 on RxRx1; check this line can fail using round 3's run).

## D2. A novelty step with no gate

**Idea.** The gate was only ever a way to find rows worth fitting centroids to. The filter after it already asks the question that matters: does a candidate centroid hold at least 30 rows and fit them better than the existing centroids do? Ask that of the whole arriving batch.

**Method `fit-all`.** Fit candidate centroids on all arriving rows (one per 64 rows, coarse anchors as before). Keep a candidate if it holds at least 30 rows and beats those rows' nearest existing centroid on mean cosine by a margin. Rows whose best centroid is an existing one are appended as familiar rows and counted for overload splits as now. No ratio, no threshold on the ratio.

**One knob: the margin.** Choose it on Tier 1 only, where the truth is known: the smallest margin at which under 5% of familiar rows end on new centroids. Report the whole curve (margin against familiar rows taken and withheld rows kept). Freeze it in `frozen-settings-r4b.json` (r4a plus this change).

Also on Tier 1, check the cases the gate was needed for: the three doubled domains must still be handled as splits of existing cells, not as new rooms; and a batch that is all familiar (draw 500K rows from existing domains) must produce no new rooms.

**Confirm**, three seeds, against D1's gated runs: British Library, RxRx1, RxRx3, the three holdouts alone, and both sequences.

**Report.** Share of each dataset's rows on new centroids; rows per new centroid and whether `top_up` still fires; scores; new rooms created; familiar-row leakage on Tier 1 and on the all-familiar batch; time (fitting on a whole batch costs more than fitting on the flagged part; say how much, and scale it to a 34M familiar batch).

**Lines.**
- Tier 1: under 5% of familiar rows on new centroids, at least 90% of withheld rows on new centroids, new-row scores within 0.5 of the gated run at 15, 100 and 400. All-familiar batch: zero new rooms.
- Far-novel datasets alone (RxRx1, RxRx3, three holdouts): at least 90% of rows on new centroids, and within 2.0 of the rebuild at 15.
- Sequences: each dataset's score at 15 differs by at most 2.0 between orders.

If `fit-all` meets the lines it replaces the gate. If it meets them except for cost on large familiar batches, the recommendation is to use it for batches under a stated size and say so. If it fails on Tier 1, keep the gate with `top_up` and report what failed.

## D3. One-sided placement, beyond British Library

**Method.** As round 3's C5: an arriving row is placed using only the old centroids or only the new centroids among its 15 nearest, whichever side holds the majority.

Run with and without it, three paired seeds, under the settings that came out of D2 (or r4a if `fit-all` was not adopted): Tier 1 one shot, the 8-round replay, British Library, RxRx1, RxRx3, and the three holdouts alone. On each, split queries as C5 did by how many of their true 100 nearest are existing rows (none, 1 to 20, over 20) and report each group.

**Decision rule, fixed now.** Adopt it if, across the eight settings, it loses more than 0.5 point at 15, 100 or 400 on none, and gains more than the paired spread at 100 or 400 on at least two besides British Library. Otherwise it stays an option for near-novel material and the report says where it helps.

## D4. Close out

- `frozen-settings-final.json`, produced by code from round 1's file, with the diff printed and each changed value traced to the run that chose it and the runs that confirmed it.
- One end-to-end run of that file to prove it is what ran: the seven-dataset forward sequence, with the logged settings checked against the file.
- Rebuild the hunt world from that end state (as round 3's C7) so the world the owner flies matches the recipe. Keep round 3's world for comparison. Report tiles byte-identical and bytes written.
- `r4-report.md`: the four answers with their lines; the final recipe; a one-page "state of local surgery" that lists what is settled, what is an operator decision (rim placement, consolidation), and what is still open (second encoder, the 104M map, viewer sidecars and the 8,192 px atlas, repeated updates beyond 24 rounds).

## Limits

- **Disk:** 30 GiB new under `gsv:/data2/latent-basemap-research/local-surgery-20261123/r4/` and `gsv:/data2/hunt-lab/cluster/surgery-r4-*`, keeping 150 GiB free on `/data2` (872 GiB free when written). Nothing on `/` or `/tmp`.
- **GPU:** 6 stage-hours. One GPU job at a time through the lease with the fail-closed wait; 26 GiB cap per process; stop and report under 1 GB free while allocating.
- **CPU:** 80 core-hours. Long jobs through `systemd-run --user` with a memory limit.
- **Money:** $2, naming only. Images under non-commercial licences are not sent anywhere.
- **Network:** naming calls only. No downloads; the holdout embeddings are on disk.
- **Time:** 10 hours from launch. At the limit, finish the step in hand, skip the rest, write the report.
- **Hangs:** every background job gets a timeout of three times its forecast; a job whose log is silent for 20 minutes is killed, diagnosed and rerun once.
- **Code:** `gsv:~/code/latent-basemap/experiments/local_surgery_20261123/` (new files prefixed `r4_`); hunt work in `gsv:~/code/latent-hunt-lab-surgery`. Do not touch `~/code/latent-hunt-lab`, any served world, the 104M world's files, or either moonshine article. After each step rerun `scripts/build-data.py` in `gsv:/data2/moonshine-articles/local-surgery`. Local commits by path after each step; no push.
- Development queries only. Earlier rounds' outputs are read-only.

## Stop gate

**Stop at once and report** on: a kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; `/data2` under 150 GiB free; a limit reached; or a run whose logged settings differ from the frozen file it claims (fix the cause before continuing, and say what it was).

**Do not stop** for a missed line or a failed variant. Record it and continue.

**The gate is the end of `r4-report.md`.** One message at the end or at a hard stop; no interim check-ins.

## Not known going in

1. How much of round 3's histopathology miss and order effect survives at 1.15.
2. Whether a single margin separates familiar from new on Tier 1 as cleanly as the gate plus filter did.
3. What `fit-all` costs on a batch that is mostly familiar, where nearly all the fitted candidates are thrown away.
4. Whether one-sided placement hurts material that should sit between old and new.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-local-surgery-round4-20261125.md
D0 to D4 in order, then r4-report.md, and stop at its gate. It runs
unattended: no interim check-ins, one message at the end or at a hard stop.

Read first: the entry "Local surgery round 3: owner-side review" in
latent-labs/logs/topics/basemap.md; that plan in full; r3-report.md and
the r3 step pages in
latent-labs/research/campaigns/local-surgery-20261123/.

Three rules above all. Tables are generated from result files by
r4_tables.py. Frozen settings files are produced by code from the previous
file with a printed diff, every run logs the settings it actually used,
and a mismatch is a hard stop. Before using a pass line, measure it on the
baselines and say whether it could fail.

D1 is a rerun after a protocol error; say so at the top of its page.
Settings are chosen on Tier 1 and the growth replay only. The decision
rules in D2 and D3 are fixed in the plan.

Limits: 30 GiB new keeping 150 GiB free on /data2, 6 GPU-stage hours, 80
CPU-core hours, $2 naming, 10 hours wall clock, no downloads, nothing
uploaded. GPU through the lease with the fail-closed wait and the 26 GiB
cap, one GPU job at a time; long jobs through systemd-run --user with
MemoryMax; nothing on / or /tmp. Every background job has a timeout of
three times its forecast, and a job whose log is silent for 20 minutes is
killed and investigated. Stop and report on any nvidia_uvm, soft lockup or
general protection kernel line, or under 1 GB of GPU memory free while
allocating.

Commit locally by path after each step; no push.
```
