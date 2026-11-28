# Plan: Plato campaign, round 4 (at what level can two encoders share a layout; and text on the image map, stressed)

Written 2026-11-26 by the managing session, under the owner's instruction to review each round and run the next. **Approved for execution under that instruction.** For an executing agent, unattended, one gate at the end. This is the last experimental round of the 24-hour mandate; its report also carries the synthesis of all four.

Follows `plan-plato-round3-20261126.md`. Read `r3-report.md` and its step pages first, then the reports of rounds 1 and 2.

## What round 3 established

Checked by the managing session: the transfer arm's code was read line by line (centroid means use reference rows only; queries are placed with the new encoder's vectors and never enter a mean; the room-kept measure compares positions in the old map's own frame), and round 3's "old map, no change" row reproduces round 1's number for the same quantity (18.76).

| Finding | Numbers |
| --- | --- |
| **For text encoders, an encoder can be replaced and the layout kept, with no training.** Keep each fine centroid's members and position, recompute its vector as the mean of its members in the new encoder, place rows by the map's rule. | Qwen3 on the Jina map: 0.99 of a native Qwen3 map at 15 and 100 neighbors, 92% of rows stay in their room (150 rooms), median row does not move. Nomic: 1.00 / 0.98, 89%. The untouched old map serves the new encoder at 0.89. |
| Refitting the centroids afterwards buys nothing and costs stability | rooms kept fall to 0.70 to 0.76 |
| For vision pairs it fails, in two ways | CLIP on the SigLIP 2 map: quality 0.91 / 0.92 but 75% of rows keep their room. SigLIP 2 or CLIP on DINOv2's map: rows stay (0.83 to 0.88) but quality at 100 is 0.62. |
| A native map aligned afterwards keeps quality and loses the layout | 6 to 11% of rows keep their room |
| A held-out caption lands near its image on the frozen 19.3M image map, short of the line | right room or its five nearest: 76% at 150 rooms (line 80), 55% at 2,049 (line 50). Ridge 70 / 42. Placing directly is 2 to 3 points behind retrieving from all 19.3M rows. SigLIP 2 retrieval, on 100K images: 78 / 59. |
| Short text needs a translator trained for it | 5 words: 52% untrained for it, 60% trained (line 60); 3 words 50% |
| Room names written by a language model land in the right area 70% of the time at 150 rooms | own room (0.055% of the map): 40 to 42% |
| More caption pairs help slowly | 25K to 200K pairs: 74 to 77% |
| Appending through a translator is not an upgrade path | Qwen3→Jina narrowly misses (0.82 / 0.84 against 0.85); vision pairs far off |
| A translator trained to convergence gains about a point | +0.9 at 400 |

Two questions are left that the data on disk can answer. The transfer result works at the finest level for text and fails at the finest level for vision, and round 2 showed that even DINOv2 and CLIP can share a partition at 150 rooms; so there should be a level between "rooms" and "fine centroids" where a vision pair can share a layout, and the new encoder is free below it. And the text-on-image result has only been tested with machine captions from the training pool.

## What round 4 asks

1. For each encoder pair, what is the finest level of the old map that can be kept when the encoder changes?
2. Does text that was not written by the captioning model land on the image map?
3. Is a short list of destinations (the top three rooms) reliable enough for navigation where a single guess is not?
4. Across all four rounds, what would we build?

## Rules (carried forward; all apply)

Tables from result JSON by script. A frozen settings file built by code from round 3's, diff printed, asserted by every script. Controls shown to fail each rule before use. No silent fallbacks. Misses lead; no "works", "robust", "validated" or "best" for a missed rule or a difference inside the interval or seed spread. Three seeds for anything trained or randomly initialised; the worst seed must clear a line. Earlier rounds' folders are read-only; reuse their code, caches, manifests, translators and maps.

## L1. The level at which a layout can be shared (decision test)

**Idea.** Round 3's `transfer` kept everything down to the fine centroids. Keep less.

**Arms, for new encoder B on frozen map A (A's map has coarse and fine centroid levels, and rooms cut over the fine centroids):**
- `keep-fine`: round 3's `transfer`, rerun for reference.
- `keep-coarse`: keep A's *coarse* centroids' membership and 3D positions; recompute their vectors as member means in B. Below them, fit B's own fine centroids (e-means in B's space, the same count as A's fine level, three seeds) and place them among the transferred coarse centroids by the map's chain rule; then place rows.
- `keep-rooms`: keep only A's room membership at about 150 rooms and each room's centre. Inside each room, lay out B's rows from B's own geometry: fit B's coarse and fine centroids on that room's rows (counts in proportion to the room's share), position them with the map's own recipe for a top level run on that room's coarse centroids (the same UMAP settings round 1 used for a native map), scaled and centred to the room's extent on A's map; then chain and place rows.
- `native-aligned` and `native` from round 3, for the two ends.
- Control: each `keep-*` arm with its kept membership shuffled across rows.

**Pairs.** All five from round 3: Qwen3 and Nomic on the Jina map; CLIP on the SigLIP 2 map; SigLIP 2 and CLIP on DINOv2's M1 restricted to the 2M set.

**Scores.** Round 3's exactly: map score at 15, 100, 400 on B's truth as a share of the best native seed; share of rows keeping their room at about 150 and about 2,000 rooms; median and 90th-percentile row displacement in room radii; five-nearest rooms kept; A-truth scores.

**Rule L1 (round 3's U3, unchanged, applied per level).** A level passes for a pair if quality is at least 0.90 of native at 15 and at 100, at least 80% of rows keep their room at the 150-room level, and the median row moves less than one room radius. Report, per pair, the finest level that passes, or that none does.
The rule can fail in both directions, as round 3 showed; `keep-rooms` keeps room membership by construction, so for that arm the stability clause is not informative and only its quality clause is a test. Say so in the table.

**Also report** for `keep-rooms`: how much quality is lost at room borders (score for queries whose true 15 nearest are all in one room against queries whose neighbors span rooms). That is the price of freezing rooms.

## Q1. Text the captioner did not write (measurement, conditional)

The 250K captioned images come from LAION, COYO, CC12M, Megalith and generated sets. Their source datasets carry human alt-text or generation prompts.

1. **Look for that text on this machine, and do not download anything.** Check the MONET metadata and manifests under `gsv:/data2/monet/` (and the pool's URL and metadata files) for an original caption, alt-text, title or prompt field for these rows. Record what exists, for how many of the 100K held-out rows, and its length distribution.
2. **If at least 5,000 held-out rows have such text:** embed it with Qwen3, run round 3's `translate-place` with both translators (plain and truncation-augmented), and report V1's scores beside the Florence-caption scores for the same rows. Also the SigLIP 2 retrieval reference on the same rows. Split by source dataset.
3. **If not:** say so, and report instead the one out-of-distribution text source already used (room names) broken down by name length and by room size. Do not construct synthetic paraphrases and call them human text.

No rule. This is the measurement that says whether rounds 2 and 3 were about text or about one captioner's style.

## Q2. A short list of destinations (decision test, small)

For navigation, offering three places is acceptable where insisting on one is not.

- From the translated caption vector, rank rooms by the summed similarity-weighted votes of its 50 nearest map rows (and, as a second method, by distance from the landing point to room centres). Report hit rates for the top 1, 3 and 5 rooms at both room levels, for full captions, 5-word and 10-word prefixes (augmented translator), and room names.
- Combine the two routes: union of the top rooms from direct placement and from retrieval.

**Rule Q2.** A top-three list is usable if it contains the image's room at least 85% of the time at the 150-room level and at least 65% at the 2,049-room level, for full captions, worst seed. Report the prefixes against the same lines without a rule.
Controls: shuffled translator; top-three by room mass alone (the three largest rooms).

## S1. Synthesis (no compute)

In `r4-report.md`, after round 4's own results, one section for the owner covering all four rounds:

- **What holds**, each with the number and the round it came from.
- **What does not**, likewise.
- **Recipes**: for (a) letting a second text encoder query an existing map, (b) replacing a text encoder under an existing map, (c) the same for vision encoders, (d) putting typed text on an image map; each as numbered steps with the measured quality and what it costs, or "no recipe" with the reason.
- **What was never tested** and would change the picture: a person typing queries; human captions if Q1 found none; maps larger than 2M for anything but neighbor agreement; a second text-image pair; anything on the hunt world itself.
- A table of every decision rule in rounds 1 to 4 with its outcome, generated from the four rounds' result files.

## Order, pages, report

L1, Q1, Q2, S1. Pages `r4-l1-learning.md`, `r4-q1-learning.md`, `r4-q2-learning.md`, then `r4-report.md`. Dated entries in `logs/topics/basemap.md` and `logs/topics/embeddings.md`.

## Limits

- **GPU:** 5.0 stage-hours (forecast about 2.5; `keep-rooms` fits many small maps and is the uncertain part: if it forecasts over 1.5 hours, run it on the two vision pairs into DINOv2 and CLIP on SigLIP 2 only, and say so). One GPU job at a time through the lease with the fail-closed wait; 26 GiB cap per process; stop and report under 1 GiB free while allocating.
- **CPU:** 40 core-hours, at most 12 threads, `OMP_NUM_THREADS=1` in workers; long jobs through `systemd-run --user` with `MemoryMax`; timeouts at three times forecast; a job silent for 20 minutes is killed, diagnosed and rerun at most once.
- **Disk:** 25 GiB new under `gsv:/data2/latent-basemap-research/plato-20261126-r4/`, keeping at least 150 GiB free on `/data2` and 100 GiB on `/data`. Nothing on `/` or `/tmp`.
- **Network and money:** none.
- **Wall clock:** 6 hours. At the limit, finish the experiment in hand, skip the rest, and still write S1.
- **Hard stop,** and report: any kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; a disk floor breach; a limit reached; a settings mismatch.
- **Read-only:** all earlier Plato output folders, `ruler-20261109`, `local-surgery-20261123`, `/data2/monet`, `/data/embeddings`, `/data/chunks`, every hunt world, every moonshine article. Do not touch `~/code/latent-hunt-lab`.
- **Code:** `gsv:~/code/latent-basemap/experiments/plato_20261126/`, new files prefixed `r4_`. Local commits by path after each experiment; never `git add -A`; no push.

## Not known going in

1. Whether B's own fine structure, hung under A's coarse centroids, comes out better or worse than either end. It could inherit the faults of both.
2. Whether a per-room layout can be stitched without seams hurting neighbors that cross rooms.
3. Whether any human-written text for these images is on disk.
4. Whether three rooms is enough at the fine level, where the right room holds 0.06% of the map.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-plato-round4-20261126.md
L1, Q1, Q2, then the synthesis S1 inside r4-report.md, and stop at its
gate. It runs unattended: no interim check-ins; your final message is the
only report.

Read first: that plan in full; r3-report.md and its step pages, then
r2-report.md and plato-report.md, in
latent-labs/research/campaigns/plato-20261126/ (including each executor's
list of corrections: do not reintroduce them);
latent-labs/coordination/README.md; /home/enjalot/code/CLAUDE.md. Code is
in ~/code/latent-basemap/experiments/plato_20261126/; earlier outputs are
in /data2/latent-basemap-research/plato-20261126{,-r2,-r3}/ (read-only).

Rules above all: tables generated from result JSON; a frozen settings file
built by code from round 3's with a printed diff, checked by every script;
controls shown to fail each rule before it is used; no silent fallbacks;
misses lead; three seeds and the worst seed must clear a line. The
decision rules are fixed in the plan. If the plan is ambiguous or wrong,
take the most conservative reading and write down what you did. Q1 forbids
downloads and forbids presenting constructed text as human text.

Limits: 5 GPU-stage hours, 40 CPU-core hours, 25 GiB under
/data2/latent-basemap-research/plato-20261126-r4/, 6 hours wall clock, no
network, no spend. GPU through the lease with the fail-closed wait and a
26 GiB cap, one GPU job at a time; long jobs through systemd-run --user
with MemoryMax and a timeout; nothing on / or /tmp. Stop and report on any
nvidia_uvm, soft lockup or general protection kernel line, or under 1 GiB
of GPU memory free while allocating.

Commit locally by path after each experiment (never git add -A; no push).
```
