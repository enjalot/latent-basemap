# Plan: Plato campaign, round 7 (why the swap loses rows on short-chunk maps, and a swap that keeps them)

Written 2026-11-26 by the managing session, under the owner's instruction to review each round and run the next. **Approved for execution under that instruction.** Small and last: two experiments, one page each, then an updated synthesis.

Follows `plan-plato-round5-20261126.md` and `plan-plato-round6-alttext-20261126.md`. Read `r5-report.md`, `r5-r1-learning.md`, `r6-report.md` and the synthesis in `r4-report.md` first.

## Where things stand

The text-encoder swap (`keep-fine`: keep each fine centroid's members and 3D position, recompute its vector as the mean of its members in the new encoder, place rows by the map's rule) replicated on 500-token text in every way tried: the other direction, three map seeds, 1.54M rows, and two swaps in a row (rows keeping their room 0.86 to 0.92, quality 0.96 to 1.00 of native).

On 2M rows of 120-token chunks with MiniLM, bge-small, Nomic and Jina it kept quality (0.90 to 1.03 of native) and missed the stability line on five of six pairs, narrowly: 0.75 to 0.80 of rows kept their room against a line of 0.80, and the far tail grew (90th-percentile move 7 to 10 room radii against 1 to 4). That configuration changed chunk length, encoders and row count at once, so the cause is unknown. One pair passed in one direction and missed in the other.

Round 6: human-written captions land in the right room or its neighbors 59.6% of the time at 150 rooms with a translator trained on them (line 60), against 77% for machine captions and 70.5% for SigLIP 2 retrieval; generation prompts land like machine captions, web alt-text does not.

**What the owner should be able to say at the end.**
1. Whether short chunks, small encoders or more rows per centroid is what costs stability.
2. Whether a swap that confines each row to the neighborhood of its old centroid keeps rows in place without losing quality, and whether that also rescues the vision pair that had quality but not stability.

## Rules

All earlier rounds': tables from result JSON by script; frozen settings built by code from round 5's freeze, asserted by every script; controls shown to fail each rule; no silent fallbacks; misses lead; three map seeds, the worst decides. Earlier folders are read-only; reuse round 5's embeddings, maps, manifests and code.

## M1. What costs stability (measurement)

Round 5 already embedded Nomic and Jina on the 2M 120-token rows and built their maps. So the two encoders that pass with each other on 500-token text can be tried on short chunks with nothing new embedded.

| Configuration | Isolates |
| --- | --- |
| Jina onto Nomic, and Nomic onto Jina, on the 2M 120-token rows | chunk length, with the encoders held to a pair that passes on 500-token text |
| the same on a 1M subset of those rows (maps rebuilt at 1M with the same centroid counts as the 500-token maps) | row count and rows per centroid |
| MiniLM and bge-small, both directions, on the same 1M subset | the small encoders at the row count of the passing maps |

Report `keep-fine` with round 3's four numbers per configuration and seed, beside round 5's rows. Then describe the rows that change room in round 5's missing pairs: are they rows whose old fine centroid is small, rows near a room border (distance to the room's edge in radii), rows whose nearest transferred centroid in the new encoder is not their old one, or rows in particular rooms? Give the share of room changes each explanation accounts for.

No rule. The output is a sentence of the form "stability falls with X and not with Y", or a statement that the three could not be separated.

## M2. A swap that confines rows to their old neighborhood (decision test)

**Idea.** In `keep-fine` a row is placed among its 15 most similar transferred centroids anywhere on the map. Most rows pick centroids near their old one. The ones that do not are the far tail. Confine the choice.

**Arm `keep-fine-local(m)`.** For each existing row, choose its 15 placement centroids only from the m centroids nearest on the map to its old fine centroid (that centroid included), ranked by similarity in the new encoder; then place by the map's rule. New rows (the queries, which have no old centroid) are placed as in `keep-fine`, unconfined: this is how arrivals after the swap would be placed.

**Choosing m.** On Qwen3 onto the Jina 500-token map only, three seeds, for m in {15, 50, 150, 500}: take the smallest m whose quality at 15 and at 100 is within 0.01 (ratio to native) of `keep-fine`'s. Freeze it. Report the whole curve.

**Confirm, unchanged,** on every text configuration of rounds 5 and 7 (the other direction, 1.54M rows, the two-swap chain, the six 120-token pairs, M1's configurations) and on the three vision pairs of round 3.

**Scores.** Round 3's: quality at 15, 100 and 400 against the best native seed; rows keeping their room at about 150 and about 2,000 rooms; median and 90th-percentile move; five-nearest rooms kept. Add one: quality for queries scored only against existing rows that were confined, to check that confining old rows does not hide them from new arrivals.

**Rule M2.** The confined swap is the recipe if, with the frozen m, it meets round 3's rule (quality at least 0.90 of native at 15 and at 100; at least 80% of rows keep their room at 150 rooms; median move under one radius) on every 500-token configuration and on at least five of round 5's six 120-token pairs, and its quality is no more than 0.02 below `keep-fine`'s on any configuration.
**Measurement, no rule:** whether it brings CLIP onto the SigLIP 2 map (quality 0.91, rows kept 0.75 in round 3) over the stability line, and what it does on the two pairs into DINOv2 (which failed on quality; confinement is not expected to help).
Controls: confinement with the old-centroid assignment shuffled (must fail quality); `keep-fine` itself is the baseline and fails the 120-token pairs. Note that confinement raises rows-kept partly by construction; the test is whether quality survives it, so lead with the quality numbers.

## Report

Pages `r7-m1-learning.md` and `r7-m2-learning.md`, then `r7-report.md`: the two answers, misses first; and the synthesis from `r4-report.md` brought up to date with rounds 5, 6 and 7 (recipes (b) and (d) restated with what changed; the table of every decision rule extended through round 7, generated from result files). Dated entry in `logs/topics/basemap.md`.

## Limits

- **GPU:** 3.0 stage-hours (forecast about 1.2: 1M maps 0.6, placements 0.6). One GPU job at a time through the lease with the fail-closed wait; 26 GiB cap; stop and report under 1 GiB free while allocating.
- **CPU:** 30 core-hours, at most 12 threads, `OMP_NUM_THREADS=1` in workers; long jobs through `systemd-run --user` with `MemoryMax` and a timeout; a job silent for 20 minutes is killed, diagnosed and rerun at most once.
- **Disk:** 15 GiB under `gsv:/data2/latent-basemap-research/plato-20261126-r7/`, keeping at least 150 GiB free on `/data2` and 100 GiB on `/data`. Nothing on `/`, `/tmp` or `/dev/shm`.
- **Network and money:** none.
- **Wall clock:** 5 hours. At the limit, finish the experiment in hand and still write the report and synthesis.
- **Hard stop:** any kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; a disk floor breach; a limit reached; a settings mismatch.
- **Read-only:** every earlier Plato folder, `ruler-20261109`, `local-surgery-20261123`, `/data2/monet`, `/data/embeddings`, `/data/chunks`, hunt worlds, articles. Code: new files prefixed `r7_`. Local commits by path; never `git add -A`; no push.

## Not known going in

1. Whether the far tail is rows that genuinely belong elsewhere in the new encoder (then confining them costs quality) or rows the transferred centroids misplace (then confining them is free).
2. Whether new arrivals find confined old rows as neighbors.
3. Whether M1's three factors can be separated with the embeddings on disk.
