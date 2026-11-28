# Plan: Plato campaign, round 5 (replicate and stress the one recipe that passed)

Written 2026-11-26 by the managing session, under the owner's instruction to review each round and run the next. **Approved for execution under that instruction.** For an executing agent, unattended, one gate at the end. Short: one replication study and one baseline.

Follows `plan-plato-round4-20261126.md`. Read `r4-report.md` (it carries the synthesis of rounds 1 to 4) and `r3-u3-learning.md` first.

## Why

Four rounds produced one recipe that passes its rule: to replace a text encoder under an existing map, keep each fine centroid's members and 3D position, set its vector to the mean of its members' vectors in the new encoder, and place rows by the map's rule (`keep-fine`). It reached 0.99 of a native map with 89 to 92% of rows keeping their room.

That rests on two pairs (Qwen3 and Nomic onto Jina), one direction each, one frozen map built with one seed, 1M rows of 500-token chunks. Round 4 showed it does not extend to vision at any level. Before it is called a recipe it should survive a different pair, a different chunk length, the other direction, other map seeds, more rows, and being applied twice.

Round 4 also left the text-on-image result at 76% against an 80% line, with every method tested going through the image space. One obvious method was never tried: answer a text query with the nearest *captions*, and use where their images sit.

**What the owner should be able to say at the end.**
1. Whether the text-encoder swap is a recipe or a result on two pairs.
2. Whether there is a cheap number that predicts, before trying, if a pair of encoders can share a map.
3. Whether nearest-caption lookup beats the translator for putting text on the image map.

## Rules (carried forward; all apply)

Tables from result JSON by script. A frozen settings file built by code from round 4's, diff printed, asserted by every script. Controls shown to fail each rule before use. No silent fallbacks. Misses lead; no "works", "robust", "validated" or "best" for a missed rule or a difference inside the interval or seed spread. Three seeds for anything trained or randomly initialised; the worst seed must clear a line. Earlier rounds' folders are read-only; reuse their code, caches, manifests and maps. New embeddings must be checked against saved ones where saved ones exist (cosine at least 0.999 on a re-embedded sample), with the encoder settings the saved ones used.

## R1. Replication of `keep-fine` (decision test)

The rule is round 3's U3, unchanged: quality at least 0.90 of the best native seed at 15 and at 100 neighbors on the new encoder's truth; at least 80% of rows keep their room at the 150-room level; median row moves less than one room radius. Control in every configuration: kept membership shuffled (must fail), and native-aligned (must fail stability).

**Configurations.**

| | What changes from round 3 | Setup |
| --- | --- | --- |
| a | **Other direction** | Jina onto the Qwen3 map; Jina onto the Nomic map (round 1's native maps, seed 42, as the frozen map) |
| b | **Map seed** | Qwen3 and Nomic onto Jina maps built with seeds 43 and 44, as well as round 3's |
| c | **More rows** | Qwen3 onto a Jina map of all 1.54M paired rows |
| d | **New pair, new chunk length** | 2M rows of FineWeb-Edu 120-token chunks. Frozen map on `all-MiniLM-L6-v2` (saved embeddings; prove row alignment as round 1's P0 did). New encoders: `bge-small-en-v1.5` (384-d, same size class), Nomic (768-d) and Jina v5 nano (768-d), each embedded on the same 2M rows. Both directions for MiniLM and bge-small. |
| e | **Twice in a row** | Jina to Qwen3 to Nomic by two successive swaps, scored against Nomic's native map and against the original Jina layout; beside the single swap Jina to Nomic |

**Rule R1.** The swap is a recipe for text encoders if `keep-fine` meets the U3 rule in every configuration of a, b and c, and in at least five of the six directed pairs of d (MiniLM↔bge-small both ways, Nomic and Jina onto MiniLM, MiniLM onto Nomic and onto Jina where native maps are built for them). Report e against the same lines without making the rule depend on it. Any miss is reported with which clause failed.

## R2. Can it be predicted? (measurement)

For every pair tried in rounds 3 to 5 (text and vision, about a dozen), tabulate cheap numbers that need no map: raw neighbor agreement at 15 and at 1% of the pool; the cross-encoder AMI of two independent fine-level partitions over the seed ceiling; linear CKA. Beside them the `keep-fine` outcome: quality ratios, rows keeping their room, pass or miss. Report whether any single number separates passes from misses with a gap, and what the gap is. With about a dozen pairs this is a description, not a fitted threshold; say so.

## K1. Nearest captions as the route from text to the image map (decision test, small)

**Method `caption-knn`.** For a held-out caption (or prefix, or room name): find its nearest captions among the fit captions in Qwen3's own space (no translator), take those captions' images' places on the frozen 19.3M map, and vote rooms as round 4's Q2 did. Vary the caption pool (the 100K fit pairs; all pairs outside the held-out set) and k (15, 50).

**Compared with** round 3's `translate-place` and `translate-retrieve` and round 4's top-three lists, on the same held-out rows and the same measures: right room or its five nearest at 150 and 2,049 rooms; top-one and top-three room hit; for full captions, 5- and 10-word prefixes, and room names.

**Also** the combination: union of top rooms from `caption-knn` and from the translator, capped at three rooms by alternating.

**Rule K1.** Nearest-caption lookup replaces the translator for this job if it beats `translate-place` by at least 2.0 points on right-room-or-neighbors at both room levels for full captions (interval clear of zero). Then check round 3's V1 lines (80% and 50%) and round 4's Q2 lines (85% and 65%) for the best single method and for the capped combination, and report which are met.
Note in the page what this method needs that the translator does not: captions for a spread of the map's images at query time, and nothing trained.
Controls: shuffled caption-to-image pairing; the three largest rooms.

## Order, pages, report

R1 (a and b first: they need no new embeddings; then d's embeddings and maps; c; e), R2, K1. Pages `r5-r1-learning.md`, `r5-r2-learning.md`, `r5-k1-learning.md`, then `r5-report.md`: the three answers, misses first; an updated version of round 4's recipe (b) and (d) saying exactly what changed; what this still does not show. Dated entries in `logs/topics/basemap.md` and `logs/topics/embeddings.md`.

## Limits

- **GPU:** 5.0 stage-hours (forecast about 2.5: embeddings 1.0, maps 1.2, the rest 0.3). One GPU job at a time through the lease with the fail-closed wait; 26 GiB cap per process; stop and report under 1 GiB free while allocating.
- **CPU:** 40 core-hours, at most 12 threads, `OMP_NUM_THREADS=1` in workers; long jobs through `systemd-run --user` with `MemoryMax`; timeouts at three times forecast; a job silent for 20 minutes is killed, diagnosed and rerun at most once.
- **Disk:** 30 GiB new under `gsv:/data2/latent-basemap-research/plato-20261126-r5/` (the new embeddings are about 12 GiB at half precision), keeping at least 150 GiB free on `/data2` and 100 GiB on `/data`. Nothing on `/`, `/tmp` or `/dev/shm`, including by helper tools.
- **Network and money:** none. Every model named is cached; if one is not, skip that arm and say so.
- **Wall clock:** 6 hours. At the limit, finish the experiment in hand, skip the rest, write the report.
- **Hard stop,** and report: any kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; a disk floor breach; a limit reached; a settings mismatch.
- **Read-only:** all earlier Plato output folders, `ruler-20261109`, `local-surgery-20261123`, `/data2/monet`, `/data/embeddings`, `/data/chunks`, every hunt world, every moonshine article. Do not touch `~/code/latent-hunt-lab`.
- **Code:** `gsv:~/code/latent-basemap/experiments/plato_20261126/`, new files prefixed `r5_`. Local commits by path after each experiment; never `git add -A`; no push.

## Not known going in

1. Whether the recipe depends on the 500-token chunks and these three encoders. Short chunks and small models agree less with each other.
2. Whether two successive swaps compound the 8 to 11% of rows that change room each time.
3. Whether the saved MiniLM embeddings line up row for row with the 120-token chunk files.
4. Whether nearest captions are simply better than a translator when captions exist, which would make the translator useful only where they do not.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-plato-round5-20261126.md
R1, R2, K1, then r5-report.md, and stop at its gate. It runs unattended:
no interim check-ins; your final message is the only report.

Read first: that plan in full; r4-report.md (with the synthesis of rounds
1 to 4), r3-u3-learning.md, r4-l1-learning.md and r4-q2-learning.md in
latent-labs/research/campaigns/plato-20261126/ (including each executor's
list of corrections: do not reintroduce them);
latent-labs/coordination/README.md; /home/enjalot/code/CLAUDE.md. Code is
in ~/code/latent-basemap/experiments/plato_20261126/ (the swap is in
r3_u3.py and r4's L1 script); earlier outputs are in
/data2/latent-basemap-research/plato-20261126{,-r2,-r3,-r4}/ (read-only).

Rules above all: tables generated from result JSON; a frozen settings file
built by code from round 4's with a printed diff, checked by every script;
controls shown to fail each rule before it is used; no silent fallbacks;
misses lead; three seeds and the worst seed must clear a line. The
decision rules are fixed in the plan. If the plan is ambiguous or wrong,
take the most conservative reading and write down what you did.

Limits: 5 GPU-stage hours, 40 CPU-core hours, 30 GiB under
/data2/latent-basemap-research/plato-20261126-r5/, 6 hours wall clock, no
network, no spend. GPU through the lease with the fail-closed wait and a
26 GiB cap, one GPU job at a time; long jobs through systemd-run --user
with MemoryMax and a timeout; nothing on /, /tmp or /dev/shm. Stop and
report on any nvidia_uvm, soft lockup or general protection kernel line,
or under 1 GiB of GPU memory free while allocating.

Commit locally by path after each experiment (never git add -A; no push).
```
