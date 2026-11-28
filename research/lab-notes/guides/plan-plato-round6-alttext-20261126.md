# Plan: Plato campaign, round 6 (human-written text on the image map)

Written 2026-11-26 by the managing session. The owner approved fetching `caption_original`; this round uses it. **Approved for execution.** Small: one experiment, one page. It may run while round 5 is still running; the GPU lease serialises the two.

## Why

Rounds 2 to 4 put text on the frozen 19.3M image map using Florence-2 captions written from the images, with training and test captions from the same pool. Round 4 found no other text on disk. The source dataset's original captions (web alt-text and generation prompts) are now on this machine.

**Data (fetched 2026-11-26, text columns only, 41 MB):** `gsv:/data2/latent-basemap-research/plato-20261126-captions/caption_original_250k.parquet`, columns `id, caption_original, license, source`, in the same row order as `gsv:/data2/monet/neomme-pairs-250k/pairs.parquet` (ids asserted equal). 207,779 of 250,000 rows have text; of the 100,000 held-out rows, 83,100 do (all LAION, COYO, CC12M and generated-image rows; none of CommonCatalog or Megalith). Median 10 words (10th percentile 4, 90th 40). It is real alt-text: product titles, file names, headlines, some other languages, some descriptive sentences. For generated images the text is the generation prompt.

**What the owner should be able to say at the end.** Whether text that people wrote lands on the image map, how much worse than machine captions, and whether training on human text fixes it.

## Rules

All of rounds 1 to 5's: tables from result JSON by script; frozen settings built by code from the latest freeze, asserted by every script; controls shown to fail each rule; no silent fallbacks; misses lead; three seeds, worst seed must clear a line. Reuse round 3's V1 code and split exactly (fit 100K, validation 16K, held-out 100K); the held-out rows' images are on the frozen map and must never be trained on.

## H1. Human text on the image map

**Text sets, for the same held-out rows (the 83,100 with original text):** `orig` (the original caption, whitespace-normalised, nothing else changed) and `florence` (round 3's stripped Florence caption), so every arm is scored on identical rows.

**Arms (each turns text into a place on the frozen 19.3M map, scored as round 3's V1):**
- `florence-trained`: round 3's translator (and round 3's truncation-augmented one), applied to `orig`. This is the transfer question.
- `orig-trained`: the same translator recipe trained on the fit rows' original captions (the fit rows that have one).
- `mixed-trained`: trained on both texts for the fit rows (each row contributes both where it has both).
- `ridge` on `orig` (linear baseline, fitted on original captions).
- `siglip-retrieve` on `orig`: SigLIP 2 text embedding of the original caption against the held-out images' SigLIP 2 image vectors (round 3's cache), restricted gallery, as the reference built for this.
- The same arms' scores on `florence` for the same rows, from round 3's translators, as the comparison.
- Controls: shuffled-pair translator; a random image's place.

**Scores.** Round 3's: right room, and right room or its five nearest, at 150 and 2,049 rooms; map distance in room radii; plus round 4's top-three room list. Break every score down by source dataset (LAION, COYO, CC12M, each generated set) and by text length (1 to 4 words, 5 to 10, 11 to 25, over 25).

**Rule H1 (does human text land).** With the best arm, original captions land in the right room or its five nearest at least 60% of the time at the 150-room level, worst seed. (Round 3's line for machine captions was 80% and they reached 76%; alt-text often does not describe the picture, so the line is lower. It can fail: report the `florence-trained` transfer number first, which is the baseline.)
**Rule H2 (training on human text matters).** `orig-trained` or `mixed-trained` beats `florence-trained` on original captions by at least 5 points on the same measure, interval clear of zero.
**Also report** whether `mixed-trained` costs anything on Florence captions (more than 1 point would be a cost).

**Reading aid.** Print 40 held-out examples chosen by a fixed seed: the original caption, the Florence caption, and whether each landed in the right room-or-neighbors, so the owner can see what kind of text fails.

## Report

`research/campaigns/plato-20261126/r6-h1-learning.md` and a short `r6-report.md`: the answer, misses first; what it changes in round 4's recipe (d); what it still does not show (nobody has typed a query; alt-text is what a page author wrote, not what a searcher types). Dated entry in `logs/topics/embeddings.md` and `logs/topics/basemap.md`.

## Limits

- **GPU:** 1.5 stage-hours, through the lease with the fail-closed wait (round 5 may hold it; wait your turn), 26 GiB cap, one GPU job at a time.
- **CPU:** 15 core-hours, at most 8 threads while round 5 runs; long jobs through `systemd-run --user` with `MemoryMax` and a timeout.
- **Disk:** 8 GiB under `gsv:/data2/latent-basemap-research/plato-20261126-r6/`. Nothing on `/`, `/tmp` or `/dev/shm`.
- **Network and money:** none. The download is done.
- **Wall clock:** 4 hours.
- **Licences:** the captions come with the dataset's per-row licence column; nothing is redistributed. Do not copy caption text into pages beyond the 40 examples.
- **Hard stop:** any kernel line matching `nvidia_uvm`, `soft lockup` or `general protection`; a disk floor breach (150 GiB on `/data2`, 100 GiB on `/data`); a limit reached.
- **Read-only:** every earlier Plato folder, the captions folder, `ruler-20261109`, `/data2/monet`, hunt worlds, articles. Round 5 is running in the same code directory: write only files prefixed `r6_`, do not edit or stage anyone else's files, commit by path. No push.
