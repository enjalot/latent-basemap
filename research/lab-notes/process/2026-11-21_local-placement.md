# 2026-11-21/22 — T6 local placement benchmark (micro_source10 against 12 fast placers)

**Machine:** GSV (CPU only, no GPU)
**Plan:** `guides/plan-local-placement-benchmark-20261121.md` (owner's, untracked)
**Learning page:** `research/campaigns/basemap-ruler-20261109/t6-local-placement-learning.md`
**Assets:** `gsv:/data2/latent-basemap-research/local-placement-20261121/`; code `gsv:~/code/latent-basemap/experiments/local_placement_20261121/`

Times are UTC in this log. The owner-facing summary is in US Eastern.

## Timeline

- **2026-11-21 19:53–20:37: code and qualification.** The centroid-trainers benchmark was in its timed runs, so the only runs were short single-threaded checks, each holding an exclusive `flock` on `centroid-trainers-20261121/timed.lock` (`lockrun.sh`, under 60 s of work each).
  - Synthetic suite.
  - Fixtures per space: 1,000 references plus 4,096 queries.
  - Qualification on synthetic and real fixtures. My `ms10` gives exactly the same output as `t3.place` and as T3's saved base layer on every fixture.
  - Latency check on 1,000 queries: all arms under 2.0 ms single-threaded.
- **2026-11-21 20:37 to 2026-11-22 06:20: waited for `TIMED-RUNS-DONE.txt`.** The session was interrupted by a usage limit in between.
- **06:21–06:35: Stage 0.**
  - `ms10` placements: 173 / 145 / 68 s wall on 10 processes.
  - All three spaces are bitwise equal to T3's base on 4M + 4,096 rows, and all per-query arrays are identical to T3's `base.npz`.
  - Wider score agrees with J1's `flat18` to within 0.002 points.
- **06:35–08:20: Stage 1.** One space at a time:
  - place all 13 arms in one pass: shared Gram once per block, each arm timed separately with process CPU;
  - score 12 arms in 3 lanes of 3 threads, then the wider score with 10 threads;
  - delete that space's 4M arrays.
  - Lanes waited on `timed.lock` (trainers' index builds) and on load above 28.
- **08:20–: clean timing.**
  - The first attempt waited per try for the lock; each try needed a lock hold, and holds came only every 5–10 minutes. Replaced by a time-based window: wait up to 20 minutes for a background under 1 core, otherwise run at the next lock hold, with all three repeats in that hold.
  - Offline throughput was timed on the first 1M references (×4 to 4M), 10 processes.
  - The background never fell under 1 core while Q25's GPU fit ran (about 1.2 cores). OpenAlex's first set ran beside about 10 cores of someone's placement (not under the lock) and was repeated (`offline-r2-openalex.json`).
  - Patience was cut to 5 minutes for the last jobs.
  - Final background during the timing runs, in cores: offline 2.4–5.3 (OpenAlex r2), 1.15–1.21 (MONET), 1.19–1.36 (MiniLM); latency 2.2–3.6, 9.3–9.7, 14.4–14.7. None is clean by the under-1-core rule, which is recorded in the JSON.
  - Lane finished 15:02.
- **15:05: Report:** `lp.py report`, then `tables.py`.
- CPU 6.3 core-hours total, peak new disk about 1.3 GB, 649 MB retained.

## Numbers worth keeping

- Production CPU for 4M references, all 13 arms in one pass:
  - shared prep: 1,196 / 1,236 / 704 CPU-s (OpenAlex / MONET / MiniLM);
  - `ms10`: 32–40 CPU-s;
  - `opt-umap10`, the most expensive arm: 87–108 CPU-s.
  - Every arm is within 0.95× to 1.09× of `ms10`'s total.
- Scoring per arm: 1.5–3 min with 3 threads. Wider score: 6–7 s per arm after one membership build per space (70 s, 10 threads).
- No arm clears the promotion bar, so Stage 2 was not run.

## Incidents

- No failed jobs.
- One mistake on my side: two pre-marker lock holds 52 s apart (20:32:41 and 20:33:33), against the "once every few minutes" rule. Both were about 2 s single-threaded checks.
