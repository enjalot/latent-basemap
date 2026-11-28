# F3: training rows per centroid (OpenAlex). Stopped at the row count

**Rule in the plan.** List every OpenAlex row that is in no query, reference, sealed, confirmation or reserve role. If fewer than 8M exist, stop and report.

**Count: 6,762,527 rows. That is under 8M, so F3 did not run.**

**How the rows were counted** (`experiments/ruler_20261109/f3_rows.py`; manifest at `gsv:/data2/latent-basemap-research/ruler-20261109/f/f3/manifest.json`):
- **Candidates.** Rows already in a training role, since reusing training rows is allowed: the benchmark's `train_4m` and the universality campaign's three 4M training streams. Their union is 13,381,172 rows.
- **Removed.**
  - Rows in, or sharing an identity component with, the ruler's dev queries or `proj_8m` references: 5.24M. The universality streams overlap the benchmark's projection cohort heavily.
  - The universality campaign's clean references: 1.37M.
  - Its held-out, sealed, dev and fitted roles: about 15K.
  - The benchmark's protected registry (v3) and store rows below 260,000 removed nothing more.
- **Not opened.** `test_queries` (benchmark) was not opened. The benchmark's roles are component-disjoint by construction, and universality eligibility already excluded them.
- **The 6.76M rows are written as a seeded permutation** (`f3/train-rows.u32.npy`). They are disjoint from `proj_8m`, the dev queries and the protected registry, all checked.

**One way to reach 8M is the owner's call.** Keeping the universality campaign's clean references as training rows would give **8,130,882** rows. Those rows are no reference in the ruler's own instrument. But they are that campaign's unseen references, so training on them would retire its clean-reference tier for any later comparison.

**What this blocks.**
- F3's table, so whether a 100M build wants 2^21 or 2^23 centroids stays where G5 left it.
- Queue item Q2, which trains a frame on "the 8M OpenAlex training rows from F3".

**Cost.** 7 CPU-seconds.
