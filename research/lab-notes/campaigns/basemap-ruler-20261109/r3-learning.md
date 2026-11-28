# R3: how much of a result is the seed

**Question.** How far do scores move when only the seed changes, and which headline contrasts from parts 5 to 8 of the series exceed that?

**Instrument.** Width 1024, 2M rows (`train_A_2000000`), 650,874 updates, the structured controls' recipe, on OpenAlex and MONET. 2D seeds 43, 44, 45 beside the seed-42 controls from October 31 (n=4), and 3D seeds 42, 43, 44 (n=3). All 12 new fits completed. Scores are R1's on 4,096 development queries at 2M and 4M clean references. SD is across seeds of each seed's mean, in points.

| Dataset, map, refs | B15 | B250 | B2000 | R1% | In true top 1% | Field retention | Subfield retention | Topic retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 2D, 2M | 1.55 +- 0.06 | 18.31 +- 0.32 | 52.52 +- 0.55 | 75.09 +- 0.10 | 61.58 +- 0.46 | 84.8 | 63.1 | 42.4 |
| OpenAlex 2D, 4M | 0.94 +- 0.04 | 12.16 +- 0.44 | 43.57 +- 0.48 | 76.73 +- 0.13 | 61.53 +- 0.39 | 83.3 +- 0.7 | 61.9 +- 1.0 | 40.7 +- 1.1 |
| OpenAlex 3D, 2M | 2.99 +- 0.09 | 25.20 +- 0.19 | 56.41 +- 0.22 | 76.59 +- 0.28 | 71.55 +- 0.23 | 87.1 | 69.9 | 53.4 |
| OpenAlex 3D, 4M | 1.93 +- 0.06 | 18.23 +- 0.03 | 49.28 +- 0.21 | 78.22 +- 0.22 | 71.71 +- 0.31 | 85.4 +- 0.9 | 68.6 +- 0.9 | 51.8 +- 0.9 |
| MONET 2D, 2M | 5.54 +- 0.16 | 46.84 +- 0.49 | 80.56 +- 0.28 | 89.99 +- 0.06 | 88.41 +- 0.30 | | | |
| MONET 2D, 4M | 3.37 +- 0.12 | 34.34 +- 0.55 | 74.37 +- 0.36 | 90.25 +- 0.10 | 88.35 +- 0.26 | | | |
| MONET 3D, 2M | 8.09 +- 0.15 | 51.99 +- 0.12 | 81.86 +- 0.10 | 89.83 +- 0.15 | 91.79 +- 0.07 | | | |
| MONET 3D, 4M | 5.50 +- 0.10 | 40.09 +- 0.27 | 76.83 +- 0.16 | 90.12 +- 0.11 | 91.85 +- 0.06 | | | |

MONET has no labels, so retention cells are empty. All scores per dataset, dimension and tier are in `r3-spread.csv`.

**Seeds agree on scores, not on neighbors.** Mean over seed pairs, at 4M references:

| Dataset, map | Share of 15 nearest map points in common | 250 | 2000 | Recovered per seed | Recovered by both |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 2D | 0.64% | 8.6% | 33.5% | 0.94% | 0.05% |
| OpenAlex 3D | 1.61% | 14.9% | 42.1% | 1.95% | 0.19% |
| MONET 2D | 2.50% | 23.7% | 54.1% | 3.30% | 0.38% |
| MONET 3D | 5.07% | 31.1% | 60.8% | 5.57% | 1.08% |

Most of what one seed recovers at B15, the other seed does not. This matches part 9's earlier reading that different seeds find different neighbors, now at 4M references.

**Contrasts against two seed SDs.** `r3-contrasts.csv` has 70 rows from parts 5 to 8: 57 exceed two SDs, 12 do not and 1 straddles it (a range in the source). With the stricter 2.83 SD, the right bar for a difference between two independent single fits, the count is 53, 15 and 2. Only the 16 rows from part 5 use the same network family the SDs were measured on; 15 of those exceed two SDs. The other 54 use a window, student or local-head model, so the global network's SD is a proxy for them and they are marked `proxy`.

What fails two SDs: M3 operator against attention (+0.20), M3 on OpenAlex (+0.02), decoder width 765 operator (+0.24, -0.01), M1 log against tangent chart (-0.11), M2 code head (+0.06), P3 static decoder over field (0.078), R4's 32D routing (-0.03, +0.3), the MONET 2M-to-4M rows step (+0.04), and the pair term at B2000 (0.13 to 0.24). Each was already read in the series as null or unresolved except P3, whose adjusted intervals were below zero: that gap is real on those queries and smaller than seed variation on this proxy. Two rows narrowly exceed and are fragile: the OpenAlex 2M-to-4M rows step (+0.13 against 0.114) and P1 B15 (+0.12), both of which fail under the stricter bar and without the October controls.

**What changed our understanding.** The seed spread is small next to the structural gaps. B15 SD is 0.04 to 0.16 points, retention SD about 1 point, so width, 3D and rows contrasts are well outside it, and many small part 6 findings are not. Topic retention at 2M rows and width 1024 is about 41% in 2D and 52% in 3D, about 1 point apart across seeds, so R1's retention differences are not seed noise.

**Library change during the run.** On 2026-11-09 at 3:20 pm Eastern, 32 packages in the shared `.venv` were replaced, including numpy (now 2.5.4 with OpenBLAS 0.3.34) and torch 2.15. No command in this session did that. Six MONET fits (all of them) failed at 8:06 to 11:24 pm Eastern at the frozen-PCA byte check, before training, because the check needs the exact OpenBLAS the digests were written with: the same 20,000 rows pass under OpenBLAS 0.3.31.188.0 and fail under 0.3.34 (16,256 of 20,000 row digests differ). A numpy 2.4.6 overlay, which bundles the exact binary named in the digest receipt, is at `gsv:/data2/latent-basemap-research/ruler-20261109/scratch/numpy-overlay/2.4.6` and is used only by `r3_monet_queue.sh`. All six MONET reruns passed the digests and the full-input hash against the graph, and the shared venv was not changed.

**Effect on comparisons.** The 12 new fits ran on the upgraded libraries. The 2D seed-42 controls ran on October's. On MONET the control is below every new seed at both tiers (B15 3.19 against 3.41, 3.41, 3.46 at 4M), and on OpenAlex it is mixed (B250 at 4M 11.67 against 11.95 to 12.67). We cannot say if that is the library or the seed, since there is one control. Dropping the control changes three verdicts (OpenAlex rows 2M to 4M and P1 B15 no longer clear; MONET R4 routing clears) and leaves the 16 direct rows at 14 of 16 clearing rather than 15. `sd_same_library_seeds` and `verdict_without_october_controls` are in the CSVs.

**Caveats.**
- Seed variance is measured for one recipe, one width and 2M rows, with n=3 or 4 fits per cell. The SDs have wide uncertainty.
- The scored queries guided earlier choices; they are development queries.

**Costs (Part A through R3).** GPU-stage 13.7 hours against 22 (fit time, loading included; the six failures took seconds), CPU 16.7 core hours against 80 (systemd accounting), new storage 8.7 GiB against 30, of which 6.5 is `scratch/openalex-reference-tail.npy` and 57 MB the overlay. Free space remains 327 GiB on `/data` and 383 GiB on `/data2`.

**Assets.** `gsv:/data2/latent-basemap-research/ruler-20261109/r3/` (`fits/<cell>/model-u650874.pt`, `query.npy`, `reference.npy`, `fit.json`, `per-query/`, `pairwise.json`, `r3-spread.csv`, `r3-contrasts.csv`). Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/fit_seed.py`, `r3_score.py`, `r3_report.py`, `r3_monet_queue.sh`.
