# Plan: centroid trainers compared (Lance k-means, e-means, hierarchical variants)

Written 2026-11-21. Approved by the owner the same day. **Amended the same day from the review in `review-centroid-trainers-benchmark-20261121.md`; where this plan and the review's fixes differ from the first version, the amended text below governs.** For an executing agent. The Q25 run is paused until this benchmark's timed runs are done, so this run has priority.

**Why.** LanceDB posted training-time results for a hierarchical e-means against their hierarchical k-means (speedups of 11 to 24 times at 128 dimensions and 4 to 5 times at 1,024, on 96 vCPUs, training rows = 256 per centroid), with no quality measure. Our Lance research (`research/campaigns/lance-maps-20261119/g12-report.md`) compared e-means with Lance's k-means only across different hardware and different amounts of data. This plan runs every trainer on the same rows, the same sample and the same CPU threads, and adds the two measures the post lacks: search recall when the centroids are index partitions, and map score when they are the top level of our recipe.

**What the owner should be able to say at the end.** Which trainer is fastest at equal quality on a CPU; whether hierarchy costs quality and whether refinement buys it back; whether a better-trained centroid set changes search or the map; and how dimension changes the picture.

## Trainers

| Arm | What | Where it comes from |
| --- | --- | --- |
| L-h | Lance hierarchical k-means, release defaults (16-way, no global refinement) | pylance 14.0.3, the existing environment |
| L-hr | The same with the global refinement on | same; find the parameter in the installed version |
| L-h-b0, L-hr-b0 | The same two with the balance penalty at 0 (review item 1). The first harness ran L-h, L-hr and L-flat with a balance penalty of 1.0 and every e-means arm with none, which mixes the algorithm with the penalty | same |
| L-flat | Lance flat k-means (hierarchy off), at 4,096 only | same |
| L-em | Lance native e-means | open pull request lance-format/lance #11300 (`e_means_epochs`), built from source at a pinned commit |
| F-em | FAISS e-means, flat, CPU, **spherical** | faiss-cpu 1.16.0 `contrib/e_means`, automatic recipe |
| F-em-l2 | FAISS e-means with `spherical=False` (review item 2): the like-for-like partner of L-em, which is Euclidean e-means on unit inputs | same |
| O-emp | Our e-means fitted in parts, spherical: a coarse level of about the square root of k cells, then e-means inside each cell. **Two levels, not a 16-way tree**; neither this nor L-em is the hierarchical e-means in LanceDB's post, and the report must say so when comparing with the post's speedups (review item 10) | `experiments/ruler_20261109/` (H2's in-parts fit), run on the CPU |
| O-gpu | Our GPU e-means, flat | the ruler's e-means; a separate line, different hardware |

If LanceDB's hierarchical e-means becomes public during the run (a branch or a newer pull request), add it. Check once at the start and once before the report.

## Grid

- **Data:** Wikipedia MiniLM (384-d, 41,963,755 rows) and the MONET pool (768-d, 19,334,153 rows), the Lance tables already on disk. A third, timing-only space for the dimension question: MONET reduced to its first 128 PCA components and renormalized.
- **Centroids:** 4,096, 32,768, **65,536** and 262,144. 65,536 is the last point where both tables supply the full 256 rows per centroid in float32 (16.8M rows), so the clean scaling curve is 4,096 to 65,536 (review items 4 and 8). **262,144 is a separate regime and is labelled as one:** whole-corpus training (156 rows per centroid on Wikipedia, 70 on MONET), float16 inputs, and only L-h, L-hr, O-emp and O-gpu run there.
- **Training rows:** a fixed seeded sample of 256 per centroid, the same rows for every trainer, or every row where the table is smaller than that (say which). Cosine everywhere; unit vectors in, and record what each trainer returns (unit or member-mean) before using its centroids.
- **Budget:** each trainer at its own default, plus a **quality against wall-time sweep** in place of the first version's matched row visits, which equalized neither arithmetic nor time (a row visit in a 16-way tree compares against 16 centroids, in a flat trainer against all of them; review item 7). Sweep: epochs 1, 2, 3, 5 for O-emp, L-em and F-em; refinement iterations 0, 1, 2, 5 for L-hr. Full sweep at 4,096; at 32,768 the flat arms run epochs 1 and 3 only unless a measured per-epoch time shows the rest fits. Quantization error on every sweep point; search recall on the points on the frontier. The downstream evaluation must not skip sweep runs.
- **Flat CPU arms are capped** (review item 5; measured at 4,096 on Wikipedia: L-h 1.1 s, O-emp 10 s, F-em 43 s, and flat cost grows with rows times centroids): L-flat at 4,096 only; L-em, F-em and F-em-l2 at 32,768 and 65,536 with one seed, after timing one epoch; none of them at 262,144.
- **Hardware:** 12 CPU threads for every CPU arm, verified by watching the process. Three timed repeats on a quiet machine; report the median and the spread. A timing taken under load does not count.
- **Timing harness fixes before any further timed run** (review item 11): sample the process every 0.1 s, or accept a run under 0.5 s when the machine was quiet before and after it; mark the start of training from inside the trainer process, immediately before training begins, not after the input pipe closes; gate each run on the CPU used by everything except the run's own process tree over a 2 to 5 second sample, not on the 1-minute load, which the previous run in the same queue inflates. Re-time any 4,096 run the old harness marked invalid or timed with the late start mark.
- **Record for every run:** balance penalty, seed (or unseeded), spherical or Euclidean, input dtype, the Lance commit or release, and iterations to convergence for the k-means arms.

## Measures

1. **Training time** (wall and CPU core-seconds), peak memory.
2. **Quantization error:** on one million held-out rows, by exact assignment on the GPU, **both ways** (review item 3): mean cosine to the nearest unit-normalized centroid, and Euclidean error to the centroids as the trainer returned them.
3. **Balance:** largest partition, empty partitions, Gini, by exact assignment of all rows, **both for unit-normalized centroids and for the as-returned centroids under the L2 rule Lance uses to assign rows** (and for member-mean rescaled centroids where those are searched). The report shows the as-returned balance beside the as-returned recall.
4. **Search** (review item 6), on 2,000 to 4,096 of the development queries already on disk, with per-query results saved so differences get paired intervals:
   - **Partition recall with no quantizer:** the share of a query's true 10 nearest that lie in its nprobes nearest partitions, computed from the exact partition lists. This isolates the trainer.
   - **Through a Lance `IVF_PQ` index** built with each arm's centroids passed in (exact row assignment; one PQ codebook per space and centroid count reused across arms where Lance allows it, otherwise the refit is noted as unmeasured variance): recall at 10 with `limit(10)` and refine 20, with `limit(10)` and no refine, and the first version's `limit(100)` with refine 20 kept only as a labelled third column, since it reranks 2,000 candidates and hides quantizer differences. nprobes 4 to 256; every probe setting warmed up; median and 95th-percentile latency.
   - At 32,768 and 65,536 on both spaces, 262,144 for the arms that run there, 4,096 as a sanity point.
5. **Map** (review item 9), at 32,768, on the Lance run's queries and truth, the wider score at 15 / 100 / 400 / 2,000 / 10,000 with the shares and B15:
   - Each arm's centroids as the top level with rows among their 15 nearest centroids (P1's arm I1), under **three UMAP seeds**, mean and spread.
   - **One paired test on the recipe that actually passes:** N1x (a fine level inside each partition) built on the best k-means set (L-hr) and on the best e-means set (O-emp or O-gpu), on both spaces, with Leiden containers over each. I1 alone would overstate how much the top-level trainer matters.

Seeds: three trainer seeds for measures 1 to 3 where a run is under ten minutes; one seed for 4 and 5, stated.

**The 128-d space** is MONET's first 128 PCA components. That is easier data than a real 128-d embedding, so k-means may stop early there while e-means runs its fixed epochs (review item 10): log iterations to convergence, report timing and quantization error only, and say this when reading the dimension effect.

**The release against the pull-request build.** The first harness's release arm ran unseeded with no balance penalty, while L-h, L-hr and L-flat ran seeded on the pull request's base commit with a penalty of 1.0. State this in the report, check whether `kmeans.rs` differs between pylance 14.0.3 and that base commit, and use the b0 arms for any release-against-build comparison.

## Limits

- **Ceilings (raised with the amendments, which add arms):** 5 GPU-stage hours, 250 CPU-core hours, 25 GiB of new storage, keeping 200 GiB free on `/data2` (about 250 today, with the Q25 run also writing) and 400 GiB on `/data`. Delete each benchmark index after its recall is measured; keep centroids, assignments summaries and scores.
- **GPU** only for exact assignment and scoring, through the lease with the fail-closed wait and the 26 GiB cap, behind the Q25 run. Stop and report at under 1 GB free while allocating or on any driver fault line.
- **Building the pull request:** a Rust toolchain installed under `/data2` (`RUSTUP_HOME`, `CARGO_HOME` there, nothing on `/`), its own environment, the commit recorded. Read the diff before building. If it does not build or fails its own tests after reasonable effort, record that and carry on without L-em.
- Outputs: `gsv:/data2/latent-basemap-research/centroid-trainers-20261121/`. Code: `gsv:~/code/latent-basemap/experiments/centroid_trainers_20261121/`. Record: `research/campaigns/lance-maps-20261119/trainers-learning.md`.

## Report

One table per space and centroid count: every trainer's time, quantization error, balance, recall at two probe counts, and (at 32,768) map score. Then: speedups at equal quantization error, against the post's figures; what hierarchy and refinement cost or buy; the dimension effect from the 128-d space; and whether the trainer matters for search and for the map, or only for training time.
