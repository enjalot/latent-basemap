# OpenAlex window experiments for October 24

The owner authorized twelve hours of successive experiments, from October 24
02:01 to 14:01 UTC. The priority is better local resolution through window
selection, window-aware losses and adaptive subdivision. Each round includes
an unusual idea from related literature and informs the next round.

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/openalex-windows-20261024/`.
**Code:** `gsv:/home/enjalot/code/latent-basemap/experiments/openalex_windows_20261024/`.

## Starting evidence

The October 22–23 tile experiments bind the corrected common-recipe 2M
OpenAlex checkpoints in both dimensions. The older October 17 window probe
used a different parent. Its approximately 27% B15 was a local, transductive
proxy on a subset of queries. The new campaign will report full-panel global
B15 on all 5,000 exposed queries against the same 250,000 references, as well
as window-restricted recovery against the unchanged global source-neighbor
denominator. These results remain transductive because all 255,000 points can
participate in the local layout.

The corrected 2M 2D and 3D parents are the main starting maps. The corrected
4M 2D checkpoint is a stronger-parent control available without another fit.
Unseen-query work uses the benchmark's exposed development role. Sealed and
final test roles remain closed. Actual 2M support and 8M unseen or 10M mixed
reference checks will test whether promising mechanisms survive scale.

## Work over the twelve hours

1. **First two hours:** bind parent provenance, recreate the cheap panel on
   current checkpoints, and measure coverage, occupancy and ranking separately.
   Compare k-means, balanced rectangles and source-graph-aware rectangular cuts.
   Screen matched local loss, window-size-aware repulsion and local ranking.
2. **Hours two through five:** use the first results to choose a second round.
   Test coverage-gated subdivision and whether the parent should stop splitting
   when a child loses too many source neighbors. A candidate unusual direction
   is error-driven adaptive mesh refinement: spend refinement where local
   ranking error is high, subject to a neighbor-coverage constraint.
3. **Hours five through eight:** choose another round from measured failure
   modes. Possible branches include graph-diffusion context, density
   equalization inspired by cartograms, or a coarse-to-fine objective. Each
   concrete family is registered before its new fits and scores.
4. **Hours eight through eleven:** repeat promising settings with another seed
   and transfer to training-only windows, unseen placement and actual 2M
   support. Include large-reference loading and coverage tails. If earlier
   work finishes early, start another bounded, result-driven experiment family.
5. **Last hour:** close fits, verify numerical claims and tile containment,
   finish comparisons and figures, and record costs and unresolved questions.

The schedule is a planning allocation, not permission to run filler or stop
after one round. GPU preparation and execution can overlap independent CPU
scoring. A measured dependency or resource limit can change the order.

## Tile and evaluation contract

Owner assignment freezes before a layout is fitted. Points remain in their
owner rectangle or voxel. Hierarchical levels can have separate local layouts;
those are evaluated as separate display levels, with stable identity and
ancestry. Seam continuity is not a selection criterion. A global stitched map
and an independently expanded tile view are different products and receive
separate scores.

The full-panel target is B15 above 27%. Candidate selection also reports B250,
B2000, zero-recall queries, source cohorts and paired identity-family intervals.
A broadly retaining candidate must have lower paired interval bounds of at
least −2 pp at B250 and −3 pp at B2000 against its matched layout control.
Higher-B15 candidates that fail these guards remain visible on the tradeoff
frontier. Repeated development comparisons are exploratory, not fresh tests.
Coverage always counts the original global source-top15 mass; missed neighbors
are not removed from the denominator. Mean and lower-tail coverage, reference
loading and compute costs accompany quality.

## Literature connections

The first unusual idea adapts low-conductance graph partitioning to spatial
tile selection: choose rectangular cuts that sever fewer source-neighbor
edges while controlling occupancy. This is a constrained adaptation, not a
claim to implement the PageRank algorithm or inherit its guarantees.
[Andersen, Chung and Lang](https://www.math.ucsd.edu/~fan/wp/localpartition.pdf)
provide the local graph-partitioning connection.

Adaptive Cartesian simulation meshes use local error estimates to decide
where refinement is useful. That suggests subdividing a map only when measured
ranking difficulty and retained neighbor coverage justify it.
[Aftosmis and colleagues](https://ntrs.nasa.gov/citations/20030007883) provide
the simulation connection; their numerical guarantees do not transfer to maps.

## Resource bounds

Use the existing local RTX 5090 and shared GPU leases. New outputs are bounded
to 50 GiB on `/data`, with 150 GiB free there and 20 GiB free on the root disk.
Aggregate reservations are 24 CPU threads, 88 GiB host RAM and 30 GiB device
memory, preserving 20 GiB available host memory. Fresh campaign limits are
nine GPU-job hours and 220 CPU-core hours. No paid cloud work is planned.
Failed attempts are retained and charged. These are new campaign bounds;
the previous completed campaign's ledgers and artifacts remain immutable.
