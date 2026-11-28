# Duplicate control, graph semantics, and the next scale ladder

**Date:** 2026-07-24  
**Status:** controlling follow-up guidance after accepted Reviews 0038 and 0039

## Decision

Do **not** retry 150M next. Start duplicate-controlled evaluation and graph
semantics work immediately, and run scale-geometry diagnostics in parallel.
The next newly trained scale rung should be 60M only after a canonical 30M
graph/sampler baseline exists. Continue 30M -> 60M -> 120M adaptively; retrain
150M only if 120M survives under the same measured graph and sampling law.

There are three distinct questions, and the current evidence confounds them:

1. What is one unit of mass in the global geometry: a source row or a unique
   encoded semantic point?
2. Which graph and stochastic objective are actually being optimized?
3. How does geometry change with a larger, balanced candidate universe?

Canonicalization is the first correctness priority for new training. Nested
scale rescoring is an independent, no-training diagnostic and should not wait
for it.

## Evidence that changes the plan

### Exact duplicates are small globally but dominant locally

- R0020 found 138,601 exact MiniLM fp16 families covering 356,843 of 30M
  rows. There are 218,242 duplicate copies; the largest family has 30,088
  rows.
- R0033 found 2,542,774 exact nonzero duplicate copies and 235,469 zero rows
  at 150M. The largest exact family has 141,158 rows.
- Accepted R0038 found 556 Jina 768d rows outside the shared render bounds.
  Seven exact embedding values explain all 556, and one exact family explains
  544. This is direct evidence that row multiplicity can dominate a visual
  tail even when its corpus fraction is tiny.

This is not an argument to delete real documents. It is an argument to
separate **geometry mass** from **product multiplicity**.

### The 30M and 150M training laws are not comparable

| property | R0030/R0039 30M | R0034/R0036 150M |
| --- | --- | --- |
| graph | 738,221,242-edge symmetrized fuzzy endpoint universe | canonicalized directed k15 topology, 2,180,205,133 valid edges |
| positive sources | duplicate copies excluded; 732,603,326 effective source edges | 147,220,519 retained positive sources |
| source probability | proportional to retained source degree | uniform over positive sources |
| destination handling | original graph row IDs; duplicate copies remain targets | duplicate destinations mapped to representatives; zero/self/repeated targets dropped |
| neighbor probability | uniform edge in the accepted arm | uniform among the selected source's valid neighbors |
| negatives | uniform retained representatives, nonself | uniform retained representatives, nonself |
| feature path | device fp16 | host int8 plus row scale, device dequantization |
| primary evaluation universe | all 30M rows | 147,221,757 retained representatives |

The R0030/R0039 phrase “cap one” therefore describes only positive **sources**
and negative endpoints. It does not cap positive destinations or the primary
evaluation universe. Positive and negative pairs are drawn from different
measures. R0039 held this behavior fixed correctly, but it cannot make the
30M and 150M results equivalent.

R0039 eliminates only one candidate explanation: at seed 42 on the existing
30M tuple, densities at 250k/500k/1M updates are
0.7752/0.7901/0.7708, both endpoint deltas inside the registered 0.01940 seed
band. Update horizon alone is not sufficient to explain R0036 density 0.0933.

### Graph topology quality is not yet a certified invariant

R0031's accepted bounded 3M proxy measured direct IVF-PQ recall@15 of only
0.2568. Exact reranking could not recover missing neighbors because top-64 and
top-128 candidate coverage was only 0.3117 and 0.3199 on unambiguous queries.
That is not a direct measurement of every edge in the 30M artifact, but it is
the only reviewed exact candidate-quality diagnostic and it is poor. Neither
the 30M nor 150M training topology currently has a reviewed high-recall
certificate.

The weighted-graph build proved that weights faithfully implement UMAP fuzzy
math **on the supplied topology**. It did not prove that the supplied topology
contains the right neighbors. Canonicalizing a poor candidate graph is
necessary but not sufficient.

## Canonical data policy

Use the following policy for all new global-map training and primary metrics:

1. An exact, nonzero encoded vector is one geometry representative.
2. Exclude exact duplicate copies and invalid zero vectors from graph nodes,
   positive and negative sampling, anchors, candidate universes, and metric
   denominators.
3. Build/query neighbors against representatives. Do not merely exclude
   duplicate sources while leaving duplicate destinations.
4. Preserve every real source row in product artifacts. Store
   `representative_row`, `family_id`, and `family_count`; exact copies inherit
   the representative coordinate. The explorer may fan them back out or
   visualize multiplicity separately.
5. Report a representative-only panel as the decision panel. A
   multiplicity-weighted/all-row panel may be reported as a labeled product
   distribution diagnostic, never substituted silently.
6. Limit this policy to exact encoded equality for now. Text-level or
   near-vector deduplication is a separate scientific treatment and must not be
   folded into this correction.

For an existing topology, mapping destinations to representatives and dropping
zero/self/repeated targets is a useful matched adapter. For the scale ladder,
prefer a graph whose neighbor search was performed over representatives from
the start: post-hoc mapping can leave a source short of k because duplicate
copies occupied candidate slots.

## Make the stochastic objective explicit

On a canonical graph, distinguish these laws rather than calling all of them
“uniform”:

- **edge-uniform:** `P(s,t) = 1 / E`; source exposure is proportional to
  degree;
- **source-uniform / neighbor-uniform:**
  `P(s,t) = 1 / (|S+| * degree(s))`; every positive source has equal mass;
- **global fuzzy:** `P(s,t)` is proportional to fuzzy edge weight;
- **source-uniform / neighbor-fuzzy:** sources have equal mass, then neighbors
  are sampled proportional to their within-source fuzzy weight.

The first pair answers whether hubs should receive more optimization mass. The
second factor answers whether edge strength should matter after a source is
chosen. The current 30M fuzzy rejection is valid only for its old
source-capped/original-destination graph; it does not settle either question on
a canonical graph.

The audit must also state the rest of the frozen objective plainly:

- binary positive targets;
- mean BCE over a batch with positive ratio 0.05, hence approximately 19
  negatives per positive;
- uniform representative, nonself negatives;
- `legacy_lp`, which is an intentional graph-layout kernel rather than standard
  UMAP;
- correlation weight zero.

Keep those fields fixed in the first canonical comparison. The 19:1
negative-positive weighting is worth a later bounded calibration, but adding
it to the first graph/sampler experiment would prevent attribution.

For every real graph, persist exact analytical and sampled audits:

- source/destination probability quantiles, Gini, and effective sample size;
- degree and fuzzy-strength distributions;
- duplicate-family target mass before and after canonicalization;
- zero/self/repeated-target drop counts;
- Monte Carlo total-variation/error against the declared probability law;
- sampled endpoint cosine versus random-pair cosine;
- graph recall@15 on exact, tie-aware sampled truth.

## Ordered work

### P0-A — duplicate-controlled rescoring, no training

This is the fastest useful GPU work and may run while graph code is prepared.

1. Build an exact-family census for the 2M Jina source.
2. Recompute representative-only panels for the R0037/R0038 768d and 384d
   maps on shared representative anchors and candidate rows. Preserve the
   accepted `reject-384d` decision unless a separately registered selector says
   otherwise; this follow-up primarily adjudicates the tail.
3. Recompute the 30M R0030 uniform control on the R0020 representative
   universe. If the grouped implementation is cheap, include R0039's 250k and
   1M endpoints in the same corpus traversal.
4. Compare that representative-only 30M baseline with the already
   representative-only R0036 panel. Do not call the models scale-equivalent.

Target roughly 0.7-1.2 GPU-h with grouped scoring; hard-plan no more than
2.5 GPU-h. The high-D truth, corpus tiles, and representative selectors must be
shared rather than rebuilt per map.

### P0-B — certify a usable graph candidate path

Before another multi-million-row training treatment:

1. On the exact 3M diagnostic universe, sweep materially wider IVF-PQ
   candidates and nprobe values, and benchmark at least one non-PQ candidate
   path such as IVF-Flat. Exact-rerank every candidate set against tie-aware
   brute-force top-15 truth.
2. Require mean recall@15 at least 0.90 and report p10, build/search wall, peak
   RAM/VRAM, and projected all-row build cost. If no practical path reaches
   0.90, choose and register a lower **constant** recall target explicitly;
   do not let graph quality drift invisibly with N.
3. Revalidate the selected configuration on an exact sampled 30M
   representative truth set before building the production graph.
4. Build a native representative-only directed kNN graph, then derive the
   symmetrized fuzzy graph and the four declared sampling laws from those same
   neighbors.

This is graph-quality research, not a reason to stop the GPU. P0-A and the
nested scale rescore below are valid gap-filler jobs while CPU implementation
or graph build work proceeds.

### P0-C — one-seed 30M sampler-law factorial

On one canonical, measured-quality, symmetrized graph, run:

| cell | normalization law | edge-weight law |
| --- | --- | --- |
| A | global over edges (source mass proportional to degree) | uniform |
| B | normalize within each source (uniform source mass) | uniform |
| C | global over edges (source mass proportional to fuzzy strength) | fuzzy |
| D | normalize within each source (uniform source mass) | fuzzy |

Hold representatives, graph endpoints, weights, negatives, model, seed 42,
500k successful updates, fp16 residency, precision, kernel, update schedule,
and decision panel fixed. Use representative-only same-domain scoring and the
standing OOD panel. Group all four map panels in one corpus traversal.

This is a factorial screen, not a four-way production adoption. Estimate
about 5.5-7 GPU-h after grouped scoring. Replicate the incumbent and selected
winner at seed 43 before freezing a law when the difference is larger than
seed spread and survives the OOD guard.

### P0-D — nested scale geometry, no training

This work is independent of P0-B/P0-C and can be implemented in parallel.
Using the existing R0036 model and 150M coordinates:

1. Define exact balanced global-ID universes:
   30M = first 10M per corpus, 60M = first 20M, 120M = first 40M, and 150M =
   first 50M.
2. Prove the global-ID mapping; these are disjoint ranges in the 150M
   namespace, not compact prefix slices.
3. At each rung compute density with:
   - one fixed core anchor set drawn from the 30M representative universe, and
   - one rung-wide representative anchor set.
4. Keep the model and coordinates fixed while recomputing high- and low-D
   k15 radii in each candidate universe. Also report FFR/purity if they can
   share the traversal cheaply.

If density falls as the candidate universe expands while the model is fixed,
the metric/candidate geometry contributes to the apparent collapse. If it is
already near 0.09 on the 30M subset, training/graph semantics are the stronger
explanation. This round should be a grouped no-training diagnostic, not four
independent full panels.

### P1 — adaptive training ladder

After P0-C freezes one canonical tuple:

1. Establish its 30M two-seed baseline.
2. Train 60M (20M per corpus) with a native canonical graph and the same
   measured graph-recall target.
3. If 60M passes, train 120M. If 60M fails, bisect at 45M.
4. If 60M passes and 120M fails, bisect at 90M.
5. Retrain 150M only if 120M passes, using the exact same graph builder,
   canonical measure, sampler law, residency semantics, and per-source
   optimization exposure.

Use exact retained positive-source counts to scale the successful-update
horizon. Approximate planning values are 500k at 30M, 1M at 60M, 2M at 120M,
and 2.45M at 150M. At observed rates, one 60M seed should take about 2.4 GPU-h
for training plus scoring; one 120M seed about 4.8 GPU-h plus scoring. Each can
fit comfortably in an eight-hour queue. Use a second seed at the first scale
boundary and for any recipe decision; do not require every exploratory rung to
run two seeds before the next implementation is prepared.

## Performance and implementation priorities

1. Merge the accepted R0036 grouped scorer work with the R0039/Jina lineage
   before the multi-map rounds. The branches share ancestor `c50351c...`, and
   a dry merge-tree on 2026-07-24 reported no conflict. Do not reimplement the
   scorer separately.
2. R0039 spent about 38 minutes on each 30M panel. Four independent panels
   would waste roughly 2.5 GPU-h. Share high-D truth, corpus tiles, anchors,
   selectors, and centroid passes across all treatment coordinate streams.
3. Keep CPU graph/census preparation outside a queue that holds the exclusive
   GPU lease. CPU-heavy work may be developed concurrently, but avoid RAM/I/O
   contention with a live full-scale scorer.
4. Training at 115 updates/s was stable. The reported 1% utilization and
   97-98 W are inconsistent with that throughput and 24 GB allocation, so
   treat those fields as suspect telemetry rather than a scientific block.
   Sample utilization/power continuously inside one future canary or training
   node and bind the sampling window to the hot loop; do not enlarge the
   generic runner.
5. Keep the R0036 scorer traversal that raised matched utilization from 18.3%
   to 98.1%. That is the demonstrated performance pattern for scale work.

## Scheduling

The practical queue is:

1. duplicate-controlled rescore while graph implementation proceeds;
2. bounded candidate-quality diagnostic and canonical graph build;
3. 30M sampler-law factorial as the first overnight queue;
4. nested scale-geometry rescore whenever it is ready and the GPU would
   otherwise be idle;
5. 60M canonical rung, followed adaptively by 120M or a bisection rung.

Do not wait for review to launch an already preregistered independent job, but
do not let a downstream claim consume an unreviewed capability. Do not issue
placeholder round files: publish each round only when its implementation
commit, exact inputs, queue, estimates, and acceptance rule are executable.

## Result/review publication closure

R0038 and R0039 queues had terminated successfully, but the runner conversation
stopped before writing their durable result files. Roundwatch correctly had
nothing to send to the reviewer; it does not synthesize scientific results
from queue terminals. The missing results were reconstructed from immutable
receipts and pushed in commit `4a9afd3...`. The independent watcher then
published accepted R0039 and R0038 reviews in commits `2a7cbe7...` and
`454faa3...`.

For future work, “queue terminal” is not a completed handoff. Before the runner
moves to another implementation, it must write and push the result and confirm
that Roundwatch has emitted `review.requested`. This is an agent checklist item,
not another launch gate or runner feature.
