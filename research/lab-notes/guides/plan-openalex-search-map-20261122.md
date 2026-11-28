# Plan: a searchable OpenAlex map on 18.27M works (Lance against our own centroid search)

Written 2026-11-22. **Approved by the owner and started the same day.** For an executing agent.

**Why.** OpenAlex has no pictures, so the hunt-style world of containers you fly through does not carry over. The owner wants to try search as the way in: type a question, see the matching papers and where they sit on the map. Before building that for all 125M searchable works, this plan measures the pieces on the 18.27M sample already on disk, and prices the two ways of serving it.

**What the owner should be able to decide at the end.**
1. Whether to serve search from a Lance table or from our own centroid files, with recall, latency and bytes for each on OpenAlex.
2. How small the server can be, from the measured cost of encoding one query and answering it.
3. Whether the dataset's own labels (26 fields, 245 subfields, about 4,500 topics) work as the visible regions of the map.
4. What hosting 125M would cost a month, with every figure scaled from a measurement here.
5. Whether to go to 125M.

**What exists and what does not.**

| | State |
| --- | --- |
| Vectors | 24.26M works × 768 (DenseOn, half precision) at `gsv:/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy`; the 18,273,675-row population is Q19's (`q25/openalex/rows.i64.npy`) |
| What was embedded | title plus abstract, with the `document: ` prompt (`export.json`). Queries need the `query: ` prompt. Only titles are local, not abstracts |
| Labels and titles | `candidate-pool/metadata/*.parquet`: title, doi, year, type, field, subfield, topic |
| Map | the chain c20-18-15 from Q25 (95.4 / 85.1 / 69.7 / 42.7 / 24.0). Centroid positions, parents and each row's 15 nearest centroids are kept; the row positions were deleted in the 2026-11-22 cleanup and take about 25 CPU-minutes to rebuild |
| Queries and truth | 4,096 development queries with exact neighbors (`q25/openalex/`) |
| Named places | 109 places at the 150 level with names (`l/l3/openalex/places.json`) |
| A world to fly, tiles, or any viewer | **none.** This plan builds a small search-and-map prototype, not a hunt world |

## Steps

Code in `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/`. Outputs in `gsv:/data2/latent-basemap-research/openalex-search-20261122/`. Records in `latent-labs/research/campaigns/openalex-search-20261122/`.

### S0. Inputs and disk (minutes)

Record free space and forecast every output. Rebuild the chain's row positions from the kept Q25 artifacts and check the rebuilt map reproduces Q25's chain scores within 0.1 point before anything is built on it.

### S1. The Lance table

One table, 18,273,675 rows: id, title, doi, year, type, field, subfield, topic, the vector (half precision), map position x, y, z, and the row's nearest finest centroid.

- Vector index: `IVF_PQ` with LanceDB defaults, as a customer would build it; and a second one with our 2^15 centroids passed in as partitions (rescaled to the mean of their members, which the trainers benchmark showed is required).
- Scalar indexes on field, subfield, topic and year.
- A full-text index on title.
- Record build time, CPU, memory and bytes for each.

### S2. The query encoder

DenseOn is 149M parameters (596 MB) and has to run somewhere for typed queries.

- Time one query on the CPU at 1, 4 and 8 threads, for queries of about 5, 20 and 60 tokens, with the `query: ` prompt: median and 95th percentile, and resident memory. Also once on the GPU for reference.
- Sanity check that typed queries land in the right place: for 500 works, use the title as a query and report how often that work is in the top 10 and top 100 (the stored vector is title plus abstract, so this will not be 100%).

### S3. Search through Lance

Three kinds of query, each reported with recall, median and 95th-percentile latency (warm and cold), and bytes read:

1. **By example** (no encoder): the 4,096 development vectors against exact truth, recall at 10 and 100, over probe counts and rerank factors.
2. **Typed, with a free relevance proxy:** each of the 245 subfield names and a sample of 500 topic names as the query text; score the share of the top 10 and top 100 results carrying that label, against the same share for a random paper's neighbors. No hand labelling.
3. **Filtered:** the same queries restricted to a field, to a subfield, and to a year range, with prefiltering.

Also: keyword search on titles alone, and keyword-then-neighbors (find a paper by title words, then its nearest neighbors), since that path needs no encoder.

### S4. Our own centroid search

Static files only, as a browser would use them.

- Files: the existing lookup for the 2^20 centroids, plus each centroid's works stored together (compressed codes and ids), readable by byte range.
- A query opens its nearest N centroids, scores their works from the codes, and reranks the best with the stored vectors.
- Measure recall at 10 and 100 against exact truth for N from 4 to 128, with the number of range requests, bytes fetched and time, both locally and over HTTP range requests from the LAN server so the network round trips are counted.
- Same three query kinds as S3 where they apply. Filtering by label has to be done after fetching; report what that costs.

### S5. The map layer and a small prototype

- **Labels as regions.** For each field and subfield: where it sits on the map, how spread out it is, and how pure its region is (the share of map cells where it is the largest label, and its share inside them). This says whether 26 coloured regions with 245 named sub-regions read as a map.
- **Prototype**, served on the LAN: a search box, field and subfield filters, a result list, and the map as a point cloud of a 2M-work sample coloured by field with the results highlighted. Typed queries go to a small local service (the encoder plus Lance). Clicking a paper shows its neighbors with no encoder call.
- The map positions are 3D. Also draw a 2D version (a UMAP of the 2^15 centroids in 2D with the same chain rule) and say which reads better for search results; score both with the wider score so the 2D cost is known.
- Checked in a real browser at desktop and phone widths.

### S5b. Clusters for the follow-up (preparation only)

The owner's follow-up (see the last section) needs clusters to navigate, with something to put on their signs. This step prepares the data for it and builds no interface.

- **Containers and sub-containers on the OpenAlex map,** cut the way E3 found works (`research/campaigns/hunt-tiles-20261122/e3-c18-cuts.md`): over small map regions built from the finest centroids, on a 3D neighbour graph weighted by vector similarity, with map-aware balancing; then 3D k-means inside each container. Targets about 150 and about 2,000. Score them with E3's measures (fill, one-piece share, home, true-15).
- **What each one contains, from the labels:** for every container and sub-container, its share by field, subfield and topic; the majority label at each level and how dominant it is; year spread; size. From these, a sign for each: the majority subfield or topic when one dominates, otherwise the two or three largest. No language-model calls.
- **How well the labels and the clusters agree:** how many containers are mostly one field, how many subfields are mostly inside one container, and which fields are split across many.
- Stored as columns on the Lance table (container, sub-container) and as one small JSON per level, so search results can be counted per cluster.

### S6. The cost table

Scale every measured size by 125,130,657 / 18,273,675 and state it. Then three ways to host, each with storage, what must stay running, and a monthly figure with its assumptions written beside it:

1. This machine behind a tunnel.
2. A Lance table on R2 with one small server (encoder plus Lance), sized from S2 and S3.
3. Static files on R2 with our centroid search and search-by-example only, no encoder.

### Report and gate

One page per step, then a report with: the S3 and S4 numbers side by side; the encoder timing; the label-region result; the cost table; what was not measured. **Stop for the owner** before any 125M work or any public hosting.

## Follow-up direction (owner, 2026-11-22; not part of this plan)

After this plan, a separate piece of work explores visual navigation of text data, in the spirit of the hunt prototype:

- **Clusters you fly among, with signs,** as in the hunt prototype, but with no thumbnails. Colour carries field or subfield, and cluster shells are transparent so the shapes inside show.
- **Search as a guide, not an answer box.** A query highlights the clusters that hold results and flies you to them quickly. The comparison the owner made is GPS in a car.
- **The question it asks:** whether a person builds spatial familiarity with the collection by navigating it, as with a memory palace.

This plan feeds it in three ways: the search service (S3), the label-region reading (S5), and the clusters with label-based signs (S5b). The small prototype in S5 is a search-and-map page for measurement, not that experience.

## Limits

- **Disk:** 45 GiB new (the Lance copy of the vectors is 28 GB), keeping 150 GiB free on `/data2` (248 today). The Lance table can be deleted afterwards; it rebuilds from the existing array in minutes.
- **GPU:** 1 stage-hour, through the lease with the fail-closed wait and the 26 GiB cap.
- **CPU:** 40 core-hours.
- **Money and network:** none spent; nothing uploaded or published; the prototype is LAN only.
- Development queries only. Local commits by path, no push.

## Not known going in

- How long DenseOn takes per query on a CPU. No figure is published.
- Whether Lance's approximate row assignment hurts at 768 dimensions here as it did on the image data; S1 records the share of rows in their nearest partition.
- How typed queries behave against vectors made from title plus abstract. S2's check and S3's label proxy are the two readings of that.
- Nothing here measures 125M. The cost table is a scaling, and query latency at 125M may not scale the same way.

## Prompt for the executing agent

```text
Run the plan at
/home/enjalot/code/latent-labs/guides/plan-openalex-search-map-20261122.md
steps S0 to S6, then stop at its gate.

Read first: that plan; q25-learning.md (OpenAlex section), q19-learning.md
and i1-learning.md in latent-labs/research/campaigns/basemap-ruler-20261109/;
g12-report.md, p0-learning.md, p3-learning.md, p5-learning.md and
trainers-learning.md in research/campaigns/lance-maps-20261119/ (what a Lance
index exposes, exact assignment, rescaling centroids, search method).

Reuse the Lance environment's package versions (pylance 14.0.3, lancedb
0.41.0) in a new environment under the output folder; do not modify an
existing environment. Inputs under /data/openalex-denseon and
/data2/latent-basemap-research/ruler-20261109 are read-only.

Limits: 45 GiB new keeping 150 GiB free on /data2, 1 GPU-stage hour, 40
CPU-core hours, no money, nothing uploaded. GPU through the lease with the
fail-closed wait and the 26 GiB cap; long jobs through systemd-run --user;
stop and report at under 1 GB of GPU memory free while allocating or on any
nvidia_uvm, soft lockup or general protection kernel line.

Take latency measurements on a quiet machine, repeated, with the background
load recorded. Persist per-query results. Write a page as each step ends.
Stop at the gate and report the S3 and S4 numbers side by side, the encoder
timing, the label-region result and the cost table.
```
