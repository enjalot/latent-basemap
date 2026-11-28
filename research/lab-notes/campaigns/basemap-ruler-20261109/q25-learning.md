# Q25: a network trained on the finest centroids

**Why.** The working builds position only the 32,768 coarsest centroids with a network and place every finer level among its parents (the chain). Q25 trains T2's network on the finest level's centroids themselves and positions that level directly, with no chain. **Replaces the chain** if within 1 point of it at 15, 100, 400 and 2,000 neighbors on a space; **beats it** if also not below at 10,000 and at the share at 1%. Plan: `latent-labs/guides/plan-q25-finest-centroid-network-20261120.md`; definition in the L4 table of the ruler plan.

**Result (completed 2026-11-22 12:14 PM Eastern).** On none of the three spaces does one network over the finest centroids replace the chain. It holds 15 neighbors on MiniLM and MONET (−0.2, 0.0; OpenAlex −1.7) but loses 4 to 24 points at 100 and 400 (MiniLM −16.9 / −24.0, MONET −4.9 / −8.9, OpenAlex −11.4 / −10.1). **It beats the chain where the chain is weakest** on all three: +3.2 / +4.9 / +3.3 at 10,000 and +2.8 / +3.5 / +4.4 in the share at 0.1%; on OpenAlex also at 2,000 (+2.9; MiniLM −12.7, MONET −4.2). Against the flat finest file under the row-trained network it is better at every depth from 100 on, on every space. One seed (42).

**Run.** Started 2026-11-20 4:27 PM Eastern, the machine to itself apart from the owner's recall-api until 2026-11-21; paused 9:28 AM 2026-11-21 to 1:21 AM 2026-11-22 for the centroid-trainer benchmark, then shared three ways. Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/q25.py` (fit, positions, placement and scores through `t2.graph`, `t2.fit`, `j1.cell`, `j1.levels` and `l1.score`, with folders pointed at `q25/`), `q25_report.py` (paired tables). Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/q25/` (training rows, graph, model, positions `tops/q25.npy`, maps, scores; GPU ledger `q25/gpu-ledger.md`). The Lance arm is on `latent-labs/research/campaigns/lance-maps-20261119/q25-lance-learning.md`.

**Recipe.** T2's: width 2048, 3D, seed 42, 650,874 updates, the same rank policy; training rows = the level's unit centroids; their own exact 15-NN fuzzy graph. **One seed (42).** Rows placed from each build's saved 15 nearest finest centroids by micro_source10 (radius 0.45), queries through the build's d50 lookup; no new search over the rows. The placement path was proven first by reproducing the flat 2^21 layer exactly on a 262,144-row block, and the fit path on a 262,144-centroid slice (2,000 updates).

## MiniLM 84.7M (2^21 = 2,097,152 centroids)

Fit: graph 140 GPU-s (46.5M edges); fit 9,909 s (2.75 GPU-hours, 66 updates/s, peak 8.5 GiB); positions 1 min CPU; placement of 84.7M rows 866 s at 12 processes; score 556 GPU-s. Model `q25/t2/minilm21/fits/minilm21-n2097152-w2048-d3-s42/model-u650874.pt`.

Wider score (outside queries, 2,890; paired 95% intervals):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| working chain c21-18-15 (N6 top) | 97.5 | 88.9 | 76.6 | 57.6 | 33.6 | 16.0 | 19.7 | 9.4 |
| flat 2^21 under the row-trained network | 97.1 | 68.2 | 45.7 | 37.8 | 32.4 | 18.7 | 22.5 | 9.8 |
| the row-trained network alone | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 | 21.4 | 25.0 | 0.3 |
| G5: flat 2^21 under the 2^18-centroid network | 97.1 | 68.0 | 46.4 | 38.9 | 33.5 | | | |
| G5: chain 21-18 on G5's 2^18 | 97.4 | 88.9 | 74.7 | 49.2 | 37.0 | | | |
| **Q25: flat 2^21 under the 2^21-centroid network** | 97.2 | 72.0 | 52.7 | 44.9 | 36.7 | 18.8 | 20.3 | 9.5 |
| &nbsp; − working chain | −0.2 ± 0.2 | **−16.9 ± 0.7** | **−24.0 ± 0.8** | **−12.7 ± 0.7** | +3.2 ± 0.5 | +2.8 ± 0.2 | +0.7 ± 0.2 | +0.1 ± 0.3 |
| &nbsp; − flat 2^21 (row network) | +0.1 ± 0.2 | +3.7 ± 0.7 | +6.9 ± 0.8 | +7.1 ± 0.7 | +4.3 ± 0.5 | +0.1 ± 0.2 | −2.2 ± 0.2 | −0.3 ± 0.3 |
| &nbsp; − network alone | +55.9 ± 1.1 | +31.0 ± 1.0 | +12.1 ± 0.9 | +5.7 ± 0.8 | +0.9 ± 0.6 | −2.6 ± 0.3 | −4.6 ± 0.3 | +9.2 ± 0.4 |

Per-level error of the 2^21 level (4,096 sampled centroids; share of their k nearest positions in their true top 0.1% of the level):

| Positions of 2^21 | k = 15 | 100 | 400 | 2,000 |
| --- | ---: | ---: | ---: | ---: |
| row-trained network (N6) | 49.1 | 46.6 | 41.3 | 27.2 |
| G5's 2^18 network | 49.3 | 46.6 | 40.7 | 25.1 |
| **Q25 network** | 61.5 | 56.9 | **47.3** | 27.2 |
| chain 21-18-15 | **90.2** | **63.8** | 37.3 | |

- **One network does not replace the chain on MiniLM.** It keeps 15 (−0.2) and gains at 10,000 (+3.2) and in the share at 0.1% (+2.8), but loses 17 at 100, 24 at 400 and 13 at 2,000.
- **Training on the level it places helps that level**, as G5 found at 2^18: per-level error at 15 rises from 49 to 61.5 and at 400 from 41 to 47 (above the chain's 37). But the chain's local order is far better (90 at 15): placing each centroid among its 15 nearest parents is still what makes 100 to 2,000 neighbors.
- Q25 beats the flat file under the row network at every depth from 100 on (+3.7 to +7.1) and is the best MiniLM map at 10,000 except G5's chain (37.0).

## MONET 69.7M (2^20 = 1,048,576 centroids)

Fit: graph 67 GPU-s (23.8M edges); fit 10,301 s (2.86 GPU-hours, 63 updates/s); placement of 69.7M rows 23 min at 12 processes; score 254 GPU-s for the map pass. Model `q25/t2/monet20/fits/monet20-n1048576-w2048-d3-s42/model-u650874.pt`.

Wider score (all 4,096 queries; paired 95% intervals):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | share 0.1% | share 1% | B15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| working chain c20-18-15 (H2 network top) | 99.4 | 97.2 | 91.4 | 81.7 | 64.7 | 39.9 | 36.2 | 11.3 |
| flat 2^20 under the row-trained network | 99.4 | 90.6 | 79.3 | 74.5 | 68.5 | 43.7 | 37.9 | 12.6 |
| the row-trained network alone | 77.3 | 77.4 | 77.1 | 76.0 | 71.2 | 46.2 | 39.0 | 1.3 |
| **Q25: flat 2^20 under the 2^20-centroid network** | 99.4 | 92.2 | 82.5 | 77.5 | 69.6 | 43.4 | 37.2 | 12.7 |
| &nbsp; − working chain | +0.0 ± 0.1 | **−4.9 ± 0.4** | **−8.9 ± 0.6** | **−4.2 ± 0.6** | +4.9 ± 0.5 | +3.5 ± 0.3 | +1.0 ± 0.3 | +1.3 ± 0.3 |
| &nbsp; − flat 2^20 (row network) | +0.0 ± 0.1 | +1.6 ± 0.4 | +3.2 ± 0.6 | +3.0 ± 0.5 | +1.1 ± 0.4 | −0.4 ± 0.3 | −0.6 ± 0.2 | +0.0 ± 0.3 |
| &nbsp; − network alone | +22.1 ± 0.9 | +14.8 ± 0.7 | +5.4 ± 0.7 | +1.5 ± 0.6 | −1.6 ± 0.5 | −2.8 ± 0.4 | −1.7 ± 0.3 | +11.3 ± 0.4 |

Per-level error of the 2^20 level:

| Positions of 2^20 | k = 15 | 100 | 400 | 2,000 |
| --- | ---: | ---: | ---: | ---: |
| row-trained network | 79.9 | 76.2 | 65.1 | |
| **Q25 network** | 84.6 | **79.1** | **65.9** | 30.9 |
| chain 20-18-15 | **94.0** | 72.8 | 56.7 | 27.4 |

- **One network does not replace the chain on MONET either**, though the gap is a third of MiniLM's: −4.9 at 100, −8.9 at 400, −4.2 at 2,000. It does beat the chain where the chain is weakest: +4.9 at 10,000, +3.5 in the share at 0.1% and +1.0 at 1% over the chain, with 15 and B15 unchanged.
- It is above the flat file under the row network at every depth from 100 (+1.6 to +3.2) and keeps 98% of the network alone's far range.

## OpenAlex 18.27M (Q19's 2^20 = 1,048,576 centroids)

Owner decision 2026-11-21: the chain c20-18-15 (Q22's construction; the N6 OpenAlex network positions a 2^15 level, 2^18 placed among its 15 nearest 2^15 parents, 2^20 among its 15 nearest 2^18, micro_source10 radius 0.45), the flat 2^20 under the row network and the network alone (Q19's own maps) and Q25, all on Q19's 18,273,675 rows, 4,096 dev queries and d50 query lookup.

Fit: graph 66 GPU-s (25.7M edges); Q25 fit 11,217 s (3.12 GPU-hours lease-held, resumed from the pre-pause checkpoint at update 2,658; 60 updates/s with the GPU shared). Chain: the 2^15 level is spherical e-means on 2M of T2's 6M OpenAlex training rows, 5 epochs (66 GPU-s; the ledger note says "6M training rows", the code draws 2M of them); parents 14 GPU-s. Placement and score per map about 25 to 32 min wall at 12 processes, CPU only. Model `q25/t2/openalex20/fits/openalex20-n1048576-w2048-d3-s42/model-u650874.pt`; chain world `q25/openalex-chain/world.npz`; tables `q25/openalex/table.json`.

Wider score and topic agreement (share of the 15 / 250 / 2,000 map neighbors with the query's field, subfield or topic); shares are Q19's R0.1% / R1% columns (rank retention as `basemap.ruler.score` defines it, not the L1 share column of the tables above); paired 95% intervals over the queries (15 queries without labels are dropped from the agreement columns):

| Map | 15 | 100 | 400 | 2,000 | 10,000 | R0.1% | R1% | B15 | field 15 | 250 | 2,000 | subfield 15 | 250 | 2,000 | topic 15 | 250 | 2,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chain c20-18-15 (N6 top) | 95.4 | 85.1 | 69.7 | 42.7 | 24.0 | 67.3 | 79.2 | 15.2 | 55.9 | 51.4 | 46.3 | 39.1 | 33.2 | 25.7 | 30.7 | 24.5 | 15.9 |
| flat 2^20 under the row network (Q19) | 92.8 | 67.7 | 51.5 | 40.6 | 26.6 | 69.8 | 81.8 | 15.2 | 55.6 | 49.1 | 46.7 | 38.4 | 29.3 | 25.7 | 30.0 | 19.4 | 15.2 |
| the row-trained network alone (Q19) | 47.8 | 47.2 | 46.0 | 41.4 | 29.1 | 69.5 | 83.4 | 1.1 | 48.6 | 48.2 | 47.3 | 27.7 | 27.4 | 25.8 | 17.4 | 17.0 | 15.0 |
| **Q25: flat 2^20 under the 2^20-centroid network** | 93.7 | 73.7 | 59.5 | 45.6 | 27.2 | 71.8 | 81.2 | 15.1 | 55.7 | 50.7 | 47.6 | 38.8 | 31.8 | 27.6 | 30.3 | 22.8 | 17.9 |
| &nbsp; − chain | **−1.7 ± 0.3** | **−11.4 ± 0.5** | **−10.1 ± 0.6** | +2.9 ± 0.5 | +3.3 ± 0.2 | +4.4 ± 0.5 | +2.0 ± 0.5 | −0.1 ± 0.2 | −0.2 ± 0.3 | −0.7 ± 0.4 | +1.3 ± 0.4 | −0.3 ± 0.3 | −1.5 ± 0.4 | +1.9 ± 0.4 | −0.4 ± 0.3 | −1.7 ± 0.4 | +2.0 ± 0.4 |
| &nbsp; − flat 2^20 (row network) | +0.9 ± 0.3 | +6.0 ± 0.6 | +8.0 ± 0.6 | +5.0 ± 0.4 | +0.7 ± 0.2 | +1.9 ± 0.5 | −0.7 ± 0.5 | −0.1 ± 0.2 | +0.2 ± 0.3 | +1.6 ± 0.4 | +0.9 ± 0.4 | +0.3 ± 0.3 | +2.5 ± 0.4 | +1.9 ± 0.4 | +0.3 ± 0.3 | +3.4 ± 0.4 | +2.7 ± 0.3 |
| &nbsp; − network alone | +45.9 ± 0.9 | +26.4 ± 0.8 | +13.5 ± 0.7 | +4.2 ± 0.6 | −1.9 ± 0.3 | +2.2 ± 0.8 | −2.2 ± 0.7 | +14.0 ± 0.4 | +7.1 ± 0.8 | +2.5 ± 0.6 | +0.4 ± 0.5 | +11.0 ± 0.8 | +4.4 ± 0.6 | +1.8 ± 0.5 | +12.9 ± 0.8 | +5.8 ± 0.6 | +2.8 ± 0.5 |
| chain − flat 2^20 (Q22's gain, for reference) | +2.6 ± 0.3 | +17.4 ± 0.7 | +18.1 ± 0.7 | +2.1 ± 0.4 | −2.6 ± 0.2 | −2.5 ± 0.5 | −2.7 ± 0.5 | +0.0 ± 0.2 | +0.4 ± 0.3 | +2.3 ± 0.4 | −0.4 ± 0.4 | +0.7 ± 0.3 | +4.0 ± 0.5 | +0.0 ± 0.4 | +0.7 ± 0.3 | +5.1 ± 0.5 | +0.7 ± 0.3 |

The L1-style share at 0.1% (18,274 neighbors) was not computed for OpenAlex; 10,000 is the deepest wider-score column.

Per-level error of the 2^20 level (4,096 sampled centroids; share of their k nearest positions in their true top 0.1% of the level):

| Positions of 2^20 | k = 15 | 100 | 400 | 2,000 |
| --- | ---: | ---: | ---: | ---: |
| row-trained network (N6, Q19's flat file) | 53.3 | 48.1 | 37.9 | **19.0** |
| **Q25 network** | 66.3 | **56.9** | **41.0** | 18.7 |
| chain 20-18-15 | **81.4** | 51.4 | 32.9 | 15.8 |

- **One network does not replace the chain on OpenAlex**: −1.7 at 15, −11.4 at 100, −10.1 at 400. **It beats the chain from 2,000 on**: +2.9 at 2,000, +3.3 at 10,000, +4.4 and +2.0 in the two shares, with B15 unchanged. This is the only space where Q25 is ahead of the chain at 2,000.
- **Topic agreement follows the same split**: at 15 neighbors all three maps with a local step are within 0.4 at every level; at 250 the chain leads Q25 by 0.7 (field), 1.5 (subfield), 1.7 (topic); at 2,000 Q25 leads the chain by 1.3, 1.9 and 2.0 and is the best map at the subfield and topic level (27.6, 17.9).
- Q25 is above the flat file under the row network at every depth from 15 (+0.9 to +8.0) and at every agreement level from 250 on, so training on the level it places helps here as on MiniLM and MONET. The chain's local order at the level is again far better (81.4 at 15).

**How the 18.27M relates to the corpus** (CPU, from the read-only manifests under `gsv:/data/openalex-denseon/20261012T073823Z/`; `q25/openalex-corpus/corpus.json`):

- The corpus has 203,725,202 works, 125,130,657 searchable. Q19's 18,273,675 rows are **14.6% of the searchable works**.
- All of them come from the **uniform priority pool** (23,999,693 qualified rows of the 24M pool role; the 24.26M candidate set also holds 250,000 reference and 10,000 query rows). Their pool positions run from 2,000,005 to the end (median 13.87M): **49.4% fall in the first 12M**, the prefix that is the existing uniform 12M control, and **48.0% (8,773,931) are among the 12M cluster-aware candidates**. So the 18.27M is a uniform sample, not a cluster-aware selection; the cluster-aware selections are still pending in the manifest.
- **Fields match the pool exactly** (largest gap 0.008 points: Medicine 17.15% against 17.14%, Engineering 13.84%, Social Sciences 11.16%, Computer Science 7.24%). The field of the full corpus is not local (only parquet footers with column statistics are on gsv), so no corpus-wide field comparison.
- **Years match the pool but not the corpus.** Against all 203.7M works (the year statistics on gsv cover all rows, not only the searchable ones), the sample is older: before 2000 17.6% against 12.3%, 2000-09 17.9% against 12.3%, 2010-19 34.4% against 26.7%, 2020 on 30.1% against 48.7%. Recent works are under-represented by 19 points; part of that may be the searchable filter, which the local statistics cannot separate.

## Summary across spaces

| Space | Q25 − chain at 15 / 100 / 400 / 2,000 / 10,000 | share 0.1% | Replaces? | Beats in the far range? |
| --- | --- | ---: | --- | --- |
| MiniLM 84.7M (2^21) | −0.2 / −16.9 / −24.0 / −12.7 / +3.2 | +2.8 | no | at 10,000 and the share only |
| MONET 69.7M (2^20) | 0.0 / −4.9 / −8.9 / −4.2 / +4.9 | +3.5 | no | at 10,000 and both shares |
| OpenAlex 18.27M (2^20) | −1.7 / −11.4 / −10.1 / +2.9 / +3.3 | +4.4 (R0.1%) | no | from 2,000 on, and in topic agreement at 2,000 |

**What this changes.** The chain stays the working construction for 15 to 400 neighbors. A network trained on the finest level is the better source of far-range order (10,000 neighbors and the shares) on all three spaces, which points to a combined map rather than a replacement: chain positions locally, the finest-level network's frame at large scales. That combination is not tested here. Lance arm and its recipe changes: `research/campaigns/lance-maps-20261119/q25-lance-learning.md`.

**Resources.** GPU 19.87 h of 24 (fits 2.75 + 2.86 + 2.94 + 2.75 + 3.12 h full; short fits, B3 and seed fits 4.4 h; graphs, scores, e-means, parents and UMAP the rest; failures and the aborted OpenAlex start included). CPU about 58 core-h of 60 (16 units). New storage about 26 GB of 30 (`q25/` 19 GB; Lance-side maps about 7 GB). `/data2` 201 GiB free at the end. Nothing dropped from the plan.
