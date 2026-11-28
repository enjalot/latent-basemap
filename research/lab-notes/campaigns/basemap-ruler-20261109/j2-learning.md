# J2: EVoC with e-means

**Why.** e-means covers every point and has no notion of a place. EVoC finds places that survive a new seed and leaves the rest as noise: Q8 and Q14 left 35 to 66% of mass as noise over centroids. J2 asks why the noise is so high, whether cores can anchor a partition that covers everything, and whether that partition is more stable than Leiden's.

**Setup.**
- **Spaces and units:** MiniLM 84.7M, MONET 69.7M and OpenAlex 18,273,675, with Q10's centroids (one per 500 rows: 169,349, 139,446 and 36,547) as the common unit and Q10's similarity-weighted 15-NN graph among them.
- **OpenAlex's stream is new.** Q10's OpenAlex stream was computed over Q3's 18,273,679 rows, four of them below MIN_ROW, and with F4's queries. J2 recomputes it on Q19's rows with R1's dev queries: Q19's exact true 15, and a GPU pass counting each query's top-0.1% rows per centroid.
- **EVoC 0.3.2, three seeds per arm:**
  - **q10cap:** Q10's centroids, copies round(mass / median mass) capped at 8. This is Q14's rule and the reference.
  - **q10unc:** the same with no cap.
  - **c8192unc, c32768unc:** 2^13 and 2^15 e-means centroids, fitted on each population (3 epochs, spherical), with uncapped copies. Masses come from a uniform 8M sample. A Q10 centroid takes its nearest such centroid's label.
  - **raw2m:** 2M uniform raw rows. A Q10 centroid takes the majority label of its sampled rows, with noise rows voting as noise.
  - **raw8m was not run.** On OpenAlex its first seed reached 68 GB resident after 19 minutes and left 3 GB free beside G3's fit and J1's placements, and the OOM killer ended it. It was skipped on the other two spaces.
- **Noise share** is measured by population mass on Q10's centroids. **Core ARI** is between seeds over centroids that are core in both.
- **Completion,** per target of about 150 and about 2,048. The core set is the (arm, layer) whose mean cluster count is within a factor of 1.5 of the target and whose mean core ARI is at least 0.8, holding the most mass in cores. Three ways, per seed:
  - **nearest core:** the core with the nearest mass-weighted mean;
  - **spread:** multi-source Dijkstra on Q10's graph with weight 1 − similarity, so the first label to arrive wins;
  - **seeded Leiden:** leidenalg CPM over Q10's graph from the core labels, with cores fixed and noise starting as singletons, at Q10's resolution for the target, then F4's balance rule.
- **Scores:** Q10's true-15 and top-0.1% shares, sizes, Gini, seed ARI of the whole partition and of its core part, and field and subfield purity on OpenAlex. Comparisons are Q10's two Leiden seeds and mass-weighted k-means refitted over the same centroids, all scored on the same stream.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/j2.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/j/j2/<space>/`: `noise-table.json`, `complete.json`, `score.json`, `noise.json`, `nesting.json`.

## Why so much noise

Share of population mass left as noise, mean over three seeds, with mean core ARI in brackets, at the layer nearest each target:

| Space | Arm | Near 150 | Near 2,048 |
| --- | --- | --- | --- |
| OpenAlex | Q10 capped | 129–228 clusters: 47% (0.78) | 1,700: 51% (0.88) |
| | Q10 uncapped | 96–197: 48% (0.78) | 1,695: 50% (0.88) |
| | 2^13, uncapped | 109–132: **43%** (0.83) | (finest layer 358) |
| | 2^15, uncapped | 101–236: 49% (0.77) | 1,314: 52% (0.88) |
| | 2M raw rows | 104–128: 78% (0.97) | 1,122–1,910: 87% (0.98) |
| MONET | Q10 capped | 109: 50% (0.80) | 2,104: 43% (0.83) |
| | Q10 uncapped | 108: 50% (0.78) | 2,150: **43%** (0.82) |
| | 2^13, uncapped | 191: **32%** (0.83) | (finest 485) |
| | 2^15, uncapped | 207: 40% (0.87) | 1,695: 43% (0.91) |
| | 2M raw rows | 280: 58% (0.82) | 2,658: 65% (0.97) |
| MiniLM | Q10 capped | 286: 58% (0.90) | 2,728: **53%** (0.83) |
| | Q10 uncapped | 225: 58% (0.90) | 2,466: 53% (0.84) |
| | 2^13, uncapped | 120: **45%** (0.93) | (finest 323) |
| | 2^15, uncapped | 122: 54% (0.90) | 1,149: 57% (0.95) |
| | 2M raw rows | 155: 82% (0.95) | 1,467: 90% (0.97) |

- **The cap is not the cause.** Uncapped copies leave the same noise as capped ones, within 1 point at every layer in all three spaces.
- **Flattening by e-means is not the cause either.** Raw rows, which keep the data's own density, leave much more as noise: 58 to 90% at these layers, up to 98% at the finest. Their cores are the most stable of any arm (ARI 0.94 to 0.98).
- **Coarser units leave less noise.** 2^13 centroids leave 32 to 45% near 150, against 47 to 58% for Q10's centroids. A coarse unit averages over the gaps between dense regions.
- **So the noise is a property of the data at the scale EVoC looks at.** About half of each collection does not sit in a region dense enough to survive a new seed.

## Completing the partition

Seed means. ARI whole is over every live centroid; ARI core is over centroids that are core in both seeds.

| Space | Target | Partition | Containers | True-15 share | Top-0.1% share | Gini | ARI whole | ARI core |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex | 150 | nearest core | 121 | 74.8 | 42.1 | 0.27 | 0.55 | 0.83 |
| | | spread | 121 | 74.1 | 40.0 | 0.30 | 0.49 | 0.83 |
| | | seeded Leiden | 152 | 75.1 | 40.0 | 0.25 | 0.57 | 0.81 |
| | | Q10 Leiden | 163 | **75.4** | 40.3 | 0.24 | **0.68** | |
| | | Q10 k-means | 150 | 73.1 | 40.1 | 0.20 | 0.50 | |
| | 2,048 | nearest core | 1,695 | 63.7 | 17.7 | 0.30 | 0.55 | 0.88 |
| | | spread | 1,695 | 63.5 | 17.2 | 0.32 | 0.49 | 0.88 |
| | | seeded Leiden | 2,166 | 63.0 | 16.1 | 0.28 | 0.61 | 0.85 |
| | | Q10 Leiden | 2,035 | **63.9** | 17.3 | 0.27 | **0.78** | |
| | | Q10 k-means | 2,048 | 62.7 | 16.6 | 0.30 | 0.39 | |
| MONET | 150 | nearest core | 191 | 86.1 | 62.9 | 0.28 | 0.56 | 0.83 |
| | | spread | 191 | 86.5 | 62.2 | 0.30 | 0.52 | 0.83 |
| | | seeded Leiden | 219 | 87.2 | 63.3 | 0.25 | 0.54 | 0.78 |
| | | Q10 Leiden | 160 | **88.6** | 66.6 | 0.28 | **0.66** | |
| | | Q10 k-means | 150 | 86.8 | 65.5 | 0.22 | 0.58 | |
| | 2,048 | nearest core | 2,150 | 77.1 | 30.6 | 0.30 | 0.50 | 0.82 |
| | | spread | 2,150 | 77.3 | 29.8 | 0.32 | 0.45 | 0.82 |
| | | seeded Leiden | 2,605 | 76.8 | 26.5 | 0.28 | 0.56 | 0.78 |
| | | Q10 Leiden | 2,181 | **78.9** | 32.0 | 0.28 | **0.79** | |
| | | Q10 k-means | 2,048 | 77.9 | 34.5 | 0.29 | 0.56 | |
| MiniLM | 150 | nearest core | 120 | 70.7 | 38.8 | 0.24 | 0.66 | 0.93 |
| | | spread | 120 | 69.6 | 36.2 | 0.27 | 0.61 | 0.93 |
| | | seeded Leiden | 134 | 72.6 | 38.0 | 0.27 | 0.67 | 0.92 |
| | | Q10 Leiden | 157 | **72.8** | 36.2 | 0.28 | **0.73** | |
| | | Q10 k-means | 150 | 68.3 | 37.1 | 0.19 | 0.58 | |
| | 2,048 | nearest core | 2,728 | 54.7 | 11.4 | 0.32 | 0.41 | 0.83 |
| | | spread | 2,728 | 54.5 | 10.7 | 0.34 | 0.35 | 0.83 |
| | | seeded Leiden | 2,905 | 57.7 | 11.5 | 0.27 | 0.60 | 0.77 |
| | | Q10 Leiden | 1,864 | **61.9** | 15.7 | 0.27 | **0.89** | |
| | | Q10 k-means | 2,048 | 58.4 | 14.7 | 0.25 | 0.61 | |

OpenAlex purity (field / subfield): near 150, nearest core is at 50.9 / 23.8 and seeded Leiden at 51.1 / 24.3, against Leiden's 50.7 / 24.3. Near 2,048 the figures are 58.0 / 36.9, 58.7 / 38.2 and 58.5 / 38.3.

- **The decision line is not met anywhere.** The plan asked for whole-partition seed ARI of at least 0.8 and a true-15 share within 1 point of Leiden.
  - **No completed partition reaches 0.8 in any space.** They span 0.35 to 0.67, and every one is below Leiden's own 0.66 to 0.89.
  - **On true-15 share,** seeded Leiden and nearest core are within 1 point of Leiden on OpenAlex at both targets, and seeded Leiden on MiniLM near 150. They are 1.4 to 2.4 points behind on MONET, and 4 to 7 points behind on MiniLM near 2,048.
- **The cores are stable; the completion is not.** The core part keeps ARI 0.77 to 0.93 in every case. Because cores hold only half the mass, the noise half sets the whole-partition ARI. Each seed's noise centroids are assigned around a slightly different set of cores, so they land differently.
- **Of the three completions, seeded Leiden is the best** on balance (Gini 0.25 to 0.28, highest ARI). Spread is the weakest of the three.
- **Leiden's ARI here is higher than the G9 outcome's 0.46 to 0.65,** which were Q8's figures at 4M references. On Q10's full-size partitions it is 0.66 to 0.89.

## Is noise where the map is weak?

The wider score (share of a query's k nearest map rows in its true top 0.1%) and B15, split by whether a query's Q10 centroid is core or noise (seed 0). The maps are MiniLM flat 21 and MONET flat 20 (J1), and OpenAlex Q19's 2^20 d50 map.

| Space | Layer | Queries core / noise | k = 15 | 100 | 400 | 2,000 | 10,000 | B15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenAlex | ~2,048 | 1,961 / 2,135 | 93.4 / 92.3 | 70.4 / 65.1 | 55.1 / 48.3 | 44.8 / 36.7 | | 15.1 / 15.4 |
| MONET | ~2,048 | 2,281 / 1,815 | 99.6 / 99.2 | 94.1 / 86.3 | 85.7 / 71.3 | 82.0 / 65.0 | 77.4 / 57.3 | 12.2 / 13.2 |
| MiniLM | ~2,048 | 1,229 / 1,661 | 97.4 / 96.9 | 71.1 / 66.1 | 50.3 / 42.4 | 42.8 / 34.1 | 36.9 / 29.1 | 10.2 / 9.5 |
| MONET | ~150 | 2,783 / 1,313 | 99.4 / 99.5 | 91.1 / 89.6 | 79.9 / 77.9 | 75.1 / 73.3 | 69.3 / 66.7 | 12.3 / 13.4 |

- **At 15 neighbors the map is as good on noise as on cores.** The wider score at 15 is within 1 point, B15 within 1 point, and the cosine to the nearest centroid is the same (0.6 to 0.9).
- **From 100 neighbors outward, noise queries lose more.** At about 2,048, the gap is 5 to 8 points at 100 and 7 to 14 at 400. At 2,000 and 10,000 it reaches 8 to 20 points.
- **So noise is real structure.** A query that sits between places has its local neighborhood kept as well as anyone's, but its wider neighborhood is spread across places, and the map, like the data, does not hold it together.

## Do EVoC's layers nest?

For every layer of the 2,048-target arm, the share of its clusters whose core centroids all lie inside one cluster of the next coarser layer:

- **They nest exactly:** 99.9 to 100% of clusters, and of their mass, in every space and seed.
- **Each step up loses cores:** 14 to 28% of a layer's core centroids are noise in the next coarser layer.
- So EVoC's layers are a proper hierarchy of places, each coarser layer covering less.

## What this decides

- **Use Leiden over centroids for containers.** It is the most stable partition here (ARI 0.66 to 0.89) and the best on the true-15 share at every target. An EVoC-anchored partition is less stable as a whole, and in MiniLM and MONET also worse on the share.
- **About half of each collection is honestly "between places":**
  - at the coarse target, 43% (OpenAlex), 32% (MONET) and 45% (MiniLM) of mass at the most-covering stable layer;
  - at the fine target, 43 to 53%.
  - The map keeps these points' local neighbors as well as any, and loses their wider neighborhood more.
- **Cores can name places, and centroids carry the detail.** EVoC's cores are stable (core ARI 0.77 to 0.93) and nest exactly. They suit labels and landmarks laid over the map ("this is a place"), with noise shown as between places rather than forced into one. Containers for loading and navigation should stay Leiden's, which cover everything.

## Resources

- **GPU:** about 1.5 hours, inflated by disk contention with J1: the 2^13 and 2^15 fits, three 8M-sample passes, and OpenAlex's stream.
- **CPU:** about 12 core-hours (EVoC arms at 6 threads, completions, scores), plus 0.3 for the failed 8M seed.
- **Storage:** 1.2 GiB (samples, EVoC labels, completions).
