# Q19: OpenAlex at 18.27M, with topic labels and the wider score

**Why.** OpenAlex is the one space with labels. Q19 asks whether the falloff past 15 neighbors (I3) shows in what the neighbors are about, at the largest allowed population.

**Setup.**
- **Population:** Q3's OpenAlex rows (proj_8m, universality clean references and F3's free training rows, less protected and held rows): 18,273,679.
  - **Four of them (store rows 2,260,003 to 2,260,006, two in proj_8m) are below R1's floor of 2,260,008**, which marks predecessor reserves and the 255K panel. Q19 removed them, leaving 18,273,675.
  - Q3 read those four rows in Part F; that predates this task and is flagged at G9.
- **Queries:** R1's 4,096 OpenAlex dev queries (none in the population).
- **Labels:** field, subfield and topic from the metadata, for 99.6% of the population.
- **Centroids sized by the rule:** T2's 2^20 e-means on 6M training rows, 17.4 references per centroid, inside the 15 to 40 rule. No new fit.
- **Network:** T2's OpenAlex N6 (width 2048, 3D).
- **Placement:** one GPU pass (23 min) gives each row's exact top 15, its network position and the queries' truth (top 32, exact top 0.1%, histograms). References are placed with micro_source10 at the network's centroid positions (8 min on 12 processes).
- **Queries placed:** exact, and d50 with a pq32 fitted on 500K population rows. d50 finds 74.6% of the exact 15.
- **Scores:** R1's instrument with labels, and I3's wider score.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/q19.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/q19/` (`report.json`).

## Result

| Map | Field vote | Subfield vote | Topic vote | Topic agreement at 15 / 250 / 2,000 | Top 0.1% | B15 | B250 | B2000 | R0.1% | R1% |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| network | 61.7 | 41.5 | 29.2 | 17.4 / 17.0 / 15.0 | 47.8 | 1.1 | 11.3 | 38.7 | 69.5 | 83.4 |
| 2^20 exact | 68.3 | 52.3 | 43.9 | 30.3 / 19.4 / 15.2 | 92.6 | 15.6 | 33.7 | 49.9 | 70.2 | 81.9 |
| 2^20 d50 | 68.0 | 52.1 | 43.6 | 30.0 / 19.4 / 15.2 | 92.8 | 15.2 | 32.9 | 49.2 | 69.8 | 81.8 |

"Vote" is whether the majority label among a query's 15 nearest map rows matches its own label. "Agreement at k" is the share of its k nearest map rows that share its topic.

Wider score (share in the true top 0.1%):

| Map | k = 15 | 100 | 400 | 2,000 |
| --- | ---: | ---: | ---: | ---: |
| network | 47.8 | 47.2 | 46.0 | 41.4 |
| 2^20 d50 | 92.8 | 67.7 | 51.5 | 40.6 |

- **The layer's gain in topic is local, like its gain in similarity.**
  - The topic vote rises from 29.2 to 43.6 and the subfield vote from 41.5 to 52.1.
  - Topic agreement among the 15 nearest rises from 17.4 to 30.0, among 250 only from 17.0 to 19.4, and among 2,000 it is level (15.2 against 15.0).
  - The wider score falls the same way: 92.8 at 15, 40.6 at 2,000, against the network's flat 41 to 48.
- **On OpenAlex, d50 is as good as exact** (within 0.4 on every score). A 2^20 file at 17 references per centroid behaves like MiniLM's 2^21 (40 per centroid) in the wider score: the step falls between 15 and 100 neighbors.
- **R1% is 1.6 points under the network** (81.8 against 83.4), as on MiniLM at 2^21. The layer moves rows within their cell and costs a little of the network's broad order.

## Resources

- **GPU:** 0.38 hours (one pass: search, positions, truth).
- **CPU:** about 6 core-hours (labels, placement, three scores, two wider scores).
- **Storage:** 2.8 GiB.
