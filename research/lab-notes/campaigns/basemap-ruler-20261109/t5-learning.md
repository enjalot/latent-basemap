# T5: someone else's vectors through the client file

**Why.** Every map so far placed only data from its own training corpus. T5 placed outside data through T1's client file, using nothing a client would not have.

**Data.** The MiniLM Common Corpus sets already embedded on gsv (`/data/embeddings/common-corpus-*-chunked-120-all-MiniLM-L6-v2`), every row:

| Set | Rows |
| --- | ---: |
| science | 50,000 |
| government | 50,000 |
| culture | 50,000 |
| web | 47,400 |
| code | 50,000 |
| Latin | 50,000 |
| Danish | 23,084 |
| Cebuano | 3,537 |

None is in the 100M population. Their BLAKE2b-128 row digests (the benchmark's own digest of the stored float32 bytes) match no population row.

**Client path.** The script reads only `g/t1/client-k<b>/`: pq32 codes, float32 positions, the codebook and the index. It rebuilds a faiss `IndexPQ` from those bytes and searches all codes for a shortlist of 50. It then fetches the 50 float16 centroid vectors by byte range (`os.pread`, 768 bytes each), reranks them, keeps 15, and places the point with micro_source10 at the file's positions. It has no access to the corpus, the full centroid vectors or the network.

| | 2^18 | 2^21 |
| --- | ---: | ---: |
| client file read once | 11.9 MB | 92.7 MB |
| fetched per point | 50 reads, 38.4 KB | 50 reads, 38.4 KB |
| seconds per 1,000 points (one process, 8 faiss threads, local NVMe) | 0.28–0.33 | 1.38–1.73 |

The pq32 scan over 2M codes is what makes 2^21 five times slower. Over a network, the 50 fetches per point would dominate unless batched.

**Scores.**
- **In the set.** 2,000 sampled points are the queries and the set's other rows the references, all placed by the same lookup. The measures are R1's, against the set's own exact neighbors. Cebuano has 1,537 queries and 2,000 references, so its in-set top 0.1% is 2 rows and its B2000 is trivially 100.
- **In the population.** The share of a point's true 15 nearest in the 84.7M population that are among its 15 nearest population points on the map. The in-corpus dev queries score 9.9 at 2^21 and 4.0 at 2^18 on the same measure (T1's B15).
- **Distance.** The mean cosine to the nearest centroid at 2^21, against 0.743 for the population's own rows.

d50 is within 0.3 points of the exact lookup on every set and every measure (the largest gap is 0.6 R1% on Cebuano at 2^18), so only d50 is shown.

| Set | Cosine to nearest centroid (2^21) | Population true 15 on the map, 2^21 | Same, 2^18 | In-set top 0.1%, 2^21 / 2^18 | In-set B15, 2^21 / 2^18 | In-set R1%, 2^21 / 2^18 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| government | 0.734 | **9.8** | 4.0 | 28.9 / 32.0 | 15.3 / 17.1 | 56.3 / 55.9 |
| web | 0.710 | **9.8** | 3.9 | 29.9 / 32.7 | 17.3 / 19.2 | 57.6 / 59.2 |
| code | 0.686 | **9.4** | 3.9 | 25.6 / 33.4 | 15.5 / 19.4 | 45.6 / 46.3 |
| science | 0.707 | **9.0** | 3.7 | 32.4 / 35.7 | 16.6 / 18.3 | 57.7 / 57.1 |
| Danish | 0.742 | 6.6 | 2.3 | 11.6 / 9.7 | 9.6 / 8.1 | 28.4 / 28.1 |
| culture | 0.670 | 5.7 | 2.2 | 18.0 / 17.2 | 9.1 / 8.7 | 38.6 / 39.5 |
| Cebuano | 0.660 | 4.5 | 3.5 | 2.7 / 2.8 | 14.2 / 15.0 | 16.6 / 17.4 |
| Latin | 0.698 | 3.9 | 2.1 | 6.0 / 5.7 | 3.0 / 2.9 | 16.4 / 14.3 |
| *(in-corpus dev queries)* | *0.743* | *9.9* | *4.0* | | | |

**What it shows.**
- **English outside data is placed about as well as in-corpus data.** Government, web, code and science keep 9.0 to 9.8% of their true 15 population neighbors among their map neighbors at 2^21, against 9.9% for in-corpus queries. Their nearest-centroid cosine (0.69 to 0.73) is close to the corpus's 0.743.
- **Cultural text (historical books, newspapers) is placed at about 60% of that.** It scores 5.7 at 2^21 and sits farthest from the centroids of the English sets (0.67).
- **Other languages are where the map is weak.**
  - Danish keeps 6.6. Its cosine to the nearest centroid is the highest of all sets (0.742), yet it does worse than English. Its nearest centroids are close but not specific: MiniLM is an English model, so Danish chunks all sit in a few regions.
  - Latin (3.9) and Cebuano (4.5) are the far-out cases they were chosen to be.
  - Inside their own set they keep 2 to 12% of the top 0.1%. The map puts them near each other, but not near the right ones.
- **2^21 places outside data better in the population; 2^18 keeps a set's internal structure slightly better.**
  - Against the population, 2^21 keeps 1.3 to 2.9 times the share of 2^18 on every set.
  - Inside a set, 2^18 is ahead on top 0.1% and B15 for the English sets, by 2 to 8 points.
  - This is T1's population-size effect again: a 50K set has 0.02 references per centroid at 2^21.
- **d50 is as good as exact everywhere.** Outside data does not break the shortlist.
- **Which kinds of outside data the map places well.** English web, government, science and code text place about as well as in-corpus data. Older English prose places at about 60% of that. Non-English text places poorly. MiniLM's own coverage sets the limit, not the map.

**Cost.**
- CPU: about 1.5 core-hours.
  - Digests: 324K rows.
  - The client path: 2 × 324K points on 8 threads, 9 minutes in all.
  - In-set contexts: 8 sets.
  - Scoring.
- GPU: 154 seconds, for the exact lookup of every set row at both counts and the population truth of the 16,000 sampled points.
- Storage: 0.2 GB.
- One rerun: the small Cebuano set left too few references for the scorer's 2,000-row random draw. It now keeps 2,000 references and 1,537 queries.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t5/`:
  - `prep.json` (rows, duplicates);
  - `<set>-client-k{18,21}.npz` (positions and top 15 from the client path);
  - `<set>-top15-exact-k*.npy`, `population-truth.npz`;
  - `client-k*.json` (bytes and seconds);
  - `score-k{18,21}.json`.
- Code: `experiments/ruler_20261109/t5.py`. Its `Client` class reads only the client file.
