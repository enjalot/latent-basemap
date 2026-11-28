# T4: an interior that is even and takes new items (for hunt-lab)

**Why.** Q6 found two halves of an answer:
- refining the members makes an interior even but places new points poorly;
- refining only the centroids takes new points well but stays clumpy.

T4 tried to join them.

**Setup.**
- **Containers and inputs.** Q6's containers: 20 per dataset at 4M references, and the 5 large ones of 100K to 370K members. Q6's member graphs, refined centroids and fresh UMAPs are reused. New points are the dev queries that fall in each container.
- **Arm a, with setting v.** Refined centroids; members and new points both placed against their 15 nearest centroids of the container, using one T3 setting:
  - base (this is Q6's `centroids` arm);
  - radius 0.3, 0.6 or 0.8;
  - center from the nearest 3 or 5 centroids.
- **Arm b, with E epochs.** Arm a-base, then E = 20 or 50 seeded umap-learn epochs on the members, using Q6's member graph. New points keep their a-base positions. The refined members were mapped back to the a-base frame by a least-squares affine fit; a first run without it was set aside.
- **Arm c-ms10.** Q6's 200-epoch member refinement. A new point is placed by micro_source10 against its 15 nearest members at their refined positions. This needs member vectors on a server, so it is a reference arm.
- **Lines** (all three must hold):
  - members within 1 point of a fresh UMAP;
  - under 20% of members in leaves over 300;
  - new points within 1 point of the centroid-refined arm (a-base).

## Interiors

Member share = share of each sampled member's true 15 nearest among its 15 nearest in 3D. New-point B15 and top 0.1% are measured among the container's members.

| Dataset, containers | Interior | Members | New B15 | New top 0.1% | Topic retention | In leaves > 300 | Largest leaf | Axis agreement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 4M (20) | fresh UMAP | 19.8 | 17.2 | 23.4 | 80.3 | 8.4% | 944 | 0.08 |
| | refine200 (Q6 query rule) | 21.3 | 16.8 | 22.1 | 74.2 | 6.7% | 534 | 0.52 |
| | a-base (= Q6 centroids) | 17.8 | 19.3 | 27.9 | 85.2 | 30.9% | 1,574 | 0.62 |
| | a-r0.3 / r0.6 / r0.8 | 17.8 / 17.8 / 17.7 | 19.3 / 19.3 / 19.1 | 27.9 / 27.9 / 27.6 | 85.2–86.4 | 30.4–30.9% | ~1,580 | 0.62 |
| | a-c3 / a-c5 | 12.1 / 9.7 | 13.9 / 11.2 | 20.6 / 16.3 | 85.6 / 74.6 | 29–30% | | 0.6 |
| | b-20 / b-50 | 14.7 / 17.7 | 1.3 / 0.8 | 2.4 / 1.4 | | 10.8 / 8.8% | | 0.5 |
| | **c-ms10** | **21.3** | **20.9** | 27.0 | 84.8 | **6.7%** | 534 | 0.52 |
| OpenAlex large (5) | fresh UMAP | 13.7 | 10.4 | 23.9 | | 71.3% | 13,130 | 0.07 |
| | a-base | 12.5 | 11.9 | 37.8 | | 48.8% | 6,716 | 0.73 |
| | b-20 / b-50 | 9.3 / 12.0 | 0.2 / 0.1 | 1.6 / 0.6 | | 19.4 / 18.0% | | 0.6 |
| | **c-ms10** | **14.9** | **16.1** | 33.8 | | **18.9%** | 1,090 | 0.58 |
| MONET 4M (20) | fresh UMAP | 22.8 | 20.4 | 31.3 | | 16.4% | 1,005 | 0.00 |
| | a-base | 22.5 | 22.7 | 34.5 | | 35.4% | 1,881 | 0.62 |
| | a-r0.3 / r0.6 / r0.8 | 22.5 / 22.5 / 22.4 | 22.7 / 22.7 / 22.6 | 34.5 / 34.4 / 34.3 | | 35–36% | | 0.62 |
| | a-c3 / a-c5 | 16.9 / 15.0 | 17.5 / 15.4 | 28.7 / 25.1 | | 40 / 42% | | 0.6 |
| | b-20 / b-50 | 19.3 / 22.5 | 2.0 / 1.6 | 3.9 / 3.2 | | 16.2 / 15.5% | | 0.6 |
| | **c-ms10** | **25.3** | **24.6** | **35.7** | | **12.3%** | 876 | 0.67 |
| MONET large (5) | fresh UMAP | 19.6 | 17.5 | 54.7 | | 37.5% | 3,257 | −0.06 |
| | a-base | 17.3 | 18.0 | 60.4 | | 60.8% | 5,285 | 0.61 |
| | b-20 / b-50 | 15.7 / 19.2 | 0.1 / 0.6 | 3.6 / 4.3 | | 35.2 / 34.2% | | 0.55 |
| | **c-ms10** | **22.2** | **22.2** | **61.3** | | 30.4% | 1,422 | 0.68 |

**What it shows.**
- **c-ms10 meets all three lines on both datasets at 4M.**
  - Members: 21.3 against 19.8 for fresh UMAP (OpenAlex), and 25.3 against 22.8 (MONET).
  - Evenness: 6.7% and 12.3% of members in leaves over 300.
  - New points match or beat the centroid-refined arm: B15 20.9 against 19.3 and 24.6 against 22.7; top 0.1% 27.0 against 27.9 (within the line) and 35.7 against 34.5.
  - It closes Q6's open question: with a real placement rule, new points fit a refined interior well. Q6's neighbor-mean rule was the problem, not the refinement.
- **At 100K to 370K members, c-ms10 misses one line per dataset.**
  - On OpenAlex it is even (18.9%) and its new points beat the centroid arm on B15 (16.1 against 11.9), but trail it on top 0.1% (33.8 against 37.8).
  - On MONET it wins on new points and members, but 30.4% of members sit in leaves over 300, because the refinement itself is clumpy at this size.
  - At these sizes it is still the best interior on every measure but OpenAlex's top 0.1%.
- **The catch is the server.** c-ms10 needs each container's member vectors to find a new point's 15 nearest members. At 4M that is 3.6K to 78K vectors per container (2.8 to 60 MB at float16 768-d), fetched when a container opens.
- **No client-only arm is even.** Every arm a setting keeps 29 to 63% of members in leaves over 300. As in T3, the radius only trades sharpness for evenness, and multi-centroid centers lose 5 to 9 points on members and new points.
- **Seeded epochs on top of centroid placement (arm b) break new points.**
  - 20 epochs already move members by about 90 nearest-member spacings (mean displacement 1.0 against a spacing of 0.011 in one MONET container). Axis agreement with a-base falls to 0.5 to 0.6.
  - New points left at their centroid positions are then in the wrong place (B15 0.1 to 2). A frame fit cannot fix this; the change is local, not a rescale.
  - The members themselves become even (9 to 35% over 300) and score at or below fresh UMAP.

## Leaves on the best interiors

These are Q9's measures, with members as queries:
- **Same:** the share of each member's true 15 nearest that are in its own leaf.
- **Adjacent:** the share in its own leaf or one of the 26 nearest leaves.

Centroid leaves are the same on every interior (only adjacency uses positions), so they appear once per dataset.

| Dataset | Leaves | Same | Same or adjacent | Median size | Largest | Members in leaves > 300 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 4M | centroid (adjacency on c-ms10) | 36.2 | 71.7 | 69 | 265 | 0.7% |
| | grid on c-ms10 | 42.5 | 83.0 | 45 | 413 | 6.7% |
| | grid on a-base | 44.5 | 72.6 | 26 | 835 | 30.9% |
| OpenAlex large | centroid (on c-ms10) | 33.5 | 60.4 | 70 | 306 | 0.1% |
| | grid on c-ms10 | 37.3 | 77.7 | 39 | 936 | 18.9% |
| MONET 4M | centroid (on c-ms10) | 43.7 | 84.2 | 60 | 225 | 0.3% |
| | grid on c-ms10 | 55.5 | 92.3 | 40 | 502 | 12.3% |
| MONET large | centroid (on c-ms10) | 49.8 | 83.8 | 76 | 357 | 0.5% |
| | grid on c-ms10 | 59.3 | 92.3 | 28 | 1,022 | 30.4% |

- **On an even interior the grid is now a real leaf set, and it beats centroid leaves.**
  - On c-ms10 the grid's leaves are near the size the world wants (median 39 to 45 members, largest 413 to 1,022).
  - It keeps 6 to 12 more points of the true 15 in the same leaf and 8 to 17 more in the same or an adjacent leaf.
  - This is the like-for-like test Q9 asked for: Q9's grid win came from clumping, this one does not.
- **Centroid leaves stay the steadiest.** Under 1% of members are in leaves over 300 at every size, and they need no positions. They trail the grid by the margins above.
- **For hunt-lab.**
  - With a server that holds a container's member vectors: refine the members for 200 epochs from the global positions, place new items by micro_source10 against their 15 nearest members, and cut a uniform grid on that interior for leaves.
  - Without a server: the centroid-refined interior with centroid leaves. It takes new points and gives even leaves, but its positions are clumpy (31 to 61% in leaves over 300).

**Cost.** About 3 CPU-core hours:
- arm a: 6 settings × 50 containers;
- arm b: 4 runs per container, 1 to 30 s each on 8 threads;
- arm c: one placement per container;
- scoring twice;
- the leaf comparison.

No GPU.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t4/{openalex,monet}/`:
  - `{a-*,b-*,c-ms10}-<container>.npz`;
  - `t4.json`;
  - `leaves-{c-ms10,a-base}.json`.
- `gsv:.../g/t4/stale-b-unaligned/`: the first b run, without the frame fit; kept, not used.
- Code: `experiments/ruler_20261109/t4.py`.
