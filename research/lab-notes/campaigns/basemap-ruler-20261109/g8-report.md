# Gate G8: Part H report (2026-11-15)

Part H ran from about 7:55 PM EST on November 14 to 11:45 AM EST on November 15. Records: `h1-learning.md` (with Q17), `h2-learning.md` (with Q10 on MONET), `q15-learning.md`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/h/`. Code: latent-basemap `5088aa2`, `6aea35d`, `0ad57f9` (local, not pushed).

## H1: evening out the map

- **At 4M (development), no arm passes on all three spaces.** refine-200-md0.5 is the closest arm: a UMAP refinement of the centroids alone, 200 epochs, min_dist 0.5, started at network positions. It passes on MiniLM (11.6% of rows in leaves over 300, against 60.5% at base) and OpenAlex (10.0%). On MONET it misses: 22.5% occupancy and −1.6 top 0.1% (three-seed mean).
- **The frontier.** min_dist sets occupancy and epochs set the scores. eq-D (k-d equalization) evens by construction but costs 5 to 10 points of R1%. Every arm that evens out costs 3.6 to 5.3 points of R0.1% at 4M; the pass line does not count R0.1%.
- **At full size, the named arm passes the line on both builds:**

| Build | Occupancy: base → arm | Top 0.1% | B15 | R1% | R0.1% |
| --- | --- | --- | --- | --- | --- |
| MiniLM 84.7M, 2^21, d50 | 69.5% → **4.4%** | −0.1 | +0.5 | +0.8 | −2.9 |
| MiniLM 84.7M, 2^18, d50 | 48.6% → 11.6% | +0.2 | +0.3 | −0.6 | −3.4 |
| MONET 69.7M, 2^21p, d50 | 72.7% → **17.5%** | −0.1 | +0.7 | +2.9 | −2.1 |
| MONET 69.7M, 2^18, d50 | 58.5% → 24.3% (misses) | 0.0 | +1.0 | +2.1 | −2.4 |

  - The price is about 2 to 3 points of R0.1%, and large losses on small collections. At 1M to 4M references through the 2^21 file, top 0.1% falls 8 to 21 points.
  - Inside containers the 2^21 maps stay clumpy (75% MiniLM, 69% MONET).
  - Pictures: the refined map is a near-homogeneous ball; filaments and voids are gone (`h1-density-*.png`, `h1-containers-*.png`).
- **Q17: the seed does not matter.** Three seeds at 84.7M differ by at most 0.27 points on any score, and their axes agree at Spearman .999. Agreement with the network axes is .89 to .92, so refined coordinates are not interchangeable with network coordinates.

## H2: MONET at 69.7M

- **H2 fails its pass line, on R0.1% only.** d50 beats the network on top 0.1% by +21.4 to +22.0 (intervals far above zero) and keeps 98 to 100% of the exact gain. It loses 2.6 to 3.1 points of R0.1% against a 2-point allowance. The 2^18 interval reaches the line (−3.2, −1.9).
  - The exact layers lose only 1.0 to 1.4. The rest is the lookup: on MONET, d50's 15 shares only 49 to 72% with the exact 15 (MiniLM: equal).
  - A longer shortlist or a better MONET pq codebook is the obvious next test. It was not in Part H.
- **MONET count: 2^20 (66 references per centroid), d50, 46.9 MB client file.** It is best on top 0.1% (99.3; +0.4 over 2^18, +0.6 over 2^21p) and CLIP kept (87.2%). 2^18 (12.3 MB) keeps more B2000; 2^21p (93.1 MB) has more B15.
- **MiniLM's rule does not transfer to images for top 0.1%.** MONET wants about 60 references per centroid; MiniLM is best at 15 to 40. B15 still peaks at 8 to 15 per centroid on both.
- **Fitting in parts costs nothing material** (2^20 flat against parts, within 0.7 points everywhere).
- Every new count beats Q4's 262K layer on top 0.1%, B15 and R0.1%. The N6 network is level with UC (+0.5 top 0.1%, interval crossing zero; +0.7 R0.1%).
- **Containers (Q10 rule at 69.7M).** Leiden over 139K centroids beats mass-weighted k-means on true-15 share by 1.8, 1.1 and 1.0 points at 150, 512 and 2,048 containers, with smaller largest containers. Sizes: median 400K, 116K and 29K rows.

## H3: more centroids — skipped (storage ceiling)

H3 was forecast at about 36 GiB of new storage:
- 2^22 centroids: 6.4 GiB.
- Three top-15 files over 84.7M rows: 15 GiB.
- The top-32 parent file: 11 GiB.
- Layers.

Only about 13 GiB remained under 150 GiB, so H3 was skipped after its first step (the nested children: 4,164,098 centroids under the 2^18 parents, 1,211 s, kept in `h/h3/nested/`). **Neither H3 question is answered:** whether 2^22 beats 2^21 on B15, and whether a nested file matches flat.

## H4 queue

| Item | Status |
| --- | --- |
| Q15 | Done. More rows make a better frame on MONET too: N6 − N2 on the network alone +1.8 top 0.1%, +2.5 R0.1%. Under the layer, +0.3 and +0.8. |
| Q16 | Not run. It depended on H3's nested result. |
| Q17 | Done (above). |
| Q18 | Skipped on the storage ceiling (a 170M population needs about 12 GiB of new top-15 ids and layers). |

**The queue emptied at 9:08 AM EST** with about 10 GPU hours unused. Storage, not GPU time, ended it.

## Resources

| | Used | Ceiling |
| --- | ---: | ---: |
| GPU-stage hours | about 13.8 (H2 9.9, Q15 3.3, H1 and H3 short steps 0.6) | 24 |
| CPU-core hours | about 120 (estimated from wall times and process counts) | 150 |
| New storage | **162 GiB** | 150 |

**The storage ceiling was broken by 12 GiB.** Two outputs were not in the forecast:
- A 6.8 GiB copy of the MONET centroids written for H1's refinement: `h/h1/full/monet-k{21p,18}/centroids.npy`, duplicates of `h/h2/centroids-*`.
- 4.9 GiB of float16 client vector files.

Nothing was deleted, per the prompt. The duplicates and the 73 GiB tail staging (`h/h2/ref-tail.f16.npy`, a lossless copy of the population tail) can be removed if the owner agrees. Free space: /data 523 GiB, /data2 634 GiB.

No sealed test vectors, truth or results were opened. Confirmation-set ids were read as ids only, as Q12 did. Nothing was pushed or published.

## Decisions for the owner

1. **Which positions ship.**
   - *MiniLM:* network positions or refine-200-md0.5. The arm evens the map (69% → 4% of rows in oversized leaves at 2^21) at no local cost, +0.8 R1%, but −2.9 R0.1%. It breaks compatibility with network coordinates and hurts small collections placed through the same file.
   - *MONET:* same choice at 2^21p (73% → 18%, +2.9 R1%, −2.1 R0.1%). At the recommended 2^20 the arm has not been run; 2^18 misses the occupancy line.
   - Recommendation: ship network positions as the default, with the refined positions as a second file for full-collection views. The positions file is the only difference (12.6 to 25 MB).
2. **Which count and delivery per space.**
   - *MiniLM:* N6, 2^21, d50 (92.7 MB), unchanged from G7. H3 did not run, so no finer or nested file is supported.
   - *MONET:* N6, 2^20, d50 (46.9 MB). It fails H2's R0.1% line (−2.7). The owner can accept that, or ask for a longer-shortlist or better-codebook test first. That needs no GPU fit and little storage.
3. **H3 and Q18** need storage beyond the ceiling: about 36 GiB and 12 GiB. Removing the duplicates and the tail staging would free about 80 GiB, which leaves room for both under the current ceiling. The choices: raise the ceiling, approve the cleanup, or drop them.
4. **The sealed confirmation and publishing** remain open from G7.
