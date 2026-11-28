# Gate G9: Part I report (2026-11-16, revised plan)

Part I ran from 10:50 PM EST on November 15 to 8:55 AM EST on November 16. The owner revised I3, I4 and Q19 at about 7 AM, after the first G9. The revised tasks ran from 7:40 to 8:55 AM.
- **Records:** `i1-learning.md`, `i2-learning.md`, `i3-learning.md` (revised), `i4-learning.md` (revised), `q18-learning.md`, `q19-learning.md`.
- **Superseded record:** `i3a-refinement-learning.md`, the refinement arms run under the first plan.
- **Outputs:** `gsv:/data2/latent-basemap-research/ruler-20261109/i/`.
- **Code:** latent-basemap `82b3b85`, `c554f48`, `ed23906`, `e14dffb`, `859c0b7` (local, not pushed).

**Before Part I, at the owner's request (November 15), the disk was cleaned of duplicates.** Copies that were byte-identical to their originals, or normalized copies within 1e-7, were replaced with symlinks: 12.9 GiB freed. The 73 GiB tail staging (`h/h2/ref-tail.f16.npy`) was kept; every MONET re-placement reads it.

## I1: the MONET lookup closes H2's line

- **Pass line:** no more than 2 points of R0.1% lost against the network at 69.7M, at least 95% of the exact gain kept, and under 1 MB fetched per query.
- **Cells that pass:**
  - at 2^20: c2-d200, c2-d400, refit-d100 (at the line) and pq64-d50;
  - at 2^21p: d200, d400 and pq64-d50.
- **The loss was the shortlist's recall.** A refitted pq32 barely helps and OPQ is worse.
- **Named: pq64-d50 at 2^20.** R0.1% −1.39 (−1.98, −0.79), 99.8% of the gain, and the same 77 KB fetch; the client file grows from 46.9 to 80.5 MB. Without a new file: c2-d200 (307 KB fetch, −1.74).
- **F2's pass stands** at 4M on E3's 262K: both named cells equal the exact lookup within 0.2 points.

## I2: nested and finer files (MiniLM 84.7M)

- **2^22 is not worth it.** It raises B15 by +0.97 (+0.58, +1.36) over 2^21, but costs top 0.1% −3.2, R0.1% −1.8 and R1% −1.0, and doubles the file (185 MB). The flat fit ran out of GPU memory and was refitted in parts.
- **Nested is not within 1 point of flat on B15 (−1.27),** so Q16 is not run.
  - It is level on top 0.1% and ahead on R0.1% (+1.5) and R1% (+0.8).
  - Through T1's 11.9 MB 2^18 file plus about 137 KB per query, nested8 is within 0.4 of the 93 MB 2^21 file on B15 and R0.1%. It loses 3.2 of top 0.1%.

## I3: wider neighborhoods, separation, leaves

**The wider score.** Share of a query's k nearest map rows in its true top 0.1%:

| Map | References per centroid | 15 | 100 | 400 | 2,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM 84.7M network (N6) | | 41.3 | 41.0 | 40.5 | 39.2 |
| MiniLM 2^18 (N6) | 323 | 93.6 | **92.6** | **80.9** | 45.6 |
| MiniLM 2^21 (N6) | 40 | 97.1 | 68.2 | 45.7 | 37.8 |
| MONET 69.7M network | | 77.3 | 77.4 | 77.1 | 76.0 |
| MONET 2^18 / 2^20 / 2^21p | 266 / 66 / 33 | 98.9 / 99.3 / 98.7 | 98.3 / 90.9 / 84.9 | 88.2 / 79.5 / 78.5 | 75.9 / 74.6 / 75.0 |
| OpenAlex 18.27M network / 2^20 d50 (Q19) | 17 | 47.8 / 92.8 | 47.2 / 67.7 | 46.0 / 51.5 | 41.4 / 40.6 |
| OpenAlex 4M network / 262K | 15 | 46.7 / 85.2 | 45.1 / 58.6 | 41.1 / 42.5 | 29.7 / 27.0 |
| MiniLM 4M network / 262K | 15 | 35.7 / 77.7 | 34.8 / 49.5 | 32.4 / 33.9 | 24.8 / 22.1 |

- **The count sets the 100 to 400 range, and nothing here lifts 2,000.**
  - Fewer centroids lose 3.5 points at 15 and gain 24 to 35 at 100 to 400 (MiniLM 2^18 against 2^21). MONET orders the same way.
  - The network makes no difference under the layer: N6 equals N2 within 0.4 at every k.
  - At 2,000 neighbors every layer is at or slightly under the network alone, and the network is flat across k.
- **So the far range is the network's global order.** Work on it means a better network, or a layer that is coarse at large scale and fine at small scale: nested, or two files.

**Separation** (share of a query's map neighbors in its own Q10 container, against the true share):
- At 15 neighbors every layer comes within 0 to 5 points of what the embedding allows; the network alone is 7 to 29 short.
- At 400 neighbors, MiniLM 2^18 keeps 56.1% in its 2,048-container, against a true 53.6. 2^21 keeps 39.4, near the network's 35.8.
- MONET 2^20 and 2^21p keep 62 against a true 74.2, slightly under the network (63.2); 2^18 keeps 67.6.

**Leaves that follow density** (2^21 MiniLM, 2^20 MONET, network positions):

| Rule | Rows in leaves > 300 (MiniLM / MONET) | True 15 in own leaf | Own or touching | Leaves per level-2 container (median) |
| --- | --- | --- | --- | --- |
| uniform grid | 56.3% / 60.9% | 23.5 / 38.5 | 41.6 / 61.8 | 3,295 / 1,325 |
| octree (split > 150) | 0.0% / 0.0% | 18.5 / 24.7 | 27.3 / 37.6 | 4,335 / 1,938 |
| Q9 centroid leaves | 0.001% / 0.006% | **23.4 / 36.2** | 29.5 / 52.7 | 3,927 / 1,650 |

- **Dense regions stop being a problem once leaves adapt.** Both adaptive rules remove oversized leaves.
- **Centroid leaves keep as many neighbors in a leaf as the grid's giant leaves did.** The octree's cube boundaries cut dense clusters and lose 5 to 14 points.

## I4: a world from centroids (for hunt-lab)

- **Level 2 by nesting** (about 13 sub-containers per level-1 container) costs 0.7 (MONET) and 1.2 (MiniLM) points of true-15 share against Q10's flat 2,048.
- **Interiors at global positions, cut by centroid leaves:**
  - no member in a leaf over 300 on MONET (0.5% on MiniLM);
  - 44.0 (MONET) and 34.3 (MiniLM) of a member's true 15 in its leaf;
  - new items behave like members.
- **Against T4's server arm on 5 containers:**
  - **at 15 neighbors, global positions are as good or better** (MONET B15 16.4 against 16.4; MiniLM 13.2 against 10.8);
  - **at 400 the server arm is better** (B400 27.2 against 21.7; 23.1 against 13.1).
- **Client:** 125 to 246 KB for level 1, 10 to 20 KB for a level-1 container's sub-means, and a median of 2.7 to 3.4 MB to open one level-2 container (at most 8 to 22 MB).

## I5 queue

| Item | Status |
| --- | --- |
| Q18 | **Done.** T1's 2^21 file fitted at 100M serves 171,152,328 rows: top 0.1% −0.5, R0.1% +0.2, R1% +0.1, B2000 −1.5, B15 −3.2. A 2x build on a fixed file: 1.8 GPU-hours, 17 min of placement, 11 GiB. |
| Q16 | **Not run, by its rule** (I2's nested is 1.27 behind flat on B15). |
| Q19 | **Done.** OpenAlex 18,273,675 rows at 2^20 (17 per centroid). The topic vote rises 29.2 to 43.6 under the layer. Topic agreement rises 17.4 to 30.0 among 15 neighbors and is level among 2,000 (15.2 against 15.0); the wider score falls 92.8 to 40.6. 0.38 GPU-hours. |
| Q20 | **Not run: it does not fit the GPU.** The 19.0M free MONET rows at 768-d float32 are 58 GB. T2's graph holds the rows on the GPU and its fit uses GPU-resident data with a 26 GB budget, so it needs new out-of-core code. |

**The GPU queue emptied at 6:45 AM EST and again at 8:43 AM EST** (after Q19), with about 7.6 GPU-hours unused.

## Resources

| | Used | Ceiling |
| --- | ---: | ---: |
| GPU-stage hours | about 8.4 (I2 5.7, including a failed flat fit of 1.2; Q18 1.8; Q19 0.4; I3 0.5) | 16 |
| CPU core-hours | about 126 (estimated from wall times; includes 45 for the superseded refinement arms) | 200 |
| New storage | 59 GiB (I2 35, Q18 11, I3 7 + 3, Q19 3, I4 2) | 200 |

Free: /data 523 GiB, /data2 588 GiB.

**Failures and process notes:**
- **The flat 2^22 fit** ran out of GPU memory after 70 minutes and was refitted in parts.
- **A query-vector bug was caught before it produced any result.** `E1.place_all` reads query vectors from a module global that defaults to OpenAlex; it is patched everywhere it is used.
- **A symlink race** in I1's parallel scores (retried), and Q18's first search failed in seconds on a host and device type error.
- **I2's 4M-sample files took 11.6 GiB.**
- **Four OpenAlex rows below MIN_ROW** (store rows 2,260,003 to 2,260,006, two in proj_8m) are in Q3's population, and Q3 read them in Part F. Q19 dropped them. Whether Part F's Q3 numbers need a note is the owner's call.

No sealed test vectors, truth or results were opened; confirmation and test ids were read as ids only. Nothing was moved, archived or pushed, and no bulk input was read from /archive. Nothing was deleted except the duplicates above, at the owner's request.

## Decisions for the owner

1. **Leaves:**
   - Use Q9's centroid leaves for the world. They remove oversized leaves and keep the grid's same-leaf share, and they need no positions to build.
   - For the 100 to 2,000 neighbor range, the measured levers are the count (coarser holds 100 to 400) and nothing else tested. The far end needs the network's global order: a better network, or a coarse and a fine file together.
2. **Delivery:**
   - MiniLM: flat 2^21 with d50, or nested under 2^18 if a small download matters more than 3 points of top 0.1%. I3 adds a reason to keep a coarse file: 2^18 holds 100 to 400 neighbors far better.
   - MONET: 2^20 with pq64-d50 (or c2-d200).
3. **Hunt-lab:** the centroid-only world (nested Leiden, global positions, centroid leaves, a few MB per container) matches member vectors on a server at 15 neighbors, and loses to it at 400. Taking it removes the server; keeping the server buys the wider neighborhood inside a container.
4. **Q20:** write the out-of-core path, or drop it.
5. The sealed confirmation, publishing and the remaining storage cleanup (the 73 GiB tail staging, I2's 11.6 GiB of sample files) are still open.
