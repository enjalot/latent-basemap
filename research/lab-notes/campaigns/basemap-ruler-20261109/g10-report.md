# Gate G10: Part J report (2026-11-17)

Part J ran from 4:11 PM EST on November 16 to 4:15 PM EST on November 17. The GPU lane emptied at 11:08 AM EST on November 17, after G5. G4's truth pass (11:09 to 11:25 AM) was the last GPU job; the rest of the day was CPU scoring.
- **Records:** `j1-learning.md`, `j2-learning.md`, `g2-learning.md`, `g3-learning.md`, `g4-learning.md`, `g5-learning.md`.
- **Outputs:** `gsv:/data2/latent-basemap-research/ruler-20261109/j/` (`j0.json`, `j1-report.json`, `g4/`, `g5/`, per-space `maps/`).
- **Code:** latent-basemap `1b7ca3c`, `84db81b`, `fe69870` (local, not pushed).

## J1: centroids placed against centroids

**Named chain: fine-18-15** (c21-18-15 on MiniLM, c20-18-15 on MONET). It is the shortest chain that passes on both spaces. The network places the 32,768 coarsest centroids. Each 2^18 centroid is placed against its 15 nearest 2^15, and each finest centroid against its 15 nearest 2^18. The client file and code do not change.

Full size, wider score (top 0.1%, outside queries) and table:

| Space | Map | 15 | 100 | 400 | 2,000 | 10,000 | B15 | B2000 | R0.1% | R1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM 84.7M | network | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 | 0.3 | 13.2 | 61.0 | 78.2 |
| | flat 21 | 97.1 | 68.2 | 45.7 | 37.8 | 32.4 | 10.3 | 31.5 | 64.7 | 78.9 |
| | flat 18 | 93.6 | 92.6 | 80.9 | 45.6 | 33.9 | 4.2 | 38.5 | 64.4 | 78.0 |
| | c21-18 | 97.5 | 89.0 | 73.2 | 42.2 | 30.9 | 10.2 | 40.4 | 64.3 | 77.3 |
| | **c21-18-15** | **97.5** | **88.9** | **76.6** | **57.6** | 33.6 | 10.0 | 45.2 | 64.0 | 75.4 |
| | c21-18-15-12 | 97.3 | 88.8 | 76.5 | 57.5 | 36.9 | 9.8 | 44.9 | 63.6 | 73.6 |
| | c99-18-15 (nested) | 97.2 | 92.1 | 83.7 | 62.7 | 35.9 | 9.9 | 45.4 | 64.8 | 76.5 |
| MONET 69.7M | network | 77.3 | 77.4 | 77.1 | 76.0 | 71.2 | 1.3 | 40.9 | 87.5 | 92.1 |
| | flat 20 | 99.4 | 90.6 | 79.3 | 74.5 | 68.5 | 12.6 | 50.7 | 86.1 | 92.0 |
| | flat 18 | 99.0 | 98.4 | 88.0 | 75.6 | 68.0 | 7.5 | 54.3 | 86.0 | 91.9 |
| | c20-18 | 99.4 | 97.0 | 87.0 | 73.9 | 66.1 | 12.0 | 53.6 | 84.5 | 91.2 |
| | **c20-18-15** | **99.4** | **97.2** | **91.4** | **81.7** | 64.7 | 11.3 | 57.5 | 82.7 | 90.4 |
| | c20-18-15-12 | 99.4 | 97.1 | 91.2 | 81.9 | 67.0 | 10.9 | 57.4 | 80.6 | 89.4 |

- **Pass lines:** fine-18-15 is within 1.5 of the fine file at 15 (+0.3, 0.0) and on B15 (−0.3, −1.3). It is within 5 of flat 18 at 100 (−3.7, −1.2) and 400 (−4.3, +3.4). At 2,000 it is above both flat files (MiniLM +19.8 / +12.1; MONET +7.2 / +6.1).
  - c21-18 and c20-18 fail at 400 or 2,000.
  - The 2^12 fourth level adds only at 10,000 and fails MONET's B15 line (−1.7).
- **The cost is broad recall:** R1% −3.5 (MiniLM) and −1.6 (MONET) against the fine file; MONET loses 3.8 at 10,000.
- **Rule variants** (radius 0.3 / 0.6, 30 parents) are within noise of the named chain. **Nested placement under 2^18 (c99-18-15)** is the best MiniLM map from 100 to 10,000 neighbors (+3.2 / +7.1 / +5.1 / +2.3), at −0.3 at 15 and −0.1 on B15.
- **Where the errors were:** the network places neighboring fine centroids poorly. Half of a 2^21 centroid's 15 nearest positions are true neighbors under the network, against 90% under the chain.
- **4M:** no chain passes there. At 4M the 2^15 file is already as good as 262K at 15 neighbors (15 references per fine centroid), so the full-size rule cannot hold. The 4M cells confirm the direction: +1.5 to 2.6 at 15 and +4 to 13 at 100 over flat 18, −1 to 4 at 2,000, and OpenAlex topic retention unchanged (86.2 against 86.5).

## J2: EVoC with e-means

- **Noise is a property of the data, not of the cap.** Over centroids, 32 to 58% of mass is noise with capped or uncapped copies. Over 2M raw rows it is 58 to 98%. 8M raw rows were skipped after the first seed needed 68 GB of memory.
- **No completion reaches a whole-partition seed ARI of 0.8** (0.35 to 0.67, all three ways). Leiden over centroids scores 0.66 to 0.89 and is best on the true-15 share at every target.
- **About half of each collection is honestly "between places":** 32 to 45% of mass at the coarse target, 43 to 53% at the fine one. The map keeps these points' 15 nearest as well as any others, and loses more of their wider neighborhood.
- **Cores are stable (core ARI 0.77 to 0.93), and EVoC's layers nest exactly.**

## G2 to G5

| Item | Result |
| --- | --- |
| G2 fitted layout for the top | **A 1-second cuML UMAP of the 32,768 top centroids replaces the network out to 2,000 neighbors** at full size (within 0.4 at every k up to 2,000, both spaces; every arm passes J1's lines). Beyond that the network still holds order: a fresh layout loses 1.1 (MiniLM) and 4.8 (MONET) at 10,000. Starting the layout from the network's positions recovers it all on MiniLM and half on MONET. At 4M the fresh layout loses 1 to 5 points from 400 on. |
| G3 width 4096 | **+1 point for the network alone** (42.5 / 42.2 / 41.7 / 40.2 / 36.3) for 10.2 GPU-hours. As the top of the named chain it makes no difference (within 0.2). Width is not a lever. |
| G4 343M MiniLM rows | **The 2^21 file serves 343M except at the finest scale.** Population 343,090,619 (171.9M new rows). Under the named chain: top 0.1% 95.1 (−2.4), B15 4.9 (−5.1, the B15 peak at 164 rows per centroid), B2000 39.7 (against 30.1 for flat 2^21 at 171M), R1% 75.6 (+0.2). At matched share of the collection the wider score is 2 to 4 points under 84.7M. Cost: 3.6 GPU-hours, about 1 hour of placement on 12 processes, 25 GiB. |
| G5 network on 2^18 centroids | **A network trained on the centroids places them much better** (2^18 per-level at 15: 71.1 against 50.8 for N6 and 69.7 for the chain step), but not the 2^21 centroids it was not trained on. Flat 18 on G5 gains +2.3 / +9.0 / +7.1 at 400 / 2,000 / 10,000 and +2.4 of R0.1%. A chain c21-18 on G5's 2^18 (added, 3.2 CPU core-hours) is the best MiniLM map at 10,000 (37.0) and on R0.1% (66.7). It is −1.9 / −8.4 under the named chain at 400 / 2,000 and fails J1's 400 line. 2.95 GPU-hours. |

## Resources (Part J)

- **GPU:** about 18.8 stage-hours against a 30-hour ceiling: G1 and J1 0.5, J2 1.5, G2 under 0.1, G3 10.2, G4 3.6, G5 2.95.
- **CPU:** 164 core-hours on the CPU lane units, by systemd accounting, against a 200 ceiling. The GPU lane's host processes add 19 more (183 in all).
  - Per unit: J1 54, G2 75, J2 6, G3 4, G4 14, G5 11.
  - The per-task figures on the J1 and G2 pages (95 and 30) split the same 129 differently, because each unit also ran the other task's maps.
  - Cuts made for the ceiling: G2 scored at full size only the 2^15 tops with one seed per arm; per-level error only on the main chains (and G5's); G4 placed only the named chain.
- **Storage:** 68 GiB new under `j/` against a 150 GiB ceiling (J1 and G2 layers and caches about 35, G4 25, G3 3.4, G5 4.2, J2 1.2). Free: /data2 520 GiB (floor 300), /data 523 GiB (floor 400).
- **Failures, all counted above:** a network-cell index error (fixed); EVoC on 8M raw rows ran out of memory (skipped and recorded); J2's core set chosen for both targets at once (fixed per target); Q10's comparison scores on an old stream (rescored); G4's global ids taken per corpus (rebuilt from the records); a reader recursion and an assertion in G4's truth (fixed); G4's `dev_inside` tested population membership (now T1's mask; numbers on the page are corrected).

No sealed test vectors, truth or results were opened. Nothing was moved, deleted or archived, except G4's own wrong population outputs, which were rebuilt. No bulk input was read from /archive, and nothing under `~/code/latent-hunt-lab` or `/data2/hunt-lab` was changed. Nothing was pushed or published.

## Decisions for the owner

1. **How centroids get their positions.** Recommended: **a chain, fine-18-15**.
   - It is the only design here that passes at both 15 and 2,000 neighbors on both spaces.
   - Its top can come from the network or from a UMAP layout of the 32K top centroids; the two are equivalent out to 2,000 neighbors (G2).
   - Keep a network for the top where it exists, or start the layout from its positions. The network still carries order at 10,000 and R1%.
   - **"A chain on a fitted layout with no network" is viable** for anything up to about 2,000 neighbors, at a cost of 1 to 5 points at 10,000.
   - G5 suggests a better top: a network trained on the top level's own centroids. The test (c21-18-15 with a centroid-trained 2^15 top) was not run in Part J. It is about 1 GPU-hour.
2. **Containers.** Recommended: **Leiden over centroids** for containers, which must cover everything. Use **EVoC cores as named places** (labels, landmarks), with the 32 to 53% of mass between places shown as such rather than forced into one.
3. **Whether the build is redone with the named design.** Recommended: **yes, and it is cheap.**
   - The chain changes only centroid positions and the layer. J1 has already written the fine-18-15 layers for 84.7M (`j/minilm/maps/c21-18-15/`) and 69.7M (`j/monet/maps/c20-18-15/`). Adopting them as the working builds means re-pointing the build records and client files to the chain's finest positions (same file sizes, same client code). No GPU work is needed.
   - Known costs: R1% −3.5 (MiniLM) and −1.6 (MONET).
   - Option: MiniLM with nested placement under 2^18 (c99-18-15), which is better from 100 neighbors on.
   - G4 shows the same file serves a 4x collection except for B15. A 343M build would want a finer finest level.
4. **Still open:** the sealed confirmation; publishing; the remaining storage cleanup (the 73 GiB tail staging, I2's 11.6 GiB of sample files, and now Part J's 68 GiB); and whether Part F's Q3 numbers need a note for the four OpenAlex rows below MIN_ROW.
