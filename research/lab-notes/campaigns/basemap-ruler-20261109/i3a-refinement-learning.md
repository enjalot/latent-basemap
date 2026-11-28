# I3 (first version, superseded): evenness by refinement at full size

> **Superseded on November 16.** The owner revised Part I's I3 after looking at the maps: refinement for evenness is dropped, and I3 became wider neighborhoods and density-following leaves (`i3-learning.md`). This page records the refinement arms that ran under the earlier plan; they are not a Part I result.

**Why.** At G8, H1's refine-200-md0.5 evened both full-size maps but cost 2 to 3 points of R0.1%, and it turned the map into a near-uniform ball, which occupancy cannot see. At 4M, min_dist 0.1 raised every score and halved occupancy, and occupancy fell further at full size than at 4M. I3 runs the min_dist range at full size and adds a measure of whether regions stay apart.

**Setup.**
- **Builds:** MiniLM 84.7M at 2^21 (T1's N6 build) and MONET 69.7M at 2^20 (H2; H1 never ran this count).
- **Arms:**
  - refine-200 (umap-learn, 3D, 200 epochs, started at network positions, exact 16-NN among the centroids) with min_dist 0.1, 0.25 and 0.5;
  - blend-0.5: half way from base to refine-0.5, after a similarity transform.
  - One seed (42). Q17 put three seeds of refine-0.5 within 0.27 points, so a result within about 0.3 of a line is at the line.
  - MiniLM's refine-0.5 is H1's, read in place.
- **Placement:** the population re-placed with micro_source10 from the saved top-15 ids at the arm's positions. Queries use d50 at the same positions (MONET: H2's d50).
- **Scores:** the full-size instrument, paired against base.
- **Occupancy:** Q7's leaf rule on 20M rows, and inside 20 of 150 containers.
- **Separation (new).** Containers are Q10's Leiden at about 150 and about 2,048, seed 0, over one centroid per 500 rows.
  - **query:** the share of a query's 15 nearest map points (the ruler's top 15 at full size) in the query's own container. It is read beside the share of the query's true 15 in that container (Q10's stream).
  - **rows:** the same for 20,000 seeded population rows: their 15 nearest map points among the population, and their exact true 15 (cosine over the population, self excluded; one GPU pass per build).
- **Pass line.** Under 20% of rows in leaves over 300; top 0.1%, B15, R1% and R0.1% each lose no more than 1 point against base; separation loses no more than 2 points.
  - **A note on reading.** The plan says "within 1 point of base". I read that as "loses no more than 1 point", because several arms *gain* more than a point of R1% or R0.1%. The report file (`report.json`, `passes`) applied |Δ| ≤ 1 literally, so it marks every arm false. The table below uses the one-sided reading.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/i3.py`. Outputs in `gsv:/data2/latent-basemap-research/ruler-20261109/i/i3/` (`report.json`, `<build>/occupancy/`, `<build>/separation/`, `pictures/`).

## Result

Paired differences against base in points, 95% intervals where they decide. Occupancy is the share of rows in leaves over 300. Separation is query/row share of the map's 15 in the own container, with the true share in brackets.

| Build | Map | Occupancy (inside containers) | Top 0.1% | B15 | B2000 | R1% | R0.1% | Separation 150: query / rows | Separation 2,048: query / rows | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | network | 78.6% (86.0) | 39.8 | 0.3 | | 78.2 | 61.0 | 57.6 / 55.0 | 34.1 / 29.3 | |
| | base | 69.5% (82.7) | 96.9 | 10.3 | | 78.9 | 64.7 | 70.4 / 69.2 [72.7 / 71.0] | 58.6 / 56.8 [61.9 / 59.0] | |
| | md0.1 | 33.3% (79.8) | +0.10 | +0.14 | +9.4 | +1.34 | **+2.64** (+1.99, +3.28) | 70.6 / 69.0 | 58.8 / 56.4 | no (occupancy) |
| | **md0.25** | **17.5%** (77.8) | −0.02 (−0.16, +0.13) | +0.16 | +6.5 | +1.60 | **+0.96** (+0.30, +1.61) | 70.8 / 69.1 | 58.9 / 56.5 | **yes** |
| | md0.5 | 4.4% (74.8) | −0.07 | +0.40 | +1.7 | +0.95 | −2.34 (−3.03, −1.65) | 70.7 / 69.3 | 58.9 / 56.7 | no (R0.1%) |
| | blend-0.5 | 24.1% (78.1) | +0.07 | +0.36 | +3.5 | +0.20 | −0.67 | 70.9 / 69.3 | 59.1 / 56.8 | no (occupancy) |
| MONET | network | 93.8% (93.0) | 77.3 | 1.3 | | 92.1 | 87.5 | 81.8 / 82.3 | 63.6 / 65.1 | |
| | base | 68.6% (79.6) | 99.3 | 10.8 | | 91.3 | 84.8 | 86.0 / 87.1 [88.6 / 89.3] | 74.5 / 76.7 [78.8 / 79.8] | |
| | md0.1 | 46.4% (72.4) | +0.04 | +0.62 | +3.5 | +2.11 | −0.13 (−0.66, +0.41) | 86.4 / 87.5 | 74.5 / 77.0 | no (occupancy) |
| | md0.25 | 35.0% (69.8) | +0.04 | +1.09 | +2.4 | +2.64 | −0.38 (−0.93, +0.17) | 86.5 / 87.7 | 74.9 / 77.2 | no (occupancy) |
| | md0.5 | 18.0% (64.7) | +0.08 | +1.30 | −1.1 | +2.87 | −2.16 (−2.76, −1.56) | 86.6 / 87.8 | 75.0 / 77.4 | no (R0.1%) |
| | blend-0.5 | 38.4% (71.7) | +0.07 | +1.03 | +1.5 | +1.08 | −0.88 | 86.5 / 87.5 | 75.0 / 77.0 | no (occupancy) |

- **MiniLM: refine-200-md0.25 passes.**
  - 17.5% of rows are in oversized leaves (from 69.5%).
  - Top 0.1% is held (−0.02, interval ±0.15). B15 +0.16, R1% +1.6, and R0.1% rises by +0.96 (interval above zero).
  - Separation moves by at most 0.3 points.
  - It is one seed, and its occupancy is 2.5 points under the line, well outside Q17's seed spread.
  - md0.1 raises R0.1% further (+2.6) but leaves 33% in oversized leaves. md0.5 evens more (4.4%) and costs 2.3 of R0.1%.
  - So on MiniLM, R0.1% falls steadily with min_dist: +2.6, +1.0, −2.3. Occupancy crosses the line between 0.1 and 0.25.
- **MONET: no arm passes.** R0.1% holds up to md0.25 (−0.38) but occupancy stays at 35%. md0.5 reaches the line (18.0%) and loses 2.2 of R0.1%. On MONET the occupancy and R0.1% lines cross at no tested min_dist; an arm between 0.25 and 0.5 might sit at both lines at once. MONET's maps start more clumped inside containers (79.6%).
- **Separation does not trade against evenness at full size, as measured here.**
  - Every arm on both builds is within 0.5 points of base, at both container levels, for both queries and rows.
  - Refinement leaves a point's 15 nearest map points inside its own container about as often as base does (MiniLM 70.4 against a true 72.7 at 150 containers, MONET 86.0 against 88.6).
  - The network alone separates much worse (MiniLM 57.6 and 34.1); the layer's local placement is what keeps regions apart.
  - The measure is local (15 neighbours). It does not see what the pictures show: the voids and filaments between regions are gone at md0.5 and mostly gone at md0.25. **Whether regions look apart at map scale is still unmeasured.** A measure at larger k, or of container boundary length, would test that.
- **Inside containers the maps stay clumpy** (65 to 80% for every arm), as H1 found. I4's container-local refinement is the tool for interiors (27%).

Pictures (2M-row samples, log density): `i3-density-minilm-base.png`, `i3-density-minilm-refine-200-md0.25-s42.png`, `i3-density-monet-base.png`, `i3-density-monet-refine-200-md0.25-s42.png`, `i3-density-monet-refine-200-md0.5-s42.png`, `i3-containers-minilm-refine-200-md0.25-s42.png`. The base map has filaments and dark voids. md0.25 is a solid blob with faint internal texture and a ragged edge of small islands.

## Resources

- **CPU:** about 45 core-hours (5 refinements of 17 min (MONET 2^20) and 32 min (MiniLM 2^21), single-threaded; 7 placements of 17 to 22 min at 12 processes; 14 scores at full size; occupancy, separation, pictures).
- **GPU:** about 0.3 hours (MONET's 16-NN among 2^20 centroids; the two truth passes for the 20,000 sample rows).
- **Storage:** 7.0 GiB (7 layers of 0.8 to 1.1 GiB, query positions, per-query files).
