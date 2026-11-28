# T3: recovering broad recall

**Why.** The G6 design loses 1 to 3 points of R1% to the network alone on every space. T3 changed one placement setting at a time to see if any recovers it without costing top 0.1%.

**Setup.**
- **Spaces and designs**, at 4M references, with exact references and d50 queries:
  - OpenAlex: D1 emeans-5 262K at net3 positions, on the L0 instrument.
  - MONET: E3 262K at e3-net3 positions, on the R1 instrument.
  - MiniLM: F5 262K at F5-network positions, on the F5 instrument.
- **Base:** the G6 design. On MiniLM it reproduces F5's d50 cell exactly (top 0.1% 77.72, R1% 70.92).
- **Variants**, one change each:
  - **K30, K50:** 30 or 50 centroids per point. References use the exact top 50; queries rerank the d50 shortlist and keep the top K. Here micro_source10 is generalized to K anchors, with the same ridge chart and weights 1/(rank+1).
  - **r0.3, r0.6, r0.8:** the radius as a fraction of the nearest centroid's gap (base 0.45).
  - **c3, c5:** the center is the similarity-weighted mean of the nearest 3 or 5 centroids' positions.
  - **b0.25, b0.5:** the base position moved 25% or 50% toward the point's own network position. A client would then need the network checkpoint: 47 MB for MiniLM's width-2048 network, 50 MB for OpenAlex's.
- **Occupancy:** Q7's leaf rule on the whole 4M map. The table gives the share of references in leaves over 300.

## Result

R1% minus the network alone: mean and paired 95% interval over queries.

| Space | Setting | Top 0.1% | B15 | B2000 | R0.1% | R1% | R1% − network | Topic retention | In leaves > 300 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| OpenAlex | network | 46.7 | 2.8 | 55.0 | 63.2 | 79.5 | | | 82% |
| | base | 85.2 | 14.0 | 55.2 | 61.6 | 76.7 | −2.8 (−3.4, −2.3) | | 59% |
| | K30 / K50 | 85.3 / 85.4 | 14.0 / 13.9 | 55.1 | 61.6 | 76.7 | −2.8 | | 59% |
| | r0.3 / r0.6 / r0.8 | 85.2 / 85.0 / 84.0 | 14.0 / 13.9 / 13.7 | 55.1–55.3 | 61.6–61.8 | 76.7 | −2.9 to −2.8 | | 55 / 63 / 66% |
| | c3 / c5 | 56.9 / 50.0 | 7.4 / 5.2 | 47.1 / 42.8 | 53.5 / 50.4 | 75.6 / 76.5 | −3.9 / −3.0 | | 62 / 54% |
| | b0.25 / b0.5 | 59.4 / 52.4 | 8.6 / 5.4 | 53.6 / 53.3 | 60.4 / 59.9 | 77.3 / 77.4 | −2.2 / −2.1 | | 74 / 73% |
| MONET | network | 76.6 | 6.5 | 79.8 | 84.7 | 90.9 | | | 93% |
| | base | 93.4 | 17.5 | 74.6 | 80.8 | 89.6 | −1.3 (−1.8, −0.9) | | 60% |
| | K30 / K50 | 93.5 | 17.6 / 17.5 | 74.5 | 80.8 | 89.6 | −1.3 | | 60% |
| | r0.3 / r0.6 / r0.8 | 93.4 / 93.2 / 92.6 | 17.5 / 17.4 / 17.2 | 74.5–74.8 | 80.8–81.0 | 89.6 | −1.3 | | 57 / 62 / 66% |
| | c3 / c5 | 80.6 / 78.2 | 10.9 / 9.2 | 71.8 / 69.6 | 77.1 / 75.1 | 87.9 / 88.3 | −3.0 / −2.6 | | 82 / 78% |
| | b0.25 / b0.5 | 81.3 / 79.2 | 12.7 / 9.4 | 75.1 / 76.7 | 80.6 / 81.4 | 89.2 / 89.3 | −1.7 / −1.6 | | 88 / 89% |
| MiniLM | network | 35.7 | 1.4 | 41.7 | 51.0 | 74.1 | | | 72% |
| | base | 77.7 | 10.1 | 44.3 | 51.2 | 70.9 | −3.2 (−3.8, −2.5) | | 61% |
| | K30 / K50 | 77.6 / 77.4 | 10.2 / 10.0 | 44.2 | 51.2 / 51.1 | 70.9 | −3.2 | | 61% |
| | r0.3 / r0.6 / r0.8 | 77.7 / 77.4 / 76.1 | 10.1 / 10.1 / 9.9 | 44.2–44.4 | 51.1–51.3 | 70.9–71.0 | −3.2 to −3.1 | | 57 / 63 / 65% |
| | c3 / c5 | 45.4 / 39.3 | 5.1 / 3.5 | 38.9 / 35.5 | 45.3 / 42.8 | 69.5 / 70.1 | −4.6 / −4.0 | | 58 / 52% |
| | b0.25 / b0.5 | 45.0 / 39.6 | 4.8 / 2.8 | 43.0 / 42.2 | 50.3 / 49.8 | 71.6 / 71.7 | −2.5 / −2.4 | | 67 / 65% |

(OpenAlex topic-vote retention is in `report.json`.)

**What it shows.**
- **No setting passes.** None brings R1% within 1 point of the network on all three spaces while costing at most 1 point of top 0.1%. None is named for T1's rescoring.
- **The micro-chart is not where recall is lost.**
  - Using 30 or 50 centroids per point, or any radius from 0.3 to 0.8, leaves R1% where it was (to 0.1 point).
  - The radius only trades top 0.1% for evenness: smaller is sharper and slightly more even.
  - R1% is set by which centroid a point lands near, and by where the centroids sit.
- **Moving the center away from the nearest centroid destroys the local gain.** A weighted mean of 3 or 5 centroids costs 13 to 38 points of top 0.1% and does not raise R1%.
- **Blending toward the network recovers a third of the gap at a large cost.** b0.5 recovers 0.7 to 0.8 R1% on OpenAlex and MiniLM and none on MONET, and costs 14 to 38 points of top 0.1%. It also needs the network on the client.
- **Read with T1.** At 84.7M references the d50 layer at 2^21 is above the network on R1% (78.5 against 76.8). The R1% cost seen at 4M is a small-population effect of the layer, not a fixed cost of the design.

**Cost.**
- CPU: about 12 core-hours. That is 30 cells of 4M placements on 10 processes (45 s to 7 min each), plus 33 scorings of 1.5 to 7 minutes.
- GPU: about 4 minutes, for the exact top 50 of 4M references on three spaces. It shared the lease with T1.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/g/t3/<ds>/<variant>/{query,reference}.npy`.
- `gsv:.../g/t3/<ds>/per-query/*.npz`, with `*.occupancy.json`.
- `gsv:.../g/t3/<ds>/top50-exact-*.npy`.
- `gsv:.../g/t3/report.json`.
- Code: `experiments/ruler_20261109/t3.py`.
