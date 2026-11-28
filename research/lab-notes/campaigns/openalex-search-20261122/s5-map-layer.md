# S5: the map layer and the prototype

Code: `gsv:~/code/latent-basemap/experiments/openalex_search_20261122/s5.py`, `proto.py`, `proto.html`. Outputs: `gsv:/data2/latent-basemap-research/openalex-search-20261122/s5/` and `proto/`. Run 2026-11-22 5:38 PM to 7:10 PM Eastern.

## Labels as regions

Map cells are a grid over the map's 0.1 to 99.9% box, counting only cells with at least 50 works. The 3D chain map is a thin folded shell: a 32³ grid touches only 841 cells. So 3D is read at 128³ (6,852 occupied cells) and 2D at 181² (6,399), about 2,700 works per cell in both. Spread is the RMS distance of a label's works to their own centre, over the map's RMS radius (1.0 = as spread as the whole map).

| | 3D, 128³ | 2D, 181² |
| --- | ---: | ---: |
| **Fields (26)**: works whose cell's largest field is their own | **58.9%** | 57.2% |
| fields that are the largest in at least one cell | 26 | 26 |
| median spread | 0.71 | 0.77 |
| median, fields with ≥ 10K works: share of the field's works inside the cells it leads | 47% | 42% |
| median share of the field inside the cells it leads | 53% | 52% |
| **Subfields (245)**: works whose cell's largest subfield is their own | **37.6%** | 35.4% |
| subfields that are the largest somewhere | 225 | 224 |
| median spread | 0.59 | 0.68 |
| median, subfields with ≥ 10K works: share of works in the cells they lead | 30% | 27% |

Per field (3D): Medicine leads 1,186 cells and holds 79% of its works there, at 70% purity. Engineering leads 956 cells (69%); Social Sciences 929 (67%); Computer Science 408 (59%). The scattered fields are Veterinary (6% of its works in cells it leads), Decision Sciences (10%), Nursing (12%), Pharmacology (15%), Chemical Engineering (22%) and Health Professions (25%). Chemistry's spread is 1.75, so it is split into distant pieces.

**Reading:**
- **The 26 fields work as colour, not as 26 regions.** A field leads where it lives, but it is the plurality, not the majority: about 53% purity. Its works spread over most of the map (median spread 0.7). Only the large fields (Medicine, Engineering, Social Sciences, Computer Science, Mathematics, Dentistry) keep 60 to 80% of their works in cells they lead.
- **The 245 subfields do not read as named sub-regions.** 225 lead somewhere, but a work's cell is led by its own subfield only 37% of the time.
- **Topics cluster better** (S5b). Topics, or the S5b containers with label signs, are the better unit to name.

## 3D or 2D

The 2D map is a 2D UMAP of the chain's 32,768 2^15 centroids (umap-learn, cosine, 15 neighbours, seed 42), then the same chain rule as the 3D map: 2^18 among their 15 nearest 2^15, 2^20 among their 15 nearest 2^18, rows by micro_source10. Same queries, truth and scorer:

| Map | 15 | 100 | 400 | 2,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3D (Q25 chain, N6 top) | 95.4 | 85.1 | 69.7 | 42.7 | 24.0 |
| 2D (UMAP top) | 95.0 | 84.9 | 68.8 | 36.4 | 18.8 |
| 2D − 3D | −0.4 | −0.2 | −0.9 | **−6.3** | **−5.2** |

- **The 2D cost is small where search results live** (15 to 400 neighbours) and 5 to 6 points beyond. Label purity at matched cell counts is 1.7 to 2.2 points lower in 2D.
- **2D reads better for search results** in the prototype (screenshots, `proto/screens/`). The 3D shell projects onto the screen as a dense ball with results hidden behind it unless rotated. The 2D sheet shows the fields as visible lobes, and highlighted results stand out without interaction. This is a qualitative reading, not measured with users.
- Cost: UMAP 2.6 min (0.05 core-hours); rows and queries placed and scored in 17.5 min (2.0 core-hours).

## Prototype (LAN only)

`http://gsv.local:8815/` (also `http://[redacted-lan-ip]:8815/`). It is served by `proto.py` (FastAPI, systemd user unit `oas-proto`) from this plan's environment.

- **Search:** a search box, field and subfield filters (Lance prefilter), and a result list.
  - A typed query runs the encoder on the CPU (4 threads) and then Lance (default index, nprobes 32, refine 20).
  - Clicking a paper shows its neighbours: its stored vector is the query, with no encoder call.
  - Under the box, the results are counted per S5b container, with the container's sign.
- **Map:** a WebGL point cloud of a 2M-work random sample, coloured by field, with the results highlighted. It toggles between 3D (drag to rotate, wheel or pinch to zoom) and 2D.
- **Checked in headless Chromium** (Playwright, SwiftShader WebGL) at 1400 × 900 and at 390 × 844 (phone, scale 2): search, click-for-neighbours and the 2D toggle, with no console or page errors.
  - The first check found the subfield select overflowing the side panel at both widths; it was fixed and re-checked.
  - Typical timings shown by the page: encode 24 to 53 ms, search 15 to 50 ms, neighbours 14 to 26 ms.
- **Cluster columns:** `container` and `subcontainer` (S5b's L-skel-cos levels) were added to the Lance table by merge on `i` (version 8), so search results can be counted per cluster in the table itself.
