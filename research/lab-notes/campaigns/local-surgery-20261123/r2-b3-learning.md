# Round 2 — B3 Learning Page: Placement Rules `1d` (By Distance) and `1e` (Local Layout) vs `1b` and `1c`

**Completed:** 2026-11-24 UTC  
**Script:** `~/code/latent-basemap/experiments/local_surgery_20261123/r2_b3_placement.py`  
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/r2/b3_placement/b3_summary.json`, `/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-r2.json` (`sha256: da66d335…`), and 16 identical-camera screenshots at `/data2/hunt-lab/cluster/surgery-view/shots/r2-b3-{t1,t2b_bl,t3_rxrx1,t3_rxrx3}-{1b,1c,1d,1e}.png` (all 16 verified 0 console/page errors via Playwright).  
**Wall time:** `4,442 s` (`74.0 min` across Tier 1 sweep + 3-seed confirmation on all 4 DINOv2 tiers).

---

## Summary & Line Verdict

> **Revised 2026-11-24 (round 3):** The original Round 2 summary claimed `1e` was "the best overall placement rule tested" and "beats `1b` on all 3 external tiers", and carried seed-0 diagnostic book-adjacency percentages (`4.3% / 4.3% / 0.0% / 13.0%`) rather than the 3-seed JSON means (`1.4% / 1.4% / 0.0% / 3.0%`). Those claims are withdrawn and replaced below with tables regenerated directly from `r2/b3_placement/*.json` by `r3_tables.py`.
>
> - **Line check (`<= 2` existing MONET rooms within `3` radii):** This line was **already met by the Round 1 baseline `1b`** on both RxRx1 (`1.33` median) and RxRx3 (`1.00` median), so it decided nothing. Round 3 C2 replaces it with radial rank and open sky.
> - **Scores (`1c` vs `1e`, 3 seeds):** From the raw 3-seed JSONs, `1e` is **not** clearly better than `1c`. On British Library, `1c` (`99.08 / 92.25 / 82.06`) and `1e` (`99.07 / 92.42 / 82.50`) are close; on RxRx1, **`1c` (`92.85 / 90.40 / 83.75`) and `1d` (`92.85 / 90.32 / 83.86`) score higher than `1e` (`92.49 / 90.10 / 82.81`)**; on RxRx3, `1c` (`93.65 / 90.42 / 74.89`) and `1e` (`93.80 / 90.59 / 74.97`) overlap within seed spread; on Tier 1, all four rules tie within spread at `15`, `100`, and `400`. Placement choice is deferred to Round 3 C1 (5 paired seeds).
> - **British Library `<= 3` spaced-radii line (MISS):** In the raw 3-seed JSONs, `share_new_rooms_with_book_t0_in_3rad` is `1.4%` (`1b`), `1.4%` (`1c`), `0.0%` (`1d`), and `3.0%` (`1e`) — all far below `50%` because `1.5×1.3` spacing separates adjacent MONET rooms by `4.52` radii median.
> - **Visual check on RxRx3:** The identical-camera screenshots (`r2-b3-t3_rxrx3-{1b,1c,1d,1e}.png`) show the RxRx3 rooms inside the map's silhouette under every rule, including `1e`.

**Line:** *RxRx1 and RxRx3 rooms have a median of at most `2` existing rooms within `3` radii, with no loss over `1.0` point at `15` or `100` neighbors on any tier, and British Library rooms still adjacent to MONET's book and illustration rooms (at least half of British Library rooms have one within `3` radii).*

- **Tier 1 freeze (`frozen-settings-r2.json`, chosen strictly on Tier 1):** `1d` froze `iso_thr = 1.08` (`clear_radii = 2.5`); `1e` froze `iso_gate = 1.14` (`rep_weight = 1.5`). Note that the swept Tier 1 gate values differed by under `0.2` point at one seed, inside seed spread.
- **Rule `1d` (by distance, frozen `iso_thr = 1.08`) over-pushes British Library:** BL's median coarse isolation ratio (`1.10`) exceeds `1.08`, so `1d` pushes BL to `15.18` radii (`0.0%` book rooms within `3` rad).

---

## 1 & 2. Regenerated 3-Seed Tables (Revised 2026-11-24 (round 3), from `r3_tables.py`)

### Tier 1 (3-seed confirmation from `r2/b3_placement/b3_summary.json`)

| Rule | Seeds | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | All-new `near_rad` | Most-iso `near_rad` (`w3` med) | Least-iso `w3` med (`any <= 3r`) | T0 `disp_p95` | `inSph` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1b` | 3 | 98.52 (±0.14) | 94.12 (±0.12) | 86.07 (±0.24) | 74.54 (±0.57) | 12.80 (±0.49) | 8.36 | 7.84 (0.00) | 0.00 (1.4%) | 0.65 | 6.09% |
| `1c` | 3 | 98.56 (±0.08) | 94.03 (±0.23) | 85.97 (±0.39) | 74.38 (±0.86) | 12.92 (±0.39) | 9.41 | 9.08 (0.00) | 0.00 (0.0%) | 0.44 | 5.88% |
| `1d` | 3 | 98.55 (±0.09) | 94.09 (±0.12) | 86.40 (±0.53) | 76.56 (±0.62) | 12.18 (±0.48) | 38.68 | 35.89 (0.00) | 0.00 (0.0%) | 0.02 | 4.22% |
| `1e` | 3 | 98.58 (±0.12) | 94.02 (±0.10) | 86.01 (±0.29) | 76.87 (±0.51) | 12.50 (±0.41) | 8.43 | 8.17 (0.00) | 0.00 (0.0%) | 0.46 | 4.26% |

### External Tiers (3-seed means & half-range from `r2/b3_placement/{t2b_bl,t3_rxrx1,t3_rxrx3}_b3.json`)

| Tier | Rule | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | `near_rad` med | `w3` med / mean | `any <= 3r` | BL `book <= 3r` | T0 `disp_p95` | `inSph` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| BL 250K | `1b` | 99.07 (±0.09) | 91.70 (±0.20) | 79.90 (±0.39) | 66.94 (±0.40) | 13.79 (±0.06) | 5.46 | 0.00 / 0.01 | 1.4% | 1.4% | 0.32 | 13.32% |
| BL 250K | `1c` | 99.08 (±0.12) | 92.25 (±0.06) | 82.06 (±0.21) | 68.67 (±0.40) | 13.93 (±0.24) | 6.57 | 0.00 / 0.01 | 1.4% | 1.4% | 0.67 | 12.21% |
| BL 250K | `1d` | 99.00 (±0.10) | 92.40 (±0.12) | 82.62 (±0.20) | 70.37 (±0.27) | 13.55 (±0.34) | 15.18 | 0.00 / 0.00 | 0.0% | 0.0% | 0.00 | 8.90% |
| BL 250K | `1e` | 99.07 (±0.11) | 92.42 (±0.09) | 82.50 (±0.21) | 70.24 (±0.25) | 13.99 (±0.29) | 4.53 | 0.00 / 0.03 | 3.0% | 3.0% | 0.02 | 9.06% |
| RxRx1 | `1b` | 91.39 (±0.08) | 89.07 (±0.23) | 81.34 (±0.21) | 68.70 (±0.92) | 3.57 (±0.02) | 2.67 | 1.33 / 1.33 | 82.1% | — | 0.00 | 0.33% |
| RxRx1 | `1c` | 92.85 (±0.15) | 90.40 (±0.12) | 83.75 (±0.38) | 71.66 (±1.02) | 4.01 (±0.10) | 3.09 | 0.33 / 0.84 | 43.6% | — | 0.00 | 3.78% |
| RxRx1 | `1d` | 92.85 (±0.14) | 90.32 (±0.13) | 83.86 (±0.33) | 72.27 (±0.91) | 3.99 (±0.05) | 7.48 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.07% |
| RxRx1 | `1e` | 92.49 (±0.16) | 90.10 (±0.17) | 82.81 (±0.34) | 70.14 (±0.26) | 3.73 (±0.14) | 9.51 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.07% |
| RxRx3 | `1b` | 93.56 (±0.13) | 90.42 (±0.13) | 74.03 (±0.48) | 61.42 (±0.27) | 3.55 (±0.14) | 2.82 | 1.00 / 1.01 | 69.7% | — | 0.00 | 0.03% |
| RxRx3 | `1c` | 93.65 (±0.27) | 90.42 (±0.18) | 74.89 (±0.17) | 61.36 (±0.08) | 3.48 (±0.05) | 4.69 | 0.00 / 0.24 | 19.7% | — | 0.00 | 0.01% |
| RxRx3 | `1d` | 93.63 (±0.23) | 90.35 (±0.20) | 74.80 (±0.16) | 61.60 (±0.15) | 3.46 (±0.07) | 7.82 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.01% |
| RxRx3 | `1e` | 93.80 (±0.06) | 90.59 (±0.26) | 74.97 (±0.21) | 62.08 (±0.40) | 3.49 (±0.06) | 4.77 | 0.00 / 0.00 | 0.0% | — | 0.00 | 0.01% |

*(Reference: MONET 19.3M's own T0-to-T0 nearest room distance is `1.86` radii unspaced and `4.52` radii after `1.5×1.3` spacing, with `p10 = 3.36`.)*

Regenerate these tables:
```bash
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r3_tables.py --section r2_b3
```

---

## 3. Identical-Camera Screenshots (LAN Viewer)

All 16 screenshots (`4 tiers × 4 rules`) were rendered from the exact same T0-normalized coordinate box and camera (`errs = 0` on all 16):
- Tier 1: `shots/r2-b3-t1-{1b,1c,1d,1e}.png`
- British Library: `shots/r2-b3-t2b_bl-{1b,1c,1d,1e}.png`
- RxRx1: `shots/r2-b3-t3_rxrx1-{1b,1c,1d,1e}.png`
- RxRx3: `shots/r2-b3-t3_rxrx3-{1b,1c,1d,1e}.png`
