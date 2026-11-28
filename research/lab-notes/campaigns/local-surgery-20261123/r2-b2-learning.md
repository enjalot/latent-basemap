# Round 2 — B2 Learning Page: Stopping Room Creep Over 24 Sequential Rounds

**Completed:** 2026-11-24 UTC  
**Script:** `~/code/latent-basemap/experiments/local_surgery_20261123/r2_b2_creep_24r.py`  
**Outputs:** `/data2/latent-basemap-research/local-surgery-20261123/r2/b2_creep_24r/{b2_24r_results.json,schedule24.json}`  
**Wall time:** `4,075 s` (`67.9 min`, all 4 spacing rules evaluated identically on the same 24-round Tier 1 sequence, seed 0).

---

## 1. Root Cause of Round 1 Creep (Verified in Code)

In Round 1 (`s6_growth_replay.py` lines 478–482 + `common.py` lines 191–192, 231):
- `s6_growth_replay.py` initialized spacing at round `r` with `init_sp[:prev_nr] = rspaced_cur` (round `r-1`'s already-nudged positions).
- `space_rooms()` set `orig = pos.copy()` from `init_sp`, so the spring `pos[fm] += spring_weight * 0.25 * (orig[fm] - pos[fm])` pulled untouched Round-0 rooms toward **round `r-1`**, NOT Round 0!
- Every round's nudge therefore became the next round's permanent rest position, producing steady linear creep (~`0.36` radii/round in 8 rounds, reaching **`5.80` radii** by round 24).

---

## 2. Summary & Line Verdict

**Line:** *At round 24: 95th-percentile displacement `< 1.0` radius, five-nearest rooms kept `>= 95%`, shell overlap no worse than baseline.*

- **`baseline` (Round 1 spring toward `r-1`) MISSES:** by round 24, `disp_p95` climbs to **`5.80` radii** and `5-NN kept` drops to **`92.85%`** (`ρ = 0.9956`).
- **`home` (spring always pulls toward Round-0 positions) PASSES displacement and 5-NN decisively:** `disp_p95 = 0.027` radii (**`215×` smaller than baseline**), `5-NN kept = 99.76%`, `ρ = 1.00000`.
- **`pinned` (Round-0 rooms strictly fixed, `alpha = 0`) PASSES displacement and 5-NN identically:** `disp_p95 = 0.000` radii, `5-NN kept = 100.00%`, `ρ = 1.00000`.
- **`reset` (baseline + reset to Round 0 every 8 rounds) PASSES displacement and 5-NN at reset rounds (`0.028` rad, `99.74%` at R24)**, while permitting small interim creep between resets (`0.078` rad at R20).
- **Shell overlap finding (reported plainly for both definitions):**
  - **Raw room-shell overlap (`dist < r_i + r_j`, scale `1.0`):** **`0` overlapping pairs (`0.00%` of rooms)** in **every** variant (`baseline`, `home`, `pinned`, `reset`) across all 24 rounds. Under actual shell collision, `home`, `pinned`, and `reset` all **PASS** (`0 == 0`).
  - **Expanded spacing-margin envelope (`dist < 1.95 × (r_i + r_j)`, i.e. `scale=1.5 × gap=1.3`):** At round 24, `home` (`735` pairs, `maxR = 0.70`), `pinned` (`715` pairs, `maxR = 1.03`), and `reset` (`741` pairs, `maxR = 0.70`) leave more tight-margin pairs inside the `1.95×` spacing buffer than `baseline` (`422` pairs, `maxR = 0.26`) — because holding T0 rooms near home prevents them from drifting `5.8` radii outward to widen the `1.95×` gap as T0 radii grow slightly with familiar arrivals. **Under the strict `1.95×` spacing-gap metric, holding T0 rooms fixed trades wider gap clearance (`~1.7×` more tight-margin pairs, still zero actual shell overlaps) for `215×` lower room creep.**
- **Recommendation for frozen Round 2 recipe:** **`home`** (spring always pulls untouched R0 rooms toward their Round-0 home coordinates, `disp_p95 = 0.027` rad, `5-NN = 99.76%`, `0` raw shell overlaps, and smaller max spacing-margin residual `0.70` vs `pinned`'s `1.03`).

---

## 3. 24-Round Trajectory Across All Four Spacing Rules

*(R0 starts with `1,556` rooms, `0` raw shell overlaps, and `0` spacing-envelope overlaps. By R24 all `19,334,153` rows have arrived into `1,749` rooms with `1,556` untouched T0 rooms.)*

| Round | Variant | Disp Med (rad) | **Disp p95 (rad)** | Room ρ | **5-NN Kept** | Raw Shell Overlap (`1.0×`) | Spacing-Margin (`1.95×`) Pairs (Room %, Max rad) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **R04** | `baseline` | 0.0010 | 0.486 | 0.99996 | 99.29% | 0 (0.00%) | 390 (27.7%, 1.20) |
| | `home` | 0.0003 | 0.027 | 1.00000 | 99.85% | 0 (0.00%) | 460 (34.1%, 1.19) |
| | `pinned` | 0.0000 | 0.000 | 1.00000 | 100.00% | 0 (0.00%) | 549 (43.9%, 1.76) |
| | `reset` | 0.0010 | 0.486 | 0.99996 | 99.29% | 0 (0.00%) | 390 (27.7%, 1.20) |
| **R08** | `baseline` | 0.0034 | 2.985 | 0.99896 | 97.11% | 0 (0.00%) | 613 (35.1%, 1.41) |
| | `home` | 0.0005 | 0.014 | 1.00000 | 99.86% | 0 (0.00%) | 557 (40.4%, 0.69) |
| | `pinned` | 0.0000 | 0.000 | 1.00000 | 100.00% | 0 (0.00%) | 606 (46.6%, 1.21) |
| | `reset` | 0.0005 | 0.014 | 1.00000 | 99.86% | 0 (0.00%) | 556 (40.4%, 0.69) |
| **R16** | `baseline` | 0.0246 | 4.784 | 0.99654 | 94.15% | 0 (0.00%) | 796 (44.2%, 1.24) |
| | `home` | 0.0011 | 0.035 | 1.00000 | 99.68% | 0 (0.00%) | 704 (47.4%, 1.19) |
| | `pinned` | 0.0000 | 0.000 | 1.00000 | 100.00% | 0 (0.00%) | 692 (49.0%, 1.39) |
| | `reset` | 0.0011 | 0.035 | 1.00000 | 99.67% | 0 (0.00%) | 704 (47.2%, 1.19) |
| **R24** | `baseline` | 0.0474 | **5.800** | 0.99559 | **92.85%** | **0 (0.00%)** | **422 (24.8%, 0.26)** |
| | **`home`** | **0.0013** | **0.027** | **1.00000** | **99.76%** | **0 (0.00%)** | 735 (47.1%, 0.70) |
| | **`pinned`** | **0.0000** | **0.000** | **1.00000** | **100.00%** | **0 (0.00%)** | 715 (48.1%, 1.03) |
| | `reset` | 0.0013 | 0.028 | 1.00000 | 99.74% | **0 (0.00%)** | 741 (47.4%, 0.70) |

---

## 4. Row Neighborhood Scores Verified Unchanged Across Spacing Rules

Because room spacing only adjusts room-shell centers and never alters row coordinates inside rooms, row scores are strictly identical across all four spacing rules (`100.0%` of Round-0 rows unmoved):
- **R08:** old `98.74 / 94.18 / 86.85`, familiar `98.85 / 94.93`, novel `97.73 / 91.12 / 78.84`
- **R16:** old `98.80 / 94.46 / 87.40`, familiar `98.92 / 95.50`, novel `97.84 / 92.03 / 79.53`
- **R24:** old `98.88 / 94.71 / 87.82`, familiar `98.84 / 95.51`, novel `97.67 / 92.05 / 79.34` (confirming again that mid-range novel loss stays flat at `~79.3` across 24 rounds rather than worsening with round count).
