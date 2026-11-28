# Local Surgery — Round 3 Final Report

Date: 2026-11-25  
Plan: `latent-labs/guides/plan-local-surgery-round3-20261124.md`  
Step pages: `r3-c1-learning.md` through `r3-c8-learning.md`; revised Round 2 pages `r2-b{3,4,5}-learning.md` and `r2-report.md` (Part A)  
Frozen settings: `gsv:/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-r3.json` (`sha256: 1c1ec7a854a647348ec11b7951beaaa2fbe406f8b629d9a68931064106cabd2a`, frozen after C1–C4 before touching any holdout)  
Flyable 7-domain selective hunt world (C7): http://gsv.local:8800/hunt-lab/data/cluster/surgery-r3-viewer/#world=surgery-r3-seq-e3dbal-flat

---

## 1. The Six Owner Answers (lines, baseline checks, and misses stated plainly)

1. **Placement rule (C1, 5 paired seeds): Keep `1c` as default; retire `1b`; reject `1e`.**  
   *Line:* `1e` replaces `1c` only if it beats `1c` beyond paired seed spread at 100 or 400 neighbors on at least 2 of 4 tiers and loses on none; `1b` is retired if both others beat it on at least 2 tiers.  
   *Could the line fail on the baseline?* **Yes** — `1b` lost beyond paired spread to both `1c` and `1e` on 3 of 4 tiers (`BL 250K`, `RxRx1`, `RxRx3`).  
   *Outcome:* **DECIDED (`1c` kept, `1b` retired).** `1e` beat `1c` beyond paired spread on only 1 of 4 tiers (`BL 250K`: `+0.15 / +0.46`) and lost beyond spread on `RxRx1` (`−0.41 / −1.02`, negative on all 5 paired seeds). Part A also corrected Round 2's B3/B4 tables and identified the hand-transcription errors that had misattributed the advantage to `1e`.

2. **Whole recipe together and on unseen holdouts (C4 & C6): Mixed — MISSED on both automatic quiet-round consolidation and one unseen holdout alone.**  
   *Lines:* (a) On Round 2's `waves` schedule (8-round and 24-round replays, 3 seeds), a `settled-*` trigger reaches within `2.0` points of one-shot `1c` at 100 and 400, with `disp_p95 < 1.0` radius and `100%` of Round-0 rows unmoved. (b) On each unseen holdout alone onto 19.33M MONET, new rows are within `2.0` points of `arm2_ft` at 15, old rows within `0.5`, and `100%` of existing rows unmoved.  
   *Could the lines fail on the baselines?* **Yes** — on replay, `none` missed at 400 by `−5.06` (r8) and `−5.51` (r24), and Round 1's unanchored spring reached `disp_p95 = 2.08` radii; on holdouts, frozen append (`arm0`) scored `68.84`, `52.50`, and `52.49` at `W@15`.  
   *Outcome:*
   - **Replay (C4): `settled-1` and `settled-2` MISSED (`NOT adopted`).** On `r8 waves`, `settled-1`/`settled-2` scored `−6.03 / −6.64` at 400 vs one-shot (`79.94 / 79.33` vs `85.97`) because continuous familiar arrivals kept regions active while suppressing cell splits. On `r24 waves`, `settled-1` reached `−0.84 / −2.41` (still missing the `2.0` pt line at 400 by `0.41` pt). On `trickle`, `settled-*` starved (`W@400 = 76.8` on r8; `W@2000 = 48` on r24) and trailed `none`. On `whole`, `none` already met the 2-pt line (`−0.06 / −1.41` on r8, `−0.26 / −1.16` on r24) with `0` row moves, while `settled-1` churned `2.43M` unnecessary moves on `r24 whole`. Hindsight `final` met the 2-pt score line on all 6 replay schedules (`−0.34` to `−1.50`), though 1 of 3 seeds nudged `disp_p95` to `1.00–1.05`; `100.0%` of Round-0 rows stayed unmoved across all 54 trajectories.
   - **Unseen holdouts alone (C6): 2 MET, 1 LARGE MISS.** `gz2` (166,850 galaxies, CC BY-NC-SA 4.0) **MET** (`+0.97` over `arm2_ft` at 15, though mid-range missed by `−3.49` at 100 inside pure-GZ2 queries). `nih_cxr` (55,305 chest X-rays, Public Domain) **MET** (`top_up` fired at `pass1_rpc = 1,548` and lifted `W@15` to `89.04`, `+5.40` over `arm2_ft`). **`nct_crc` (100,000 histopathology patches, CC BY 4.0) MISSED BY `−27.39` PTS** (`68.58` vs `95.97`) because only `5.69%` of patches passed the novelty gate (`k_nf_pass1 = 70`), leaving `35.0%` of patches on MONET centroids even after `top_up`. Existing MONET rows stayed `100.0%` unmoved (`disp_p95 = 0.00`, old scores unchanged) on all three.

3. **Far-novel material placed at the rim (C2, rule `1r`): MISSED — `1r` NOT adopted.**  
   *Line:* `RxRx1` and `RxRx3` new rooms reach median `radial_rank >= 90` and median `open_sky >= 0.5`; `0` British Library or Tier 1 regions are moved; score loss `<= 1.0` point at 15 and 100 on every tier.  
   *Could the line fail on the baseline?* **Split.** `radial_rank >= 90` **CAN fail** (`1b/1c/1e` sit at `38–44` on microscopy). **`open_sky >= 0.5` CANNOT fail** on raw room spheres because existing MONET rooms themselves already sit at median `0.7578`.  
   *Outcome:* **MISSED.** Using the zero-peeking 99th-percentile map self-isolation gate (`1.5272` on 19.33M MONET), `1r` moved `1/1` RxRx3 region cleanly to the outer rim (`radial_rank = 98.12`, `0` score loss from 15 to 10,000 neighbors, visibly separated in all 3 orthogonal fixed-camera screenshots) and moved `0` BL regions, but missed `RxRx1` (`iso p50 = 1.43 < 1.5272` -> `0` moved, `radial_rank = 40.91`) and falsely moved `23` small Tier 1 pockets across 3 seeds (`5, 9, 9 / 64`). Rim placement is therefore left disabled by default; an explicit operator-declared rim flag (for datasets known to be unrelated) is viable at zero score cost, as RxRx3 demonstrated.

4. **Centroid undersupply (`> 100` rows per new fine centroid, C3): MET — `top_up` adopted.**  
   *Line:* Choose a variant strictly on Tier 1's raised-threshold development case (`thr=1.50` + diagnostic `ood>1.80`), then confirm on 5 paired seeds of `RxRx1` and `RxRx3`: no worse than `one_pass` by more than `0.5` pt at 15, 100, or 400, and better at 15.  
   *Could the line fail on the baseline?* **Yes** — `two_pass` failed `RxRx3` at 100 (`−2.17`), and `fine_only` failed both `RxRx1` (`−4.12` at 400) and `RxRx3` (`−3.02 / −3.53` at 100/400).  
   *Outcome:* **MET.** `top_up` (split overfull pass-1 cells `> 100` into `2..8` children chained under their pass-1 fine parent) met the line on both `RxRx1` (`+4.66 / +4.41 / +1.91`) and `RxRx3` (`+1.85 / +0.15 / −0.10`), and subsequently rescued `nih_cxr` on C6 (`rpc1 = 1,548` -> `+5.40` over `arm2_ft`). Diagnosis showed `two_pass` and `fine_only` hurt `RxRx3` primarily by re-chaining 2×–3× denser fresh fine centroids off sparser coarse anchors (`fine_only` lost *more* than `two_pass` despite frozen coarse anchors), which `top_up` avoids by keeping pass-1 fine parents intact.

5. **Sequential multi-domain arrivals (C6, 7 domains in Forward and Reverse order): Non-interference line MET, with a major density-dependent novelty caveat.**  
   *Line:* No earlier arrival loses more than `1.0` point at 15 or 100 after later arrivals.  
   *Could the line fail on the baseline?* **Yes** — unconstrained refits or room creep degrade earlier arrivals, and sequential arrivals did sharply change novelty flagging.  
   *Outcome:* **Non-interference MET in both orders** (worst drop of any earlier arrival was `−0.04 / −0.08` in Forward and `−0.06 / −0.13` in Reverse; MONET ended at `98.78 / 95.15 / 88.12`, `100.0%` unmoved, `disp_p95 = 0.335` Fwd / `0.768` Rev; pairwise 3D distances among the 7 regions correlated at Spearman `ρ = 0.9416` across orders, mean MONET `NN5` Jaccard `0.649`). **Major caveat:** `ood_ratio = d(x, c_0) / r(c_0)` depends on the local centroid radius $r(c_0)$ of whichever prior domain sits closest, swinging `nct_crc` from `68.58` alone (`5.69%` flagged) to `99.19` Fwd / `99.06` Rev (`99.25%` flagged after microscopy arrived) and dropping `rxrx1` from `97.77` Rev to `85.66` Fwd (arriving immediately after `bl250k`, `6.34%` flagged).

6. **Forecast for updating the 103.65M MONET map (C8, paper only): Done.**  
   - `+BL 250K`: `~17.8` GPU min (`1.3` min excl. DINOv2 embedding), `~6.2` CPU min (12 threads), centroid `vectors.f16` `+5.9 MB` (`1,610.6 -> 1,616.5 MB`), client bundle `+0.29 MB` (`80.48 -> 80.77 MB`), `1,790 -> 1,812` rooms (fits the `1,978`-room `8192 px` mid-atlas cap), `~60.7 MB` rebuilt (`38.4 MB` of it rewriting the 16 shared monolithic sidecars). Guesses: `raw_flag_rate` on 4× denser `2^20` centroids and frozen PQ64 codebook recall on OOD BL centroids.
   - `+34M familiar`: `~88.9` GPU min pre-embedded (`37.1 h` if DINOv2 embedding is required), `~209` CPU/IO min (GUESS), `+105K–315K` split centroids (GUESS), `~2,851 MB` interiors if all `~1,790` touched rooms refresh (GUESS), and concentrated splits (`~2,381` rooms) breach the `8192 px` mid-atlas ceiling.

### Tables (generated by `r3_tables.py --section report`)

### Six Owner Questions: Pass Lines, Baseline Checks, and Measured Outcomes (from `r3/*/c*_summary.json`)

| # | Owner Question | Line | Could Line Fail on Baseline? | Met / Missed & Key Measured Numbers |
| :---: | --- | --- | --- | --- |
| 1 | Placement rule (5 paired seeds) | `1e` replaces `1c` only if it beats `1c` beyond paired spread at 100 or 400 on >=2/4 tiers and loses on 0; `1b` retired if both beat it on >=2 tiers | **Yes** (`1b` loses to both `1c` and `1e` beyond spread on 3/4 tiers) | **DECIDED: keep `1c`, retire `1b`.** `1e − 1c` beats spread only on BL (`+0.15`/`+0.46`) and loses beyond spread on RxRx1 (`-0.41`/`-1.02`, all 5 seeds negative). |
| 2 | Whole recipe together + unseen holdouts | Replay: `settled-*` within 2.0 pt of one-shot at 100 & 400, `disp_p95 < 1.0`, 100% R0 unmoved. Holdouts alone: within 2.0 pt of `arm2_ft` at 15, old <=0.5, 100% R0 unmoved | **Yes** (replay `none` misses at 400 by `-5.51`; Round 1 spring hit `disp_p95 = 2.08`; `arm0` fails all 3 holdouts at `52.5–68.8`) | **MIXED / MISSED ON BOTH.** Replay: `settled-1` **MISSED** `r8 waves` (`-6.03` at 400) and `r24 waves` (`-2.41`); hindsight `final` met score (`-1.00`), `100%` R0 unmoved. Holdouts alone: `gz2` **MET** (`+0.97` at 15; mid miss `-3.49` at 100), `nih_cxr` **MET** (`+5.40` via `top_up`), `nct_crc` **MISSED** (`-27.39`, `5.69%` flagged). |
| 3 | Far-novel to rim (`1r`) | RxRx1 & RxRx3 med `radial_rank >= 90` & `open_sky >= 0.5`; 0 BL/T1 moved; loss <= 1.0 pt at 15/100 | **Split:** `radial_rank >= 90` **CAN fail** (`1b/1c` sit at `38–44`); `open_sky >= 0.5` **CANNOT fail** (existing MONET rooms already `0.7578`) | **MISSED (`1r` rejected).** Moved RxRx3 (`rr=98.12`, `0` score loss) and `0` BL, but missed RxRx1 (`rr=40.91`, `0` moved) and moved `23` Tier 1 pockets across 3 seeds. |
| 4 | Centroid undersupply (`> 100` rows/fine) | Frozen on Tier 1 dev case; on RxRx1 & RxRx3 no worse than `one_pass` by >0.5 at 15/100/400 and better at 15 | **Yes** (`two_pass` failed RxRx3 at 100 by `-2.17`; `fine_only` failed both by `-4.12` and `-3.53`) | **MET (`top_up` adopted).** RxRx1 `+4.66/+4.41/+1.91`; RxRx3 `+1.85/+0.15/-0.10`; also rescued `nih_cxr` (`rpc1=1548` -> `+5.40` over `arm2_ft`). |
| 5 | Sequential multi-domain arrivals (7 domains, Fwd & Rev) | No earlier arrival loses >1.0 pt at 15 or 100 after later arrivals | **Yes** (unconstrained refits/drift degrade earlier regions; novelty flagging did shift order outcomes sharply) | **NON-INTERFERENCE MET** (worst drop Fwd `-0.04/-0.08`, Rev `-0.06/-0.13`; pairwise region dist `ρ=0.9416`; `100%` MONET unmoved). **MAJOR CAVEAT:** density-dependent `ood_ratio` swung `nct_crc` `68.6 -> 99.2` and `rxrx1` `97.8 -> 85.7` depending on prior arrivals. |
| 6 | 104M update forecast (paper only) | Scaled from measured timings/sizes, guesses explicitly named | N/A (forecast) | **DONE (no 104M run).** `+BL 250K`: `17.8` GPU min (`1.3` excl. embed), `6.2` CPU min, `60.7` MB written, fits `8192 px`. `+34M familiar`: `88.9` GPU min (`37.1` h w/ embed), `~209` CPU min (GUESS), `~2851` MB interiors (GUESS), concentrated splits exceed `8192 px`. |

---

## 2. Final Recipe as Exact Diff from Round 1's `frozen-settings.json`

### Final Recipe Diff vs Round 1 (`frozen-settings.json` → `frozen-settings-r3.json`)

| Setting | Round 1 (`frozen-settings.json`) | Round 3 (`frozen-settings-r3.json`) | Tier 1 / Replay Basis That Chose It | C6 Holdout / Sequence Confirmation or Contradiction |
| --- | :---: | :---: | --- | --- |
| `placement_rule` | `1b` | `1c` | C1 5-seed paired: `1c` beats `1b` beyond spread on 3/4 tiers; `1e` fails decision rule (`-0.41/-1.02` on RxRx1) | Confirmed on `gz2` (`+0.97` vs `arm2_ft` at 15) and `nih_cxr` (`+5.40`); pairwise 7-domain geometry `ρ=0.9416` across orders. |
| `room_spacing_spring` | prev-round (implicit in S6) | `home` | Round 2 B2 + C4 54-run replay: cuts 24-round creep to mean `disp_p95 = 0.10–0.78`, `100%` R0 unmoved | Confirmed across 7 sequential domains: `disp_p95 = 0.335` (Fwd) / `0.768` (Rev), `100%` MONET unmoved. |
| `c3_undersupply_variant` (`> 100`) | none (one-pass) | `top_up` | C3 Tier 1 dev (`thr=1.50`, `ood>1.80`) + 5-seed RxRx1 (`+4.66/+4.41/+1.91`) & RxRx3 (`+1.85/+0.15/-0.10`) | **Confirmed on `nih_cxr`** (`rpc1=1548` -> `89.04`, `+5.40` over `arm2_ft`); **insufficient alone on `nct_crc`** (`rpc1=432` -> `68.58` because 35% of rows stayed on MONET centroids). |
| `rim_rule_1r_enabled` | — (none) | `False` | C2: `1r` missed RxRx1 (`rr=40.91`, 0 moved) and moved `23` Tier 1 pockets -> rejected | Holdouts sat in map interior under `1c` (`rr=30.6–40.9`), consistent with C2. |
| `consolidation_policy` & `keep_new_origin_cell_splits` | none / `true` | `operator_final_only` / `True` | C4: `settled-1`/`settled-2` missed `r8` (`-6.03`) and `r24` (`-2.41`) `waves`, starved `trickle`, and churned `2.43M` moves on `r24 whole`; keeping splits + hindsight `final` met score line on all 6 schedules | C6 tested whole-dataset arrivals (`whole` regime), where no consolidation was needed and worst earlier-arrival drop was `-0.06/-0.13`. |
| `novelty_ood_ratio_threshold` / `overload_factor` | `1.15` / `2.0` | `1.35` / `2.5` *(drift note!)* | **Unintended transcription drift into `frozen-settings-r3.json`:** C1–C5 all ran at `1.15` / `2.0`; keep operational default at `1.15` / `2.0` | **C6 actually ran at `1.35` / `2.5`**, which tightened flagging and exposed the density-dependent `ood_ratio` failure on `nct_crc` alone (`5.69%` flagged) and `rxrx1` after `bl250k` (`6.34%`). |
| *(C5 extra, not in C6 freeze)* `majority_side` | — | optional BL-style mixed-query option | C5 3-seed BL: `+3.50` (`±0.74`) / `+7.28` (`±0.77`) on heavily mixed, `<= 0.21` cost on other buckets (met C5 keep line) | Not exercised in C6 (excluded to keep C6 strictly frozen from C1–C4 alone); holdouts were `99.8–99.9%` unmixed anyway. |

**Unchanged from Round 1:** `min_group_size = 30`, `target_room_size = 10000`, `spring_weight = 1.0`, `chain_k = 15`, `chain_radius_frac = 0.45`, `novelty_cos1_percentile = 1.0`, `spacing_gap = 1.3`, `spacing_scale = 1.5`.

---

## 3. Additional Deliverables (Part A, C5, C7 Hunt World)

- **Part A (Round 2 record fixed):** Regenerated Round 2 B3 and B4 tables from raw JSONs via `r3_tables.py`, documented the hand-transcription errors in `r2-b3-learning.md`, `r2-b4-learning.md`, `r2-b5-learning.md`, and `r2-report.md` (all marked `Revised 2026-11-24 (round 3)`), withdrew Round 2's premature `1e` recommendation, noted `open_sky`/room-count baseline non-failure and seed-0-only query split, and clarified B5's upper branch was unexercised on fresh data.
- **C5 (BL mid-range diagnosis & `majority_side`, 3 seeds):** Confirmed on 3 paired seeds that `93.5%` of heavily mixed BL queries (`> 20` MONET in true top-100, `n=439`) had mixed old+new placement centroids sitting **`13.25` MONET room radii apart (`p90 = 42.12r`)**. Restricting each arriving row's 15-centroid placement to its majority side (old or new) met C5's keep criterion (`+3.50 ± 0.74` at 100 and `+7.28 ± 0.77` at 400 on heavily mixed; `<= 0.21` cost on the other two buckets; overall BL `93.24 / 84.80`, within `1.66 / 0.53` of `arm2_ft`), while being held outside `frozen-settings-r3.json` to preserve strict Tier 1 + replay freeze hygiene for C6.
- **C7 (Real selective 7-domain hunt world):** Built `surgery-r3-seq-e3dbal-flat` (`1,897` rooms = `1,805` MONET + `92` new across all 7 domains, `20,229,603` total images) from the C6 forward end state in `856.8 s`.
  - **LAN link:** http://gsv.local:8800/hunt-lab/data/cluster/surgery-r3-viewer/#world=surgery-r3-seq-e3dbal-flat
  - **Tile preservation:** **`1,815 / 1,815` (`100.0%`)** untouched MONET tile files (`247.1 MB`) verified SHA-256 byte-identical (`0` mismatches).
  - **Cumulative write amplification across 7 arrivals:** Per-room new files totaled `35.61 MB` (`552` files), while rewriting the `17` shared monolithic sidecars whole on each arrival totaled **`198.78 MB` (`84.8%` of `234.39 MB` written)** — quantifying the exact cost of leaving sidecars monolithic in `hunt-lab`.
  - **Real `8192 px` texture wall hit:** At `1,897` rooms, the `mid` atlas reached `7,912 × 8,280 px` (`fits_8192 = false`, rebuilding `mid-10.ktx2` + `mid-11.ktx2`).
  - **Licence-safe naming:** `41` commercial-safe rooms named via Haiku (`$0.01576`); `51` rooms from non-commercial datasets (`rxrx1`, `rxrx3`, `gz2`) named purely from local metadata (`0` non-commercial images sent to external APIs).
  - **Playwright verification:** `23` automated desktop (`1440×900`) and phone (`390×844`) screenshots across overview, all 7 new domain regions, 3 untouched MONET rooms, and `nct_crc` interior entry (`hasCell = true`) passed with **`0` JS page errors** and confirmed `midFits = false` at `maxTexture = 8192` live in WebGL (only the viewer's 3 standard optional `.gz` probes returned 404 before falling back cleanly to uncompressed sidecars).

---

## 4. What This Does Not Show

1. **Reliable novelty flagging across arbitrary arrival orders or densities.** `ood_ratio = d(x, c_0)/r(c_0)` failed badly on `nct_crc` alone (`5.69%` flagged -> `−27.39` pt miss) and swung `rxrx1` by `12` points depending on whether `bl250k` or microscopy arrived first. In addition, `frozen-settings-r3.json` unintentionally carried `novelty_ood_ratio_threshold = 1.35` / `overload_factor = 2.5` into C6 instead of the `1.15` / `2.0` used in C1–C5; C6 was intentionally touched only once after the freeze, so `nct_crc` at `1.15` was not re-evaluated. Replacing density-sensitive `ood_ratio` flagging with a density-independent novelty detector (or an arrival-level minimum coverage check) remains an open problem.
2. **An automatic trigger for multi-wave consolidation.** Neither `settled-1` nor `settled-2` met the 2-point line on `waves`, both hurt `trickle`, and `settled-1` churned `2.43M` unnecessary moves on `r24 whole`. Today, consolidation can only be triggered manually by an operator after a known multi-wave ingest completes (`operator_final_only`).
3. **Automatic separation of all far-novel domains to the map rim.** Rule `1r` moved `RxRx3` cleanly to the rim at zero score cost, but failed to separate `RxRx1` from Tier 1 pockets using the map's own 99th-percentile isolation gate.
4. **Generalization of C5's `majority_side` rule outside British Library.** `majority_side` met its C5 criterion on BL's mixed-query gap, but was not included in the C1–C4 freeze and has not been tested on Tier 1, growth replay, or mixed-origin holdouts.
5. **Any real run on the 104M (`2^20`) map.** C8 is a paper-only forecast; `raw_flag_rate` on `2^20`, PQ64 client recall on appended OOD centroids, NVMe gather time for `+34M` cell splits, and familiar-room refresh costs are explicit guesses until measured on 104M.
6. **Hunt-viewer scaling past `8192 px` or sharded sidecars.** C7 proved the `mid` atlas already breaches `8192 px` at `1,897` rooms and monolithic sidecars cause `84.8%` of cumulative world writes across 7 arrivals; fixing either requires `hunt-lab` viewer/format changes outside this plan.
7. **A second encoder (SigLIP 2).** Not rerun in Round 2 or Round 3.
8. **Human flight inspection of the C7 world.** Automated screenshots and interior checks ran; the owner has not yet flown `surgery-r3-seq-e3dbal-flat`.

---

## 5. Limits Used

### Resource Limits Used (from `r3/r3_limits.json`)

| Resource | Used | Plan Limit | Status |
| --- | ---: | ---: | :---: |
| Wall clock (`2026-11-24T22:28:00Z` -> `2026-11-25T07:03:26Z`) | 8.59 h | 16.0 h | within |
| New disk (`r3/` 16.86 GiB + `surgery-r3-*` 6.59 GiB) | 23.45 GiB | 90.0 GiB | within |
| `/data2` free space | 871.2 GiB | >= 150.0 GiB | within |
| Holdout raw downloads (deleted after verify) | 34.87 GB (max 22.24 GB) | 60 GB (max 25 GB) | within |
| GPU stage-hours (active kernels: 1.55 h) | 5.41 h | 10.0 h | within |
| CPU core-hours (estimated from script walls) | ~45 core-h | 120 core-h | within |
| Naming API spend (`41` Haiku rooms; `0` non-commercial sent) | $0.01576 | $3.00 | within |
| Kernel alerts (`nvidia_uvm` / `soft lockup` / `general protection`) | 0 | 0 | clean |

---

Regenerate these tables:
```bash
/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python /home/enjalot/code/latent-basemap/experiments/local_surgery_20261123/r3_tables.py --section report
```
