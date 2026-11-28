# S4 Learning Page: Room-Level 3D Diff Pages and Contrastive Names *(Revised 2026-11-24)*

**Run date:** 2026-11-24 UTC  
**Scope note *(Revised 2026-11-24)*:** S4 built **room-level 3D diff pages** (compact 32-vertex convex hulls, contact-sheet JPEGs for touched rooms, and contrastive VLM names), **not** full hunt worlds with picture tiles or mosaics. No picture tiles or mosaics were rebuilt in S4; the "tile shares" reported below are counted from the fraction of rooms that changed. Actual selective hunt-world tile rebuilding is tested in Round 2 Part B6.  
**Code (worktree `~/code/latent-hunt-lab-surgery`, branch `surgery-20261123`):**
- Builder: `pipeline/cluster/s4_surgery_pages.py`
- 3D viewer: `proto/cluster/surgery-view/index.html` (staged at `/data2/hunt-lab/cluster/surgery-view/index.html` with local Three.js and zero external CDN requests)
- Outputs: `/data2/hunt-lab/cluster/surgery-{t1,t2b,t3-rxrx1,t3-rxrx3,growth}/` (`24.0 MiB` total disk across all 5 worlds + viewer + contact sheets + screenshots)
- LAN URLs (served via existing port `8800` static server; no servers restarted, `~/code/latent-hunt-lab` untouched):
  - Tier 1: `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t1`
  - Tier 2B (British Library): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t2b`
  - Tier 3A (RxRx1): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t3-rxrx1`
  - Tier 3B (RxRx3-core): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=t3-rxrx3`
  - S6 Growth Replay (8-round slider): `http://gsv.local:8800/hunt-lab/data/cluster/surgery-view/index.html?tier=growth`

---

## 1. Per-Tier World, Stability, and Naming Summary

All untouched T0 rooms inherited their existing `e3w-dbal-l2` names and captions at **$0.00** cost (zero T0 rooms renamed). Only split and newly minted rooms were rendered as 4×3 (12-image, 160 px) contact sheets and sent to OpenRouter (`anthropic/claude-haiku-5.5`) with the captions of the 5 nearest existing rooms as contrastive context.

| Tier World | Total Rows | Unchanged T0 Rooms (Byte-Identical Names/Shells) | Split Rooms (Amber) | New OOD Rooms (Cyan/Teal) | Rooms VLM-Named | Naming Cost (USD) | Disk Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier 1 (`surgery-t1`)** | 19,334,153 | 1,547 / 1,556 (**99.42%**) | 27 | 176 | 60 / 203 *(top 60 by mass)* | $0.0269 | 5.9 MiB |
| **Tier 2B (`surgery-t2b`)** | 19,584,153 | 1,933 / 1,933 (**100.0%**) | 0 | 22 | 22 / 22 (**100%**) | $0.0098 | 3.4 MiB |
| **Tier 3A (`surgery-t3-rxrx1`)** | 19,459,663 | 1,933 / 1,933 (**100.0%**) | 0 | 13 | 13 / 13 (**100%**) | $0.0066 | 2.4 MiB |
| **Tier 3B (`surgery-t3-rxrx3`)** | 19,556,754 | 1,933 / 1,933 (**100.0%**) | 0 | 22 | 22 / 22 (**100%**) | $0.0118 | 4.3 MiB |
| **S6 Growth (`surgery-growth`)** | 19,334,153 | 1,549 / 1,556 (**99.55%**) | 164 *(24 T0-split + 140 novel-split)* | 45 | 0 *(inherited from `e3w-dbal-l2`)* | $0.0000 | 6.3 MiB |
| **Total** | — | **99.4–100.0%** unchanged | — | — | **117 VLM-named** | **$0.0551 / $5.00** | **24.0 MiB** |

- **Naming cost per room:** `$0.05508 / 117 = $0.000471` per touched room (`~0.047¢/room`, matching `e3w-dbal-l2`'s `$0.00026–$0.0005/room`).
- **Implied naming cost per million new novel rows:** at ~10,000 rows/room (~100 new rooms per 1M novel rows), naming touched rooms costs **~$0.047 per million novel rows** (and **$0** per million purely familiar rows that do not trigger splits).
- **Changed-room share (proxy for tile rebuilds; no picture tiles or mosaics were rebuilt in S4) *(Revised 2026-11-24)*:** On Tiers 2B, 3A, and 3B, **0% of existing T0 rooms** (`0 / 1,933`) changed — only the `13–22` newly appended rooms (`0.67%–1.13%` of final rooms). On Tier 1 (+24% corpus including 3 doubled domains and 12 novel domains), only `9 / 1,556` (`0.58%`) of T0 rooms split into `27` children alongside `176` new rooms (`11.6%` of final rooms changed, `99.42%` of T0 rooms untouched).

---

## 2. Sample Contrastive Room Names

- **Tier 1 (Withheld MONET):**
  - New: *Sparkling gemstone jewelry* (37,775), *Wild Rodents in Nature* (36,691), *Eyeglass temple close-ups* (35,716), *Sea Turtle Jewelry Products* (30,257), *Compact Tech Peripheral Products* (26,289), *Isolated Diamond Engagement Rings* (25,929).
  - Split (doubled domains): *Eiffel Tower Paris Sunsets* (20,986), *Dreamy Sylvan Deer Art* (20,263), *Street style long coats* (19,846), *Models in puffer jackets* (16,466).
- **Tier 2B (British Library 250K):**
  - New: *Antique Book Ornaments* (54,003), *Black-and-white book engravings* (32,202), *Rotated 19th-Century Engraved Plates* (26,772), *Engraved Geology and Mining Plates* (19,438), *Engraved Historical Book Portraits* (17,305), *Historic architectural engravings and plates* (13,958), *Engraved Church Furnishings Plates* (6,204).
- **Tier 3A (RxRx1 Microscopy):**
  - New: *Fluorescent cultured cell micrographs* (40,640), *RxRx1 cell painting fields* (37,482), *Spindle cell cluster fields* (19,192), *Green-speckled cell tiles* (18,312), *RxRx1 dense cell monolayers* (2,566), *Dim HepG2 monolayer fields* (1,256), *Dim blue filament micrographs* (1,254).
- **Tier 3B (RxRx3-core Microscopy):**
  - New: *HUVEC perturbation monolayers* (78,903), *Dense HUVEC red monolayers* (37,897), *HUVEC endothelial perturbation screen* (35,157), *HUVEC cell cluster fluorescence* (18,226), *Sparse HUVEC perturbation cells* (13,798).

---

## 3. Automated Playwright Verification

All five 3D diff pages (including two round-slider positions for S6 Growth Replay) were rendered via headless Chromium + SwiftShader WebGL at `1440×900`, verifying `window.__SURGERY_READY === true` and **0 console / page errors** across all 6 captures:

- `/data2/hunt-lab/cluster/surgery-view/shots/t1.png`
- `/data2/hunt-lab/cluster/surgery-view/shots/t2b.png`
- `/data2/hunt-lab/cluster/surgery-view/shots/t3-rxrx1.png`
- `/data2/hunt-lab/cluster/surgery-view/shots/t3-rxrx3.png`
- `/data2/hunt-lab/cluster/surgery-view/shots/growth-r4.png`
- `/data2/hunt-lab/cluster/surgery-view/shots/growth-r8.png`

*(Note: During first Playwright verification, `OrbitControls.js` returned 404 because the local `vendor/three/addons` subset does not include `controls/`. Replaced with a self-contained inline spherical orbit/pan/zoom controller in `surgery-view/index.html` and re-verified 0 errors on all 6 captures.)*
