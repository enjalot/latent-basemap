# 2026-11-26 — Plato round 3 (text onto the 19.3M image map, short text and room names, layout transfer across encoders, append for skipped pairs, converged translator)

**Machine:** GSV
**Plan:** `guides/plan-plato-round3-20261126.md` | **Report:** `research/campaigns/plato-20261126/r3-report.md`
**Assets:** `gsv:/data2/latent-basemap-research/plato-20261126-r3/` (`frozen-settings.json` + `settings-archive/` + `settings-changes.jsonl`, `ledger.jsonl`, `resources.json`, `v1/`, `v2/`, `u3/`, `u4/`, `x1/`, `logs/`); code `gsv:~/code/latent-basemap/experiments/plato_20261126/r3_*.py`

## Run facts

- Settings built by `r3_freeze.py` from round 2's final freeze `a3be3c4c…` → `a0c03446…` (diff in `logs/freeze_initial.log`); not amended. Every result JSON carries the hash; `r3_tables.py` verifies each before rendering.
- Own lease (round 1/2's fail-closed logic) on `coordination/gpu-plato-r3-20261126.json` and the round-3 ledger; round-2 module writers patched at runtime to round 3's write guard (refuses rounds 1/2, ruler-20261109, hunt-lab, monet, /data/embeddings, /data/chunks).
- Units (`systemd-run --user`, MemoryMax 60–90G, RuntimeMaxSec 3x forecast, OMP_NUM_THREADS=1): `r3-v1` 5 min, `r3-v2` 13 min, `r3-u3` 52 min, `r3-check-v1` 2 min, `r3-u4` 14 min, `r3-x1` 4 min. GPU 1.43 stage-h, CPU 6.9 core-h, peak in-process VRAM 9.8 GiB, folder 5.9 GiB, wall 1.7 h at report time. No kernel alerts.
- Reproductions: retrained T5 translators give round 2's ambient opposite-modality shares exactly (28.12/28.49/28.44%); re-placing held-out images reproduces the 19.3M map's positions (max 3.2e-4); `native-aligned` reproduces round 1's `native-B-procrustes3d` B15/A15 to 2 decimals on 4 pairs; U4's random half equals round 2's manifest. Self-check of V1 seed 42 with separate scoring code: 76.10 vs 76.10 (150-room six-room), 54.55 vs 54.55 (2,049-room).

## Findings (numbers from the generated pages)

- **V1 missed:** translate-place six-room 76.1–76.2% at 150 rooms (line 80) and 54.5% at 2,049 rooms (line 50); in-room 63.7% / 39.2%; ridge 70.0 / 42.1; controls 4.3–4.8 / 0.3–0.4 (mass 4.2 / 0.30). Landing distance median 1.08, p90 12.2 room radii (2,049 level). Translated captions' cosine to nearest fine centroid median 0.837 vs images 0.875; 13–14% below images' 5th percentile.
- **V2 met:** place − retrieve (full 19.3M gallery) −1.9 to −2.9 pts on all four measures. SigLIP 2 retrieve (restricted 100K gallery) 77.95 / 59.29 six-room vs translator retrieve 77.74 / 56.35; SigLIP top-1 own image 59%.
- **V3 met narrowly:** augmented translator, 5-word prefixes, 150-room six-room 60.39–60.51% (line 60); V1's translator 51.8%; shuffled 4.1%. 3 words 40.4 → 50.3 with augmentation; 10 words 68.3 → 71.3; full captions 76.1 → 75.8.
- **Room names (1,805 Haiku names, measurement):** land in their own world room 40–42% (mass 0.055%), room or 5 nearest 57–60%; map plurality room six-room 70–71% (150) and 51.5–53.8% (2,049).
- **Pairs scaling (held-out 10K):** 150-room six-room 73.8 / 74.9 / 76.1 / 76.8% at 25K / 50K / 100K / 200K pairs; 2,049-room 49.0 / 51.8 / 54.3 / 55.9%; opposite-modality share at N=10K 41.6 → 46.1% (image queries 45 → 68, caption queries 38 → 24).
- **U3 met for text, missed for vision:** `transfer` (re-average A's fine centroids over members' B vectors, keep 3D positions, no training) Qwen3→Jina map ratio15/100 0.993/0.994, room kept 0.917, median move 0.00 radii; Nomic 1.005/0.978, 0.885. CLIP→SigLIP 2 map 0.907/0.915 but kept 0.749. SigLIP 2 / CLIP → DINOv2 M1: ratio100 0.62 (B15 ratio >1.19 from tiny M1 centroids). Refits (1/3/10 e-means epochs) raise ratio100 above 1 on text but drop kept to 0.70–0.76; no refit meets U3. Old encoder's A15 drops 22.3 → 20.2 / 19.0 (Jina), 15.1 → 6.7 (SigLIP), 24.1 → 11.8 / 8.8 (DINOv2).
- **U4:** append misses for Qwen3→Jina (ratio15 0.82, ratio100 0.84, native −0.5), CLIP→SigLIP 2 (0.49 / 0.58, native −2.6/−3.9), SigLIP 2→CLIP (0.68 / 0.73, native −1.3/−1.7); met for Jina→Qwen3 (0.91 / 0.98, native −0.4) but ridge meets it too (0.911 / 0.974).
- **X1:** cap ×8: Qwen3→Jina stops by patience at 18,500 steps (best 16,500; r2 cap 7,024), A400 75.06 vs 74.15 capped (+0.91 [+0.82, +1.00]); SigLIP 2→DINOv2 stops at 21,000 (best 19,000; r2 cap 12,000), A400 64.29 vs 63.42 (+0.86). Own-400 vs whitened still −1.25 / −1.41. Long run minus r2 100K translator at A400: +3.63 / +8.16 (T2 line 3.0; one seed, measurement).

## Incidents / lessons

- None blocking. The first freeze log was truncated by piping through `head` (SIGPIPE on tee); the freeze was deleted and rebuilt before any step ran.
- Shuffled-pair controls sit at their ridge-shuffled start (expected); no real translator stalled.
- M1's 2^18 centroids on the 2M set have ~7 members each, so transferred centroids act almost like rows: close-range scores exceed native while middle range collapses. Any centroid-transfer test should check middle-range scores, not k=15 alone.
