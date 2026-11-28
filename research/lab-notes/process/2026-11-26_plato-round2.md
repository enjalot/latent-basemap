# 2026-11-26 — Plato round 2 (translators, map upgrade, joint atlas, text room ceiling, image–caption gate)

**Machine:** GSV
**Plan:** `guides/plan-plato-round2-20261126.md` | **Report:** `research/campaigns/plato-20261126/r2-report.md`
**Assets:** `gsv:/data2/latent-basemap-research/plato-20261126-r2/` (`frozen-settings.json` + `settings-archive/` + `settings-changes.jsonl`, `ledger.jsonl`, `manifests/`, `t1/`…`t5/`, `logs/`); code `gsv:~/code/latent-basemap/experiments/plato_20261126/r2_*.py`

## Run facts

- Settings built by `r2_freeze.py` from round 1's final freeze `e72d529c…` → `efe81ddc…`; amended by code: chosen loss (`092c520d…`), T2 block (`474927ac…`), docked margin for `nomic_to_jina` (`807f3529…`) and `clip_to_dino` (`75a7749b…`), T5 map settings (`a3be3c4c…`). Every result JSON carries the hash it ran under; `r2_tables.py` verifies each against the archived freeze.
- Own lease (round 1's fail-closed logic) on round 2's coordination file `coordination/gpu-plato-r2-20261126.json` and ledger; round 1's modules patched at runtime only (lease/ledger names), files unchanged. No kernel alerts (journal checked at every lease).
- Jobs: `plato-r2-t1` (T1, 57 min), `plato-r2-rooms` (T3 16 min, 19.3M confirm 24 min, T4 5 min), `plato-r2-t2t5` (T2 nomic 6 min, T2 clip 18 min, T5 2 min), `plato-r2-seedext` (T2 addendum), `plato-r2-t5maps` (T5 joint maps). All under `systemd-run --user` with MemoryMax 90G, CPUQuota 1200%, timeouts 3x forecast.

## Findings (numbers from the generated pages)

- **T1:** translator beats whitened Procrustes on the target's 400 nearest at 100K on every pair (+1.9 to +21.4 pts; SigLIP 2→DINOv2 +21.4, CLIP→DINOv2 +17.6), but loses >1 pt of the arriving encoder's own 400 on five pairs → rule T1 met only for Nomic→Jina (+8.7, own +0.8) and CLIP→DINOv2 (+17.6, own −0.7). Loss chosen on validation: `cos` (nce never left step 0 on Qwen3→Jina).
- **T1 rule T2:** full pool over 100K: +5.3 to +7.3 pts on the vision pairs and +3.3 on Nomic→Jina (met); +2.8 Qwen3→Jina, +2.0 Jina→Qwen3 (missed). Ridge/whitened gain ≤0.6 over the same step. All 21 full-pool runs stopped at the 12,000-step / 8-epoch cap.
- **T1 map stage:** translator queries on round 1's frozen maps: SigLIP 2→DINOv2 A15 14.6 (round 1 whitened Procrustes 4.5; native 24.1); Qwen3→Jina 20.0 (18.2; native 22.3).
- **T2 (U1, U2 missed on both pairs):** random-half append: Nomic→Jina arriving/native ratio at 15 0.69–0.71, native −1.3 pts; CLIP→DINOv2 0.26, native −6.4 pts. Docked margin recalibrated to 0.05 on both pairs. Topical (map cut to centroids outside withheld rooms): surgery-docked vs append on withheld-room arrivals +0.23 [−0.72, +1.16] with 24% false minting (Nomic, first seed, whose translator stalled at ridge); −0.57 [−0.83, −0.32] with 2.2% (CLIP). Seed addendum (Nomic seeds 43/44): −1.16 and −0.95, false minting ~6%.
- **T3 (A1):** joint partition meets both lines: DINOv2↔CLIP up to K=150 (19.3M: regret 0.028/0.047 six-room), DINOv2↔SigLIP 2 up to 1800, CLIP↔SigLIP 2 and Jina↔Qwen3 up to 8192; random control ~1.0 everywhere. Own-B control does not fail at K=150 for DINOv2↔SigLIP 2, CLIP↔SigLIP 2 (and at 19.3M for DINOv2↔CLIP), nor for text at any K.
- **T4:** Jina↔Qwen3 passes round 1's rule at 16,384 / 32,768 / 65,536 rooms (AMI ratio 0.840 / 0.843 / 0.845; excess containment 0.892 / 0.885 / 0.874).
- **T5:** gate triggered: translator-cos 28.35% opposite-modality share at k=15, N=100K (image queries 50.3%, caption queries 6.4%); nce 14.0%; ridge 3.60% (round 1 reproduced); shuffled 0.97%. Joint 3D maps (3 seeds): 42.4% opposite-modality at 100K, symmetric, modality AUC 0.50, DINOv2 B15 retention 0.99; matched-pair median 3D rank ~216.

## Incidents / lessons

- A ridge-start translator can stall: best checkpoint stays at step 0 (T1 Jina→Qwen3 at 25K, two seeds; T2 topical Nomic seed 42). Keeping the best checkpoint makes it equal to ridge, not worse, but freezing a decision to one seed exposed it. Lesson: freeze multi-seed decisions, not first-seed ones.
- Round 1's six-room window is a dense K×K matrix; at K=65,536 it needs ~50 GB. Replaced by a blockwise GPU top-k (checked identical at K=8192).
