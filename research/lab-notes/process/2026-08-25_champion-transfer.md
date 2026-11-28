# 2026-08-25 — Champion-transfer suite (Phase 1) + rank25 fraction-scaling verdict

**Machine:** GSV
**Driver:** `gsv:/data/latent-basemap/sandbox/branch_suite.sh` (autonomous decision-rule branch)

## What ran

The champion recipe developed on MiniLM-2M was transferred, unchanged except space, to three
image/text embedding spaces at 1–2M rows. Each arm is a single seed-42 sandbox train (quick_ffr@0.1%),
compared to that space's **transductive ceiling** = upstream umap-learn 0.6dev on the same substrate/truth.

## Champion recipe (space-invariant)

`md000` (a=1.9328, b=0.7905) · **dose ×4** (10.86 draws/edge at bs16k) · `fneg_weight=1.0` ·
`neg_tanh_gamma=4.0` (neg-loss cap) · `pos_ratio=0.10` · **rankneg** (fraction-scaled window, see below) ·
`batch_size=16384`. BASE: hidden_dim 2048, 3-layer residual_bottleneck, uniform positive sampling.

## Scoreboard — champion FFR vs transductive ceiling

| space | rows | champion FFR | ceiling (0.6dev) | % of ceiling | rankneg window | wall |
| --- | --- | --- | --- | --- | --- | --- |
| MiniLM-mixed | 2M | 0.4646 (bs16k; 0.4600 base) | 0.4798 | 96.8% | 500K (25%) | — |
| jina-multi | 2M | 0.6426 | 0.6779 | 94.8% | 500K (25%) | 88 min |
| sisap-CLIP | 2M | 0.6696 | 0.6701 | **99.9%** | 500K (25%) | 105 min |
| BL-SigLIP | 1M | 0.5375 | 0.5677 | 94.7% | 270K (27%) | 59 min |

The recipe recovers 94.7–99.9% of the achievable (transductive) FFR in every space — it is space-robust,
not MiniLM-overfit. sisap-CLIP is essentially at ceiling.

## rank25 verdict — rankneg belongs in the recipe WITH a fraction-scaled window

At 6.25M the **fixed 500K** rankneg window (only 8% of N) dragged FFR to **0.4145** (below norank).
Removing rankneg (`norank`) gave **0.4848**. Setting the window to **25% of N = 1,562,500** (`rank25`)
gave **0.4981** — **+0.0133 over norank**. So the earlier "rankneg hurts at scale" reading was a
FIXED-window artifact, not rankneg itself.

**Rule adopted:** `rankneg_window = 25% of N` (2M→500K, 1M→~270K, 6.25M→1.5625M). Fraction, not constant.
This rule is now baked into the champion arms across spaces and into the deferred jina-6m h4096 arm.

## Assets (gsv:)

- `gsv:/data/latent-basemap/sandbox/jina-multi-2m/champion-bs16k/`  (0.6426)
- `gsv:/data/latent-basemap/sandbox/sisap-clip-2m/champion-bs16k/`  (0.6696)
- `gsv:/data/latent-basemap/sandbox/bl-siglip-1m/champion-bs16k/`   (0.5375)
- `gsv:/data/latent-basemap/sandbox/2m-knobs/umap-md000-x4bs16k-winner/`  (MiniLM 0.4646, fp16)
- rank25 diagnostic: `gsv:/data/latent-basemap/sandbox/6250k-knobs/{umap-md000-x4bs16k-winner-rank25,-norank}/`
- review page: `gsv:~/.agent/basemap-maps/sandbox/`

## What's next (same night)

Phase-2 per-space capacity width curves (jina/sisap/BL) → jina-6m (champion + efficiency) → then the
autonomous **P-plan** (P1 int8-residency parity @2M · P2 jina/MiniLM OOD register probes · P3 curation
validation loop · P4 dose-vs-N + rankneg-fraction ladders) → h4096 capacity-curve calibration.
