# Card: DINO ladder 6M rung — residency experiment (full-1536 vs PCA-768)

**Status:** owner spec via overseer 2026-09-06 (authoritative; the ladder card previously existed only as the BACKLOG.md sketch). BUILT + launched 2026-09-06 (chained behind the DINO endgame + reception; ~8-10h overnight).

## Question
Does halving the DINO dim (1536→768 via PCA) preserve map quality? The 30M-DINO device-residency decision needs it: int8 at 1536 = 46GB (breaks 32GB residency); at 768 = 23GB (fits). Measure the cost in v2 FFR + held-out reception at 6M.

## Draw (monet_draw_6m.py → /data2/monet/random-dino-6m/)
Nested, single-variable growth (same pattern as the 4M CLIP design): members = random-2m (2,008,321, nested ⊂ 6M); the +3,991,679 addition drawn **uniform-deterministic (seed 42) from the FULL 103.8M column** (pool+complement, provenance-joined, split at 19,344,847). Composition recorded (pool 2,687,372 / complement 3,312,628); sscd_nn baseline (pool-portion; complement has none). val/test = 200K each, disjoint, seed-43, from the full column outside the 6M union. DINO f16 substrate gathered across both columns.

## Two arms (each its OWN knn/fuzzy — different dim)
- **(a) full-1536:** champion recipe (md000/dose4/rankneg 1.5M=25%/bs16k/pos0.10/fneg1.0/tanh4.0), fp16 substrate.
- **(b) PCA-768** (exp_dino_6m_pca.py): PCA fit on the 6M draw ONLY (exact: batched mean+cov+eigh on GPU), **saves components 1536×768 + mean** (a projection head MUST apply this preprocessing at inference), transform → renorm → fp32 substrate. Same recipe.

## Scoring (exp_dino_6m_score.py, per arm)
- v2 FFR on own truth: `quick_ffr_v2(coords, arm/edges-k15-fuzzy.npz, 6M)`.
- held-out reception recall@15: val (never trained) projected through the champion head; recall of its 15 high-D NN among the 6M training rows (faiss IP) vs its 2D 0.1%-disc. PCA arm: val PCA-transformed+renormed first.
- wall clock + VRAM (snapshotted in the driver).

**Ladder table (2D heads; no 3D at 6M — owner can ask):** 2M (existing 0.855 v2) → 6M-1536 → 6M-768. Output: `gsv:/data/latent-basemap/sandbox/dino-ladder.json`.

## Winner 3D twin (owner 2026-09-07) — auto-chained after the 2-arm comparison
**PREREGISTERED decision rule (stated before scores land, matches the standing regression-gate convention):** winner = **PCA-768 IF** its v2-FFR deficit ≤0.02 **AND** its held-out-reception deficit ≤0.02 vs full-1536 (compression is ~free → take the residency win), **ELSE full-1536**.

The winner gets a 3D twin: reuse that arm's graph via symlink (edges + knn, dimension-independent), n_components=3, same champion recipe/seed, checkpointed (CHECKPOINT_EVERY_EPOCHS=1, max-loss 1 epoch), isolated dir (`monet-random-dino-6m[-pca768]-3d`), ~3h. Auto-fires via a SEPARATE unit (`run_dino_6m_3d.sh`) that waits for the ladder + flock — no manual handoff, no editing the running ladder driver. Score: FFR-3D + held-out reception + the **3D-bonus datapoint** (3D v2FFR − winner 2D v2FFR): does DINO's compressed +0.017 3D bonus (2M legacy) persist at 6M? → `dino-6m-3d-twin.json`. Then the MiniLM mix pilot.

## Ops
Driver `run_dino_6m.sh` under flock, fail-closed, per-arm resumable. Runs `CHECKPOINT_EVERY_EPOCHS=1` → per-epoch checkpoints + auto-resume (bitwise-invisible, core.py #11); **max loss on interrupt = the current epoch** (owner safe-preemption requirement met). RAM: the `prenormalized` flag skips the _norm no-op on the L2=1.0 substrate → 6M×1536 load peaks ~36GB (not 72GB), so knn+train run SAFE alongside the CPU reception (~34GB) in 85GB avail — no wait-guard needed; both units MemoryHigh-capped (ladder 56G, reception 44G). ~8-10h. Feeds the 30M flagship decision.
