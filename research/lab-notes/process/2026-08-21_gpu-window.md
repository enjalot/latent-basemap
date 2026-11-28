# 2026-08-21 — owner GPU window: wiki embed, aesthetic cross, ParamRepulsor, 0.6dev sweep

**Machine:** GSV. Auto-launched at the seed43 (B1) seal by `window-waiter-20260821`;
driver `gsv:~/code/latent-basemap/experiments/sandbox/run_window_20260821.sh`
(commit f94817f + fixes ed23868/875f1ea). All sandbox reads, single seed 42,
no sealed claims. Instrument: quick-FFR@0.1% against the sealed 2M exact-k15
fuzzy truth unless noted. Promoted ×2 baseline (`umap-md000-x2-fneg10`) = 0.3378.

## 1. Wikipedia embedded (permanent probe corpus)

41,969,857 chunks × 384 fp16 in **67 min** (~10.6K chunks/s, bs 2048) →
`gsv:/data/embeddings/wikipedia-en-chunked-120-all-MiniLM-L6-v2/train/` (41
shards, row-parallel with the chunk parquets; title/url join by shard+row).
Projections through the canonical maps: `gsv:/data/latent-basemap/projections/wiki/`.

## 2. Aesthetic × fneg cross (owner picks)

fneg (w=1.0) recovers +0.023–0.032 FFR on every looser kernel, and the looks
survive (gcauchy keeps its landmass + gains interior structure):

| arm | FFR | fneg-free counterpart |
| --- | --- | --- |
| umap-md005-x2-fneg10 | **0.3299** | 0.2997 |
| umap-md020-x2-fneg10 | 0.2951 | 0.2723 |
| gc-a2-md000-x2-fneg10 | 0.2878 | 0.2561 |
| gc-a2-md005-x2-fneg10 | 0.2705 | (new) |
| gc-a2-md020-x2-fneg10 | 0.2325 | (new) |

md005+fneg = near-promoted FFR with a continuous textured silhouette — the
standout aesthetic candidate. Within gcauchy, min_dist only costs.

## 3. ParamRepulsor (upstream be8df72, defaults, 2M)

quick-FFR **0.1677**, 17 min fit. Hard repulsion → tight scattered clumps,
neighborhoods torn apart. NOTE: the R0270 evidence-round lock
(`paramrepulsor-cu124.lock.txt`) pins torch cu124 = **no sm_120 kernels, cannot
run on the 5090**; sandbox used a cu128 variant env
(`gsv:/data/latent-basemap/paramrepulsor-env`, divergence in fit_info.json).
R0270 needs a cu128 lock (logged with the manager session).

## 4. umap-0.6dev sweep (7 arms; mechanisms in core commit f94817f)

- **tanh cap WINS: fneg10+tanh4 = 0.3690** (+0.031 over promoted; first
  sandbox beat of the promoted baseline since fneg). Promotion candidate —
  needs seed replicates + ladder before any recipe talk.
- anneal25 = 0.3329 (−0.005, a wash; drop).
- rank-window hard negatives replacing fneg: 100K **0.1534** / 200K 0.2303 /
  500K **0.3254** — monotone in window width; upstream's default-width hard
  negatives are destructive in our BCE recipe; 500K (±25% of corpus) edges
  past the uniform no-fneg baseline (0.3189). +fneg interaction at 200K =
  0.2752 (no synergy).
- exclusion arm refused (fail-closed): fuzzy-union graph isn't fixed-k
  source-major. Correct refusal; arm unrunnable on this substrate as designed.

## 5. Upstream umap-learn 0.6dev itself (CPU, transductive)

- **500K cross-check** (same rows, same induced truth, disc=500): upstream
  **0.5257** vs sealed R0265 slice 0.4002 vs md005-fneg slice 0.3496.
  0.9 min wall.
- **Full 2M** (same truth as all arms): upstream **0.4798** in **2.7 min CPU**
  vs our best 0.3690. Envs: `gsv:/data/latent-basemap/umap06dev-env` (clone
  HEAD 67ca365; readonly-memmap gotcha: pynndescent numba rejects readonly
  arrays — pass a writable copy).

**Reading:** the transductive ceiling at 2M is ~0.48; we pay ~0.11 for a
projectable, reusable, scalable atlas. 0.6dev's package (calibrated forces +
label-prop init) is far stronger than its parts transplanted (rankneg).
**v2 idea with a measured prize: distill 0.6dev teacher layouts into the
parametric encoder** (+0.11 headroom at 2M; 0.6dev pace ⇒ a 50M teacher
layout ≈ 1–2h CPU, 77 GB fp32 fits RAM).

## Next

- Owner verdicts: review-page stars (md005+fneg? tanh promotion track?),
  BL SigLIP phase, B2 (seed44) release.
- tanh4 follow-ups if pursued: seeds 43/44 at 2M + gamma sweep + 6.25M rung.
- Teacher-distillation sandbox design (0.6dev targets → encoder).
- Review page: gsv:~/.agent/basemap-maps/sandbox/ (grouped by technique).
