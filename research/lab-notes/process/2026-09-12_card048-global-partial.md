# Card048 — global metrics, partial fixed frontier

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card048-global/partial/`; [protocol](2026-09-12_autonomous-24h-followups/card048-global-diagnostic-plan.md); [independent audit](2026-09-12_autonomous-24h-followups/card048-partial-audit.json).

Ten of thirteen predeclared heads are currently scored. All use the same 1,800-point development panel; the remaining 4M endpoints and half600K are pending. The independent audit passes 121 checks. Total producer/auditor orchestration takes 8.94 seconds on CPU and zero GPU time; scorer peak RSS is 903 MiB. The complete report is queued after all five frozen snapshots per 4M arm are audited.

The rank3 PCA optimum reconstructs only **3.7079%** of centered feature variance. Current maps reconstruct **1.4164–1.6771%**, while their TriMap global scores are **0.9765–0.9791**. Even a constant map would score **0.9622** under this formula on this panel. Thus a score near 0.98 is not 98% information preservation. The residual-based normalization has a compressed range here.

Broad pairwise-distance Spearman correlation is **0.1371–0.1612**. This is a different property from retaining local encoder neighbors within an inspection budget. The neighborhood/radius numbers below come from the existing 10,660-query instrument; continuity and the new global metrics use the 1,800-point panel. No new gate, checkpoint choice, semantic claim or significance test is attached to these comparisons. The 1,619,100 pair distances are dependent.

| Head | Broad distance rho | Global score | Variance reconstructed | Existing B250 |
|---|---:|---:|---:|---:|
| 2m-ordinary-400000 | 0.1507 | 0.9765 | 1.416% | 0.7547 |
| 2m-half-400000 | 0.1577 | 0.9772 | 1.483% | 0.7601 |
| 2m-full-400000 | 0.1371 | 0.9783 | 1.599% | 0.7562 |
| 4m-ordinary-100000 | 0.1476 | 0.9786 | 1.625% | 0.7498 |
| 4m-ordinary-200000 | 0.1576 | 0.9770 | 1.465% | 0.7529 |
| 4m-ordinary-400000 | 0.1505 | 0.9769 | 1.457% | 0.7533 |
| 4m-ordinary-600000 | 0.1440 | 0.9781 | 1.575% | 0.7587 |
| 4m-half-100000 | 0.1612 | 0.9791 | 1.677% | 0.7507 |
| 4m-half-200000 | 0.1602 | 0.9775 | 1.518% | 0.7564 |
| 4m-half-400000 | 0.1585 | 0.9784 | 1.605% | 0.7580 |

The 2M half-radius result is slightly higher than ordinary on both new descriptive metrics, but full-radius ranks differently across reconstruction, distance ordering and recall. The incomplete 4M frontier must not be used to select a checkpoint. Cross-support comparisons also change graph and rank-negative window. These results sharpen the explanation of what our quality claims mean; they do not invalidate or strengthen the frozen promotion gates.
