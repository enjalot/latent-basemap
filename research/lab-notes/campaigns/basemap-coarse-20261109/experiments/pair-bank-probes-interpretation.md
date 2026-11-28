# A3 — full-bank interpretation

Completed November 09, 2026, 12:36 AM EST.

Expanding the ranking bank from65,536 to all2M A anchors improves both proportional recalls and reduces Tail10% in all four source/reference cells, with beneficial paired intervals throughout. R0.1% gains19.074–23.153 percentage points; R1% gains3.669–4.876 points. Initial tensors,8192-update warmup, original-bank gradient calibration and numerical coefficient match exactly. This supports a material bank/sampling effect under the tested recipe, not a unique attribution to coverage alone or proof that previous failures were solely memorization.

Against matched short residual MSE, full-bank RANK still loses R0.1% in every cell (3.390–4.320 points), while improving R1% (0.990–1.926 points) and Tail10% (0.952–1.997 points). All these intervals exclude zero. Against M1, R0.1% remains lower and tails are smaller throughout; R1% changes are unresolved. No strict all-metric win. Common point utility rises from0.720679 for small-bank RANK to0.809832, close to MSE's0.812854 but below the existing14.19MB export's0.830782.

| Paired difference | R0.1% pp [95%] | R1% pp [95%] | Tail10% pp [95%] |
| --- | ---: | ---: | ---: |
| openalex/RES34_RANK_FULL_PB__none/2000000--minus--openalex/RES34_RANK_PB__none/2000000 | 19.0739 [18.3903, 19.7721] | 4.8763 [4.4580, 5.2913] | -1.3851 [-1.6406, -1.1328] |
| openalex/RES34_RANK_FULL_PB__none/2000000--minus--openalex/RES34_MSE_PB__none/2000000 | -4.3197 [-4.8617, -3.7858] | 1.9255 [1.5853, 2.2770] | -1.9759 [-2.2298, -1.7269] |
| openalex/RES34_RANK_FULL_PB__none/4000000--minus--openalex/RES34_RANK_PB__none/4000000 | 20.6722 [19.9528, 21.4014] | 4.8112 [4.3848, 5.2507] | -1.2793 [-1.5381, -1.0238] |
| openalex/RES34_RANK_FULL_PB__none/4000000--minus--openalex/RES34_MSE_PB__none/4000000 | -3.8542 [-4.3945, -3.3203] | 1.8213 [1.4567, 2.1891] | -1.9971 [-2.2673, -1.7367] |
| monet/RES34_RANK_FULL_PB__none/2000000--minus--monet/RES34_RANK_PB__none/2000000 | 22.7197 [21.8978, 23.5352] | 3.6686 [3.2536, 4.0951] | -0.7829 [-1.0417, -0.5257] |
| monet/RES34_RANK_FULL_PB__none/2000000--minus--monet/RES34_MSE_PB__none/2000000 | -3.7907 [-4.3376, -3.2503] | 0.9896 [0.6299, 1.3558] | -0.9701 [-1.2028, -0.7438] |
| monet/RES34_RANK_FULL_PB__none/4000000--minus--monet/RES34_RANK_PB__none/4000000 | 23.1527 [22.3193, 23.9714] | 3.7126 [3.2992, 4.1260] | -0.8496 [-1.1019, -0.5990] |
| monet/RES34_RANK_FULL_PB__none/4000000--minus--monet/RES34_MSE_PB__none/4000000 | -3.3903 [-3.9258, -2.8678] | 1.0970 [0.7438, 1.4583] | -0.9521 [-1.1800, -0.7340] |

Both full banks contain all2M unique A anchors, preserve all six65,536-row prefix arrays exactly, and have zero FP64 rank discrepancy at all eight registered witness positions. Every new fit has a34,085,759-byte package, zero clipped updates, and passed model/head/coordinate/request audits. CUDA warm singleton medians are5.116ms OpenAlex and5.144ms MONET, excluding encoder/PCA/runtime. Source graphs are absent from placement.

All18 A3 tasks passed. The round cost0.550426 GPU-stage hours, including0.119339 fit-stage hours. Graph preparation is not fitting credit. At completion, cumulative totals are3.953107GPU-stage,3.317570fit-stage and7.447674CPU-core hours. The CPU total includes concurrent W0 preparation and prior failures; no exclusive CPU attribution is claimed. The two repaired E1 failures remain recorded. Independent scalar claims review passed; root adopts these bounded claims. Numerical verification remains root-owned.

The next combined round tests a131072-update full-bank recipe against existing matched-length MSE, and separately probes lower-rate warm MSE/standard-dose/lower-dose ranking from E1. Each answers a remaining question after A3; neither assumes a coarse victory or a general plateau. Exact registrations and the common resource admission precede launch. No longer warm fit is admitted.

All pointwise95% paired-family intervals are exposed and selection-unadjusted, conditional on one instance. Both sources,2M direct A support plus inherited4M teacher exposure,2M/4Mreferences, all6656panels and six budgets are retained. Sealed rows255000+, confirmation sets and predecessor reserves remain closed. [All estimates, package bytes and request timings](pair-bank-probes-learning.md).
