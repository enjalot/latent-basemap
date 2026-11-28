# A4 — longer full-bank training

Extending the residual full-bank ranking recipe from 32,768 to 131,072 updates lowers R0.1% in all four source/reference cells: paired losses range from 2.660 to 3.949 percentage points, with intervals excluding zero. OpenAlex Tail10% improves by 0.591–0.680 points; MONET tail changes and all R1% changes are unresolved. A longer horizon does not remove the ranking tradeoff under this recipe. This is a fresh fit with a stretched cosine schedule and recalibrated coefficient, so the comparison concerns the full horizon recipe, not isolated extra optimizer steps.

Against matched-length residual MSE, ranking improves R1% and Tail10% but lowers R0.1% in all four cells, with resolved paired intervals throughout. Against the fixed M1 target, R0.1% remains worse and tails are smaller throughout; the registered strict all-metric criterion is not met. Common point utility is 0.799493, below short full-bank ranking (0.809832), matched-length MSE (0.818762), and the unchanged 14.19 MB E1 export (0.830782). These are exposed selection statistics, not adjusted tests.

| Paired difference | R0.1% pp [95%] | R1% pp [95%] | Tail10% pp [95%] |
| --- | ---: | ---: | ---: |
| openalex/RES34_RANK_FULL_U131__none/2000000--minus--openalex/RES34_RANK_FULL_PB__none/2000000 | -3.4587 [-3.9714, -2.9395] | -0.2799 [-0.6803, 0.1188] | -0.6803 [-0.9115, -0.4557] |
| openalex/RES34_RANK_FULL_U131__none/2000000--minus--openalex/RES34_MSE_U131__none/2000000 | -9.3473 [-9.9626, -8.7207] | 1.4762 [1.0547, 1.9027] | -2.7051 [-3.0078, -2.4105] |
| openalex/RES34_RANK_FULL_U131__none/4000000--minus--openalex/RES34_RANK_FULL_PB__none/4000000 | -3.9486 [-4.4987, -3.3952] | -0.1872 [-0.5990, 0.2279] | -0.5908 [-0.8382, -0.3499] |
| openalex/RES34_RANK_FULL_U131__none/4000000--minus--openalex/RES34_MSE_U131__none/4000000 | -9.2969 [-9.9479, -8.6344] | 1.4453 [1.0140, 1.8815] | -2.6432 [-2.9557, -2.3372] |
| monet/RES34_RANK_FULL_U131__none/2000000--minus--monet/RES34_RANK_FULL_PB__none/2000000 | -2.6595 [-3.1885, -2.1126] | -0.1904 [-0.5208, 0.1432] | -0.0293 [-0.2376, 0.1807] |
| monet/RES34_RANK_FULL_U131__none/2000000--minus--monet/RES34_MSE_U131__none/2000000 | -8.3968 [-9.0397, -7.7572] | 0.6478 [0.2686, 1.0303] | -1.1637 [-1.4128, -0.9163] |
| monet/RES34_RANK_FULL_U131__none/4000000--minus--monet/RES34_RANK_FULL_PB__none/4000000 | -2.8369 [-3.3691, -2.2965] | -0.1432 [-0.4753, 0.1888] | 0.0033 [-0.2132, 0.2165] |
| monet/RES34_RANK_FULL_U131__none/4000000--minus--monet/RES34_MSE_U131__none/4000000 | -8.0599 [-8.6882, -7.4365] | 0.7585 [0.3743, 1.1377] | -1.1377 [-1.3883, -0.8952] |

Both new packages are 34,085,759 bytes. Warm CUDA singleton medians are 5.000 ms for OpenAlex and 5.090 ms for MONET, including canonical-input transfer and frame application but excluding the upstream encoder/PCA and shared runtime. Both fits have zero clipped updates. All model, head, package, restart, coordinate and request audits passed. Each fit uses all 2M direct A rows, the fixed full 2M pair bank, and the original small bank only for gradient calibration and final gradient diagnostics. No source lookup enters placement.

The combined A4/W1 round was selected before either study launched. W1 therefore does not use A4 outcomes to alter its recipe. All 14 A4 tasks passed, using 0.512813 GPU-stage hours including 0.500545 fit-stage hours. Combined A4/W1 completion totals are 4.658386 GPU-stage, 3.977121 fit-stage and 8.348983 CPU-core hours. There were no A4/W1 numerical failures. Independent scalar claims review passed; root adopts these bounded claims. Numerical verification remains root-owned. No unique mechanism or general plateau is inferred from this horizon contrast.

The [learning page](pair-bank-horizon-learning.md) contains all point estimates, intervals, package bytes and request timings; its linked CSV retains all six budgets and tail measures. Intervals are pointwise 95% paired-family intervals on the same 4,096 exposed development families, conditional on one fitted instance. Both sources, 2M/4M references and all 6,656 panel rows are retained. Sealed rows 255000+, confirmation sets and predecessor reserves remain closed.
