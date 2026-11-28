# Card067: extra dimensions help local neighborhoods, but the 3D readout loses the gain

Root reviewed the score and independent numerical audit (1,456 checks passed). Overall prospective gate **FAIL**, no promotion.

| Metric | 3D | 8D | PCA3 view of 8D |
|---|---:|---:|---:|
| B250 recall | 0.72426 | 0.74402 | 0.72053 |
| R_NX inverse-K AUC | 0.27361 | 0.29245 | 0.26920 |
| Trustworthiness15 | 0.81891 | 0.85769 | 0.81272 |
| Continuity15 | 0.87893 | 0.89275 | 0.88213 |
| Encoder/map radius Spearman | 0.75463 | 0.77926 | 0.75687 |
| Disjoint-pair global CPD | 0.17274 | 0.13647 | 0.14808 |

Primary AUC gain +0.01885, paired source-stratified 95% CI [0.01513,0.02257]: positive but below the registered +0.03 bar. The global CPD point loss 0.03627 also exceeds its 0.01 guard. Other guards pass. B250 gain has paired CI [0.01628,0.02299]. Sparse deciles8/9/10 B250 gains are +0.03571/+0.03596/+0.03327, versus +0.00494 in densest decile1: a useful descriptive localization, not a new gate or confirmed mechanism.

The frozen training-only PCA3 view loses the improvement: B250 is 0.00374 below ordinary3D (CI [-0.00739,-0.00038]). Extra dimensions are useful for this local-quality diagnostic; simple linear viewing is insufficient. This does not establish intrinsic dimension, explain all bands, or justify public8D deployment. The CPD guard failure is a point estimate; no paired CPD interval was computed for this card.

One seed, previously exposed queries, 250K reference. GPU training completed and validated at60K successful positive-LR updates; charged1074.56s including prep/controller. Two inherited3D-only CPU helper guards initially prevented8D scoring. Original attempts and sources preserved; isolated projection and exact-recall helpers passed13 and9 checks, then unchanged quality definitions and gates scored successfully. No retraining.

Card068 separately found essentially equal warm resident-bank FP32 projection throughput: 3D1.525M versus8D1.520M rows/s, 8D/3D time1.00335, with20 paired alternating timings. Stored FP32 output grows from12 to32 bytes/row. This is not a full-corpus I/O benchmark or evidence of a quality benefit. GPU stage9.80s; arithmetic audit passed.

Follow-up Card069 tests whether training the PCA-compressed head recovers3D quality, controlling for extra graph updates with a matched continuation of ordinary3D. Core unchanged; separate one-hour cap and prospective screen. No historical threshold changed.
