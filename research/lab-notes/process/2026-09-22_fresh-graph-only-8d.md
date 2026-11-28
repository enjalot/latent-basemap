# Fresh graph-only 8D basemaps — September 22, 2026

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-fresh8d-20260922/`

The owner requested fresh, graph-only 8D UMAP training at both sizes. Two models start independently from identical standard random eight-output weights (seed 20260922). The 2M target is 60,000 successful updates; 12M is 360,000. The 12M model does not inherit the trained 2M checkpoint. Learning rate remains 0.0003. Teacher weight is exactly zero: no teacher arrays are loaded, no teacher pairs are sampled, and step receipts assert a null teacher loss.

Architecture, graph objective, populations and caches match the recent recipe. The network consumes normalized native DINO1536 through per-row int8 caches. The original 2M graph and existing 12M PCA768 graph are reused. Fresh initialization and teacher removal change together; update counts match the recent arms, but their prior training histories differ. This is one seed per size, not a factorial attribution study.

## Launch

Started at 1:00 AM Eastern on September 22. The 2M 64-update pilot passed numerical, quantization, memory and exact-continuation checks. Its mean step time was 17.25 ms. All 64 useful updates were retained; two extra proof updates are recorded separately. Production is advancing. The future 12M initialization must match the recorded 2M initial-state digest, establishing identical fresh weights.

## Evaluation

Each arm triggers CPU scoring after exports, independently of the next GPU model. Exact archived source truth is reused after verifying the same 2,048 query IDs/order and 2M/12M training reference populations. The battery includes:

- Matched 100K-reference recall@15/@50/@150, source15 recovery in 100/1,000 map neighbors, and distance Spearman.
- Full-map heldout FFR@0.1%, using 2,000/2M or 12,000/12M budgets and exact native-DINO source top15.
- Oracle source-neighbor-mean regressor FFR, network-minus-regressor and query-bootstrap intervals.
- Covariance entropy rank, participation ratio, variance spectrum and local covariance ranks.
- PCA3 ablation and paired FFR differences versus warm teacher-guided models of the same size.

The earlier full-reception follow-up has finished: warm 2M 8D FFR is 83.10%, previous 12M 3D is 85.89%, and warm 12M 8D is 86.25%. Compare full FFR within population size because reference populations and absolute retrieval budgets differ.

This expanded battery still does not establish semantic quality or family-disjoint confirmation. Historical per-corpus-weighted and encoder-assisted diagnostics remain omitted. Combined results will be at `gsv:/data2/latent-basemap-research/basemap-fresh8d-20260922/evaluation/report.md`; detailed full-reception receipts are under the sibling `evaluation-extended/` directory.

## Operation

Checkpointed segments preserve optimizer/scaler/sampler state and enforce both GPU leases. Released source hashes are checked before every segment. Hourly local checks produce no agent pings. The September weekday 2–7 PM Eastern pause remains enforced with a persistent 7:05 PM wake-up timer. Timers stop after both expanded evaluations finish. GPU-stage use is capped at 10 hours and task authority expires after three days; these caps do not authorize extra experiments. Existing program accounting is unchanged.
