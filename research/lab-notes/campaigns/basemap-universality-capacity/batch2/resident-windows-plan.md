# H51 — Resident lookup state for unchanged window maps

Repeated reference sorting, CPU-to-GPU transfer and norm calculation may explain some of the measured new-point insertion cost. Test three fixed implementations of the same function: ordinary lookup, a resident65k overview lookup, and resident overview plus every16/64-window source pool. Retain source rows, stable IDs and norms on the GPU, and cache immutable owner-row indices. This exchanges cold preparation and resident memory for possible warm speed.

The CUDA query loop is structurally identical to the qualified original: same256-query padding, FP32 distances, self exclusion, exact cutoff ties and stable-ID ordering. Qualify random, duplicate and all-tied nonzero768D fixtures first. No approximate index, changed source graph, new map or fit.

Before timing, both datasets must reproduce **all1M clean reference and5,120 query outputs** exactly for both resident variants, both16/64 maps and both original/tapered root versions. Uncached query controls execute independently; retained canonical coordinates supply the full reference control. Singleton, reverse and duplicate checks remain mandatory. Retain hashes/receipts, not another reference-coordinate cache.

The performance comparison uses the **original root version**, independently of H48's unresolved quality safeguards. Measure source/PCA, root lookup, routing and native placement for1/32/256/1,024 arrivals. Freeze three orders across the cache modes, record every timing, cold construction, minimal tensor payload and peak host/GPU memory. Both layouts and all caches are resident in the prototype, even during ordinary-control timings. These observations do not establish production latency tails or an isolated causal speed ratio. Encoding, coordinate lookup/update, rendering and network remain outside the request.

Each verification has a1,500-second bound. Fixed20k batches at physical-order offsets0,480,000,980,000 forecast all four resident-mode/root-version checks using four times the slowest compute observation, twice the larger existing/new source-I/O estimate, plus120seconds. It must fit the remaining bound. No timing selection, batch search or gate change.

Five GPU stages reserve **1.0444 GPU-stage hours,5.2222 CPU-core hours and0.021GiB**, including controller/metadata allowances. The complete campaign forecast remains below24GPU-stage hours, with existing closeout reserves and disk floors. A failed validity or cost check leaves that dataset's performance unresolved. No automatic retry, new scientific replication or extension.

[Arrival baseline](tapered-root-bulk.md) · [Static index costs](full-window-lookup.md) · [Register](register.md). Identity: `UC-B2-H51-resident-windows-v1`; artifacts under `gsv:/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/{dataset}/resident-windows-v1/`.
