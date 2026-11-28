# Resource accounting, closure and stopping rules

**October 27: [Round 2 is active](round2/README.md), authorized for all four directions with cross-dataset exploration. The original deadline and aggregate budgets remain binding.**

[Immutable contract](/data2/latent-basemap-research/basemap-design-space-20261027/campaign.json) · [new-work accounting](/data2/latent-basemap-research/basemap-design-space-20261027/accounting) · [job receipts](/data2/latent-basemap-research/basemap-design-space-20261027/jobs) · [inherited resource closure](predecessor.md)

| Resource | Ceiling / policy |
| --- | --- |
| Elapsed time | 168 hours from 2026-10-27 10:50:32 UTC; hard stop 2026-11-03 10:50:32 UTC |
| Total GPU stages | 60 hours, including failed attempts, targets and GPU evaluation |
| Total CPU | 1,200 core-hours; retain 12 for closeout |
| Initial seven-card screen | 14 GPU-stage / 84 CPU-core hours total; initial work ≤11.9/71.4, diagnostic reserve ≤2.1/12.6 |
| Per-card screening | ≤2 GPU-stage / 12 CPU-core hours, including apportioned shared dependencies |
| New storage | ≤35 GiB; initial 19 GiB working allowance raised prospectively to 35 GiB after verified cleanup |
| Free space | ≥60 GiB on /data and /data2; inherited root-filesystem floor20 GiB also retained |
| Concurrent jobs | ≤24 worker threads, ≤96 GiB reserved host RAM, ≥20 GiB host available, ≤30 GiB GPU |
| Cloud | Local only; $0 paid cloud |

Closure recheck found approximately **81.07 GiB free on /data2**, **61.51 GiB on /data**, and **28.89 GiB on root**, so the initial working allowance was conservatively 19 GiB. The owner then explicitly requested cleanup of repeatable recent assets. A delegated, audited cleanup retired nine reconstructible gathered caches after full byte-equality and live-use checks, reclaiming **37.301 GiB**. Models, scientific results, graphs, source embeddings, role selectors and current dependencies were preserved. [Audit and restore commands](/data2/latent-basemap-research/basemap-design-space-20261027/audits/storage-cleanup/SUMMARY.txt).

After cleanup, the [prospective storage revision](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/storage-allowance-v1.json) admits the full 35 GiB working allowance within the unchanged user ceiling. Both 60 GiB free-space floors remain enforced against current free space and concurrent worst-case output reservations. New numerical output goes only to /data2. Cleanup cost is 0.064 CPU-core hours, zero GPU/cloud, charged separately from inherited spending.

Inherited work remains in the predecessor ledger. New dependency construction, qualification, failures, projections and evaluations are charged exactly once in scheduled receipts. Failed jobs conservatively charge at least reserved worker threads plus controller across wall time. Interrupted jobs without a receipt retain their full reservation until reconciled. GPU-stage occupancy and sampled utilization are distinct. Auxiliary metadata/registration work has its own accounting record; initial preparation is conservatively charged15CPU-minutes.

The campaign uses the existing bounded local scheduler, both legacy GPU locks, the run-controller OFD lease and its own coordination file. Independent CPU and GPU queues may overlap when aggregate resources permit. The obsolete September electricity pause has expired. No other agent's coordination file is edited.

No new fit is admitted after hour156, and no new experimental work after hour164. Every job must fit its worst-case runtime plus30seconds before its applicable cutoff. Reserve the final four hours and12CPU-core hours for checkpointing, audits and reporting. A durable system service ran the queue and recorded status/digests independently of this chat; it is now stopped and disabled. Any extension requires a concrete information-gain/cost proposal and owner authorization; this contract never resets its clock or accounting.

Larger comparisons require an explicit forecast and new immutable registration. Approval of the overall campaign already covers routine work within these limits. A resource-limited comparison remains unresolved.

## Final closure — October27 at16:06 UTC

[Immutable process/resource closure](/data2/latent-basemap-research/basemap-design-space-20261027/reports/campaign-closeout-v1.json). Elapsed **5.259 hours**. All admitted science and closeout jobs completed or were repaired under explicit recovery identities. The **171 completed jobs** include those repairs; **9 failed originals and 2 interrupted originals** remain retained and charged. Their historical statuses are not pending work.

| Phase | GPU-stage hours charged | CPU-core hours charged |
| --- | ---: | ---: |
| Initial screening | 1.588426 | 9.803058 |
| Screening diagnostic reserve | 0.032512 | 0.275793 |
| Larger follow-ups | 0.485084 | 2.378227 |
| Closeout and administrative allowance | 0 | 1.005412 |
| **Total new campaign** | **2.106021** | **13.462490** |

Combined initial screening is **1.621 GPU / 10.079 CPU hours**, including diagnostic reserves and equally apportioned shared work. All seven per-card 2 GPU / 12 CPU ceilings pass; detailed allocations are in the closure record.

Retained new footprint is **25.608 GiB**, including the artifact root, runtime/docs allocation and a 1 MiB allowance for final records and external metadata. Free space at closure: **/data 76.371 GiB; /data2 75.573 GiB; root 28.137 GiB**. These are closure measurements; other local owners may subsequently change free space. Paid cloud spending is **$0**.

The CPU total includes a conservative one-core-hour allowance for post-preparation unmetered administrative reads, compilation, documentation and final checks. Both interrupted original attempts retain their full wall reservations with the actual scheduler's 20-second margin: teacher **18,100 CPU seconds**; native residual **11,100 CPU seconds and 2,220 GPU-stage seconds**. Failed-attempt CPU charges are at least wall time × (worker threads + 1). These charges deliberately overestimate uncertain usage; they are not GPU utilization or optimizer-only time. [Accounting prose correction](/data2/latent-basemap-research/basemap-design-space-20261027/audits/closeout/accounting-prose-correction-v1.json): one audit sentence said 30 seconds; the scheduler and all charge values always used 20. No charge or scientific gate changed.

Inherited Scale Explained spending remains **12.174 GPU-stage / 44.582 CPU-core hours**, separate from new work. [Earlier dependency receipts](/data2/latent-basemap-research/basemap-design-space-20261027/audits/closeout/inherited-dependencies-v1.json) additionally identify the OpenAlex2M parent fit (5,211.4 elapsed seconds; 5,164.8 optimizer seconds), MONET2M native fit (6,843.6 elapsed; 6,150.9 optimizer), and reused graph/fuzzy construction. These components are not summed into a lifetime total: historical ledgers can overlap, and missing historical CPU/embedding-production costs remain unknown, not zero.

Closeout rechecked **365 process identities**, **86 declared source paths** and **60 registration bindings**. No own job/controller identity is live. The service is inactive/disabled and has a closure-file start guard; only this campaign's coordination entry was closed. Checkpoints, targets, score profiles, source snapshots, failures and restart provenance remain available. No automatic continuation or extension remains.
