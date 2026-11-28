# Campaign closeout reconciliation

**2026-11-02 06:05 EST. Tool prepared and exercised on a provisional snapshot; final closure remains pending.**

The [read-only reconciler](/home/enjalot/code/latent-basemap/experiments/structured_basemap_20261031/owner_campaign_reconciliation_v1.py) joins legacy and owner task receipts with administrative accounting, retaining their original cost bases. It checks receipt-to-specification and receipt-to-result hashes, reports duplicate task identities, observes live worker processes and services, lists pending specifications, and inventories file presence and inode allocation under each numerical phase directory. It reads metadata and file statistics; it does not load dataset rows, recompute science, delete assets or admit work.

The [provisional snapshot](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/campaign-reconciliation-progress-v1.json) matches the reviewed controls total: **30,591.257613 GPU-stage / 48,924.152550 CPU seconds**. Architecture recorded charges were **64,090.535496 GPU-stage / 139,263.375931 CPU seconds**, excluding active work, this observation's own cost and the separate external allowances. It found zero duplicate task receipt IDs and zero receipt-binding discrepancies. Thirty specifications were pending and two numerical tasks were live, so it correctly left quiescence and scientific completion unproven.

The snapshot found448 files under phase A and24,768 under phase B. Inode-deduplicated allocation within those directories was4.704407 and125.819561GiB respectively. These are directory inventories, not newly retained evidence totals, historical storage peaks, whole-machine memory or a cross-directory hardlink/reflink ownership audit. Both volumes exceeded the60GiB free floor. Active files can change; final inventory requires a new snapshot.

Historical conservative charges stay recorded; the tool does not relabel all totals as measured CPU. P3/M3 external allowances remain1,500/1,800 GPU and CPU seconds, separate from receipts and not proven upper bounds. Existing source-production costs are not charged again. Per-question inherited-information and unknown-cost disclosures remain controlling. The complete provisional observation used **1.144803286 measured CPU seconds**, charged once in shared Phase B accounting.

After all required consumers and reviews finish, settle numerical receipts and stop the campaign's execution and brief units. Run a new immutable snapshot:

```bash
cd /home/enjalot/code/latent-basemap
nice -n 19 .venv/bin/python -B -m experiments.structured_basemap_20261031.owner_campaign_reconciliation_v1 \
  /data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/campaign-reconciliation-final-v1.json \
  --require-quiescent
```

Charge the complete observer and child CPU once, as done for the provisional run. The snapshot's internal timing is part of that charge. Final administrative publication and review costs must be reconciled afterward. A pending or failed check requires inspection; it does not reject a scientific direction. This tool provides resource and inventory evidence. Original consumer coverage, required retained payload hashes, retirement dispositions, operating-range claims and final synthesis still require the independent completion audit.
