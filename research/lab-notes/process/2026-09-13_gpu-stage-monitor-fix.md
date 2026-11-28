# GPU-stage monitor omitted projection service names

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/autonomous_window_monitor.py`; [repair and seven classifier checks](2026-09-13_gpu-stage-monitor-fix/monitor-gpu-stage-filter-review-20260913.json).

The05:27UTC idle notification overlapped Card066 low-dimensional GPU evaluation, running05:25:38–05:28:10. The monitor enumerated basemap-card services but accepted only numeric names and chain/train/retry suffixes. It therefore missed the lease-serialized lowdim service.

The classifier now preserves legacy names and includes other basemap-card stage names only when ExecStart contains both mandatory GPU leases. Seven checks pass: legacy training/projection/truth included; CPU scoring/preparation, one-lease and unrelated jobs excluded. Live monitor refresh correctly reports067training and no idle state. Existing deadline enforcement uses the same corrected GPU-only enumeration; authority/deadline and training are unchanged. Original script preserved.

Historical idle intervals are service-detection records, not verified physical GPU inactivity. They remain intact; this correction prevents treating the overlapping interval as evidence of idle hardware. No test notification or duplicate GPU job was sent.
