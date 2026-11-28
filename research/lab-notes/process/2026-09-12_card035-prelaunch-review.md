# Full-corpus projection queue prelaunch review

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card035-release-template.json`; [read-only review and corrections](2026-09-12_autonomous-24h-followups/card032-035-readonly-review.md); [layout controls](2026-09-12_autonomous-24h-followups/card035-layout-canary.json).

Root and runner checked full-corpus row exclusion, input/coordinate identity and memory scheduling. The full reference contains 103,815,850 rows, excluding all 900 fixed queries from 103,816,750 total rows. Both GPU projection stages already use the same per-file chunk boundaries.

Root added an early complete-history check before Card035 loads models onto the GPU. It checks 3,169 ordered chunks, the short first-file boundary, and content-digest syntax; actual bytes are still checked during every streamed chunk. Seven synthetic controls pass, including missing, duplicate, reordered and shifted histories. Actual Card032 history is unavailable until that stage completes; the admission check remains mandatory then.

The initial review overlooked possible overlap between the two 32 GiB CPU services and 48 GiB training. Card035 CPU scoring now waits for the entire Card032 scoring/audit service to exit. This retains overlap between one heavy CPU scorer and GPU training, while avoiding two simultaneous full-corpus tree jobs. The revised resource accounting is in the review addendum.

The projection models, precision, numeric bounds, scientific scoring and GPU time caps are unchanged. The four-head projection must still pass measured cost admission inside its 1,800-second cap; cache-sensitive timing is not established by this source review. No GPU job was started or interrupted for the audit.
