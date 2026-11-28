# Accounting snapshot as of 2026-09-13T23:17:40.675877+00:00

Canonical settled charged GPU-stage occupancy: **137291.469943s (38.136519h)**. No outstanding GPU reservations. Exact preserved20:39:08 prefix plus42 unique suffix transactions reconciles with canonical sums and the089/090/091 per-card journals. Historical attribution fixes and closed088 startup charges are retained once. This is an as-of snapshot within the still-active authority window, not a claim that no later work can occur.

Cards089/090/091 settled occupancy:2467.262390/4465.189886/1658.547597s. All failed attempts remain included.091's17.199252s profiler and4.355595s predevice stop are ledger entries, not extra additions to its total; earlier failed admission is likewise retained.

091 CPU is separately **SCORED_AUDITED** at2026-09-13T23:15:21.429475+00:00. Earlier preparation/probe debits are108.102010s, with no unresolved holds. The one final clock began2026-09-13T23:07:27.094991+00:00 and deadline was2026-09-13T23:25:38.992981+00:00. Preparation plus wall from that clock start to terminal is582.436494s within1200. This is a clock envelope including waiting/freeze/controller time, not measured CPU compute. Scorer/auditor subprocess durations do not replace this envelope. No CPU seconds are added to GPU occupancy.

Card092 is a separate CPU-only diagnostic, outside091's1200CPU allocation and GPU ledger. Its first failed audit and canonicalv2 recovery must remain in root's separate092 CPU closeout; this GPU snapshot does not relabel them as GPU time or independently finalize092 accounting. Root is completing its supplemental coverage review.

The full authority union remains45h58m11s, not48h. Occupancy includes setup, copying, I/O, validation, controller time, failed work and conservative reconciliations; it is **not GPU compute utilization**. No utilization percentage or final closure of all CPU/authority activity is claimed.

## Per-card charged seconds

| Card | Seconds |
|---|---:|
| 014 | 1984.000000 |
| 015 | 3216.877043 |
| 016 | 111.350547 |
| 017 | 3056.169187 |
| 018 | 13344.580989 |
| 019 | 1857.218535 |
| 020 | 91.973494 |
| 022 | 2148.600670 |
| 023 | 6724.225154 |
| 024 | 3002.608012 |
| 025 | 18.887242 |
| 029 | 16.595823 |
| 030 | 2082.934574 |
| 031 | 9.474407 |
| 032 | 994.682119 |
| 033 | 27963.586535 |
| 034 | 1997.541524 |
| 035 | 1506.233839 |
| 037 | 11.131644 |
| 038 | 2275.537211 |
| 040 | 85.606967 |
| 049 | 2896.230028 |
| 051 | 7.272805 |
| 052 | 3359.370963 |
| 053 | 2429.544621 |
| 054 | 1225.384206 |
| 055 | 1961.315212 |
| 057 | 5.385560 |
| 060 | 1287.008268 |
| 061 | 6.019222 |
| 062 | 4.676565 |
| 063 | 7.436879 |
| 064 | 4.252965 |
| 065 | 3413.339273 |
| 066 | 3365.646740 |
| 066-lowdim | 151.143756 |
| 067 | 1074.555121 |
| 068 | 9.803636 |
| 069 | 2147.282778 |
| 070 | 1077.330875 |
| 073 | 2221.525695 |
| 075 | 1095.677476 |
| 076 | 827.430265 |
| 077 | 18.337068 |
| 078 | 1078.879395 |
| 079 | 1113.201319 |
| 080 | 1114.407105 |
| 081 | 3298.128283 |
| 082 | 2301.187585 |
| 083 | 1089.499154 |
| 084 | 2312.182906 |
| 085 | 8315.745203 |
| 086 | 2536.663032 |
| 087 | 0.000000 |
| 088 | 4444.790594 |
| 089 | 2467.262390 |
| 090 | 4465.189886 |
| 091 | 1658.547597 |
