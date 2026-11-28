# Provisional extended-window accounting

Snapshot: **2026-09-13T20:39:08.020818+00:00**. Card089 is active and Card090 is queued; these are not final totals.

Canonical charged occupancy is **130,609.689606s (36.280469h)**. It contains **1,494.860206s** of outstanding reservation, leaving **129,114.829400s** of recorded settled charges when that reservation is excluded. Current live stage and controller time have not fully settled.

Authority runs from 2026-09-12T01:52:44Z to 2026-09-13T23:50:55Z: **165,491s (45h58m11s)**. The additional24h overlaps the original window; it is not a48h accounting denominator. Elapsed at this snapshot is 153,984.021s; remaining wall time is 11,506.979s. Remaining ledger-cap headroom (34,881.310s) is not interchangeable with remaining wall time or permission to launch.

The charged/elapsed accounting ratio is **84.820%**, including the open reservation. The settled-recorded/elapsed ratio is **83.849%**, excluding unposted live work. Charged/full-authorized-window is 78.923%. **None is GPU compute utilization.** The numerator includes exclusive-stage setup, copies, validation, serialization, failed attempts and conservative reconciliations. The residual is not proven avoidable idle; no SM/compute telemetry was inspected.

Reconciliation found 385 entries, 155 unique transaction IDs, no duplicate IDs or exact rows, and exact agreement between the canonical field, event sum and per-card totals. Modern084/085/086/088/089 journals match both ledgers exactly. Legacy rows have no transaction IDs; matching uses event/tag/exact duration and subsecond write-time proximity. Four Card020 per-card rows omit timestamps and match uniquely by event, tag and exact duration.

Reporting attribution differs from raw card labels: five Card055 rows totaling 1,961.315212s are labeled 049; the Card062 row of 4.676565s is labeled 061. Two Card014 rows totaling 1,984s and one Card015 failed-attempt row of 161.004043s have no card field. Per-card ledger evidence uniquely resolves them. Raw 049 grouping would incorrectly show 4,857.545240s; Card049 is 2,896.230028s. Raw 061 grouping would incorrectly show 10.695788s; Card061 is 6.019222s. These are metadata discrepancies, not extra/missing aggregate charges. No ledger was changed.

The explicit nonzero-return/abandoned legacy subset is 1,292.934424s across12 rows; this is **not** total failed-attempt cost. Modern attempts are preserved cumulatively even when their ledger entries omit return codes. Their reservations must be netted with settlements, never counted twice. Card088's closed50s startup reconciliation remains included unchanged; its historical4800 cap field is distinguished from the authorized5400 ceiling. Earlier pre-window008–013/tranche ledgers are not added to this window. CPU-only scoring/reviews are not additional GPU occupancy.

## Per-card charged totals

These are net ledger charges;089 includes its live reservation. Cards without GPU entries are not evidence of no research. Card087 is shown as CPU-only and Card090 as pending. The canonical 066-lowdim sub-ledger is kept separate from 066; its charge is included once.

| Card | Charged seconds | Settled-recorded seconds | Open reservation seconds |
|---|---:|---:|---:|
| 014 | 1984.000000 | 1984.000000 | 0.000000 |
| 015 | 3216.877043 | 3216.877043 | 0.000000 |
| 016 | 111.350547 | 111.350547 | 0.000000 |
| 017 | 3056.169187 | 3056.169187 | 0.000000 |
| 018 | 13344.580989 | 13344.580989 | 0.000000 |
| 019 | 1857.218535 | 1857.218535 | 0.000000 |
| 020 | 91.973494 | 91.973494 | 0.000000 |
| 022 | 2148.600670 | 2148.600670 | 0.000000 |
| 023 | 6724.225154 | 6724.225154 | 0.000000 |
| 024 | 3002.608012 | 3002.608012 | 0.000000 |
| 025 | 18.887242 | 18.887242 | 0.000000 |
| 029 | 16.595823 | 16.595823 | 0.000000 |
| 030 | 2082.934574 | 2082.934574 | 0.000000 |
| 031 | 9.474407 | 9.474407 | 0.000000 |
| 032 | 994.682119 | 994.682119 | 0.000000 |
| 033 | 27963.586535 | 27963.586535 | 0.000000 |
| 034 | 1997.541524 | 1997.541524 | 0.000000 |
| 035 | 1506.233839 | 1506.233839 | 0.000000 |
| 037 | 11.131644 | 11.131644 | 0.000000 |
| 038 | 2275.537211 | 2275.537211 | 0.000000 |
| 040 | 85.606967 | 85.606967 | 0.000000 |
| 049 | 2896.230028 | 2896.230028 | 0.000000 |
| 051 | 7.272805 | 7.272805 | 0.000000 |
| 052 | 3359.370963 | 3359.370963 | 0.000000 |
| 053 | 2429.544621 | 2429.544621 | 0.000000 |
| 054 | 1225.384206 | 1225.384206 | 0.000000 |
| 055 | 1961.315212 | 1961.315212 | 0.000000 |
| 057 | 5.385560 | 5.385560 | 0.000000 |
| 060 | 1287.008268 | 1287.008268 | 0.000000 |
| 061 | 6.019222 | 6.019222 | 0.000000 |
| 062 | 4.676565 | 4.676565 | 0.000000 |
| 063 | 7.436879 | 7.436879 | 0.000000 |
| 064 | 4.252965 | 4.252965 | 0.000000 |
| 065 | 3413.339273 | 3413.339273 | 0.000000 |
| 066 | 3365.646740 | 3365.646740 | 0.000000 |
| 066-lowdim | 151.143756 | 151.143756 | 0.000000 |
| 067 | 1074.555121 | 1074.555121 | 0.000000 |
| 068 | 9.803636 | 9.803636 | 0.000000 |
| 069 | 2147.282778 | 2147.282778 | 0.000000 |
| 070 | 1077.330875 | 1077.330875 | 0.000000 |
| 073 | 2221.525695 | 2221.525695 | 0.000000 |
| 075 | 1095.677476 | 1095.677476 | 0.000000 |
| 076 | 827.430265 | 827.430265 | 0.000000 |
| 077 | 18.337068 | 18.337068 | 0.000000 |
| 078 | 1078.879395 | 1078.879395 | 0.000000 |
| 079 | 1113.201319 | 1113.201319 | 0.000000 |
| 080 | 1114.407105 | 1114.407105 | 0.000000 |
| 081 | 3298.128283 | 3298.128283 | 0.000000 |
| 082 | 2301.187585 | 2301.187585 | 0.000000 |
| 083 | 1089.499154 | 1089.499154 | 0.000000 |
| 084 | 2312.182906 | 2312.182906 | 0.000000 |
| 085 | 8315.745203 | 8315.745203 | 0.000000 |
| 086 | 2536.663032 | 2536.663032 | 0.000000 |
| 087 | 0.000000 | 0.000000 | 0.000000 |
| 088 | 4444.790594 | 4444.790594 | 0.000000 |
| 089 | 1909.219537 | 414.359330 | 1494.860206 |
| 090 | 0.000000 | 0.000000 | 0.000000 |

## Outstanding at snapshot

- Card089 / reciprocal: 1494.860206s reserved at 2026-09-13T20:22:37.679290+00:00, transaction `6217ade3e1f24472847caac2f7bb271a`; no matching settlement yet.

The089 controller has further unposted elapsed time after its last settlement. The next stage settlement will replace the current reservation with actual spend.090 has no charge yet. The JSON companion preserves source hashes, exact attribution mappings, reconciliation evidence and per-card ledger hashes. No scoring, model/feature scanning, runtime/release edits or ledger writes were performed.
