# 2026-08-30 — R0268 terminal accounting correction

**Machine:** GSV
**Assets:** correction result
`gsv:~/code/latent-labs/basemap-100m/result-0268-2026-08-30-01.md`;
original result `gsv:~/code/latent-labs/basemap-100m/result-0268-2026-08-22.md`;
run root `gsv:/data/latent-basemap/runs/round-0268/`

## Why this correction exists

The 2026-08-22 wind-down result correctly preserved the owner decision and the
clean seed-43 cell, but its cost accounting was not a terminal protocol handoff:
frontmatter reported zero GPU-hours, generated receipt sections were absent, and
“four seed42 attempts (~98 GPU-h)” assigned the whole-round cost to seed 42.
The original result stays immutable. The sequenced `-01` result corrects it.

## Corrected attempt accounting

| execution | seconds | hours | source grade |
| --- | ---: | ---: | --- |
| seed42 attempts 1–3 | `178,354` | `49.54277778` | second-resolution preserved runner-log timestamps |
| seed42 attempt 4 | `85,880.16499525297` | `23.85560139` | terminal receipt v3 |
| seed43 final cell | `86,058.04879218107` | `23.90501355` | terminal receipt v3 |
| **science queues** | **`350,292.21378743404`** | **`97.30339272`** | mixed grade, fully disclosed |
| R11 rehearsal | `281.4567967139883` | `0.07818244` | terminal receipt v3, NON-EVIDENCE |
| target-scale dry-run | `309.2` | `0.08588889` | resource report, GPU-visible |
| **identified round-related GPU-visible wall** | **`350,882.87058414804`** | **`97.46746405`** | lower bound |

The four seed42 attempts are `264,234.16499525297 s = 73.39837917 h`,
not ~98 hours. Attempt 2 died after `6,496 s`; it was an attempt, not a fourth
full-horizon train. Science-queue wall exceeded the registered 84-hour cap by
`13.30339272 h`.

## Scientific terminal state

- Seed43 is the only sealed candidate cell: exact `8,327,508` updates, zero
  AMP/nonfinite skips, host-int8 `DeviceEdgeSampler`, all ten train checks true,
  finite 100M-row transform.
- Its collapse/fog `1.0176373103670346 / 0.19239677768178895` are tripwire
  measurements, not the cancelled panel or gate.
- Seed42 remains NON-EVIDENCE; seed44, panel, and gate did not run.
- Required reviews 0263–0267 remain absent/awaiting review. No claim consuming
  those provisional premises is released.

## Live handoff

At correction time no basemap-100m queue, tmux session, or `roundwait` exists.
The RTX 5090 is occupied by the owner-side transient service
`basemap-pplan-grid-p2arch.service`; it is not a Roundwatch-issued round and was
left untouched. No issued basemap round is runnable: legacy 0002–0009 are
retired/non-runnable; R0169 is superseded by R0210/R0211; R0172 by
R0176–R0178; R0194 by R0198; R0199 by R0200; and R0268 is terminally blocked
by owner wind-down. The watcher should wait for a new durable issued round.
