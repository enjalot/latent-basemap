# Overnight plan: local ordering and a frozen-trunk M3 check

**Written 2026-11-04, 11 pm EST, for the execution agent.** This is a high-level plan for about 12 hours of unattended work, roughly 11 pm to 11 am EST. It follows the ranked next steps in the [structured campaign synthesis](../basemap-structured-20261031/final-synthesis-20261102.md#which-questions-deserve-the-next-investment) and the [article that summarizes it](http://gsv.local:5194/millions-structured). Nothing has been registered or run yet.

## What we want to know by morning

1. **Is detail lost in the local ordering step?** Several families (P1, M1, M2, R4) improved what a region "knows" without improving where its points land. If a better local head or objective, with window membership held fixed, improves B15 over the same restricted overview, we have found where the loss happens and we have something to scale.
2. **Does M3's MONET gain survive on a shared frozen trunk?** O6 beat the MLP by +0.97 B15 points on MONET (interval 0.60 to 1.33) and tied on OpenAlex. With the trunk frozen, any gap comes from the mixing head itself rather than from a different representation learned during the fit.

The other two candidates (a P2 cost check and an M4 selector analysis) are filler for idle GPU or CPU time, not goals.

## Rules that carry over

- **Sealed data.** Use only OpenAlex rows 0..255000. Rows 255000 and above, the confirmation sets, predecessor sealed reserves and their fresh arrays all stay closed.
- **Sizes.** 2M support is the minimum for any evaluation we report. Use the same sizes, references, query panels and budgets on OpenAlex and MONET. Never run one dataset alone. If a complete study does not fit, drop an arm, not a dataset.
- **Run first, verify after** ([owner steer, Nov 1](../basemap-structured-20261031/owner-steer-20261101.md)). Harness and metadata failures are bugs: fix them and rerun without spending a retry. Persist model.pt, heads and coordinates for every fit, so scoring can be redone on CPU. Use independent review only for registrations (before outcomes) and for scientific claims (after).
- **Keep the GPU busy.** One heavy GPU task at a time. When a study is waiting on CPU scoring or code, start the next GPU item.
- **Shared machine.** Run CPU work at nice 19 with single-thread BLAS, using at most 8 cores at once. Run long jobs under `systemd-run --user`, writing outputs to `/data2/latent-basemap-research/next-20261105/`. Keep `/data` and `/data2` above 60 GiB free (they now have about 328 and 582 GiB). Keep at most 2 GiB of retained evidence per task.
- **Ceilings.** 11 GPU-stage hours and 60 CPU-core hours for the night. These are ceilings, not targets.
- **No commits or pushes.** Leave all changes uncommitted for the owner.

## E2 first on the GPU: M3 on a shared frozen trunk (~4.5 GPU-h)

E2 goes first because its code exists and its cost is measured: the speedup was adopted, and six fits cost 4.41 GPU-stage hours at 0.259 s per six-arm update. That lets the GPU start within the first hour while E1 is being written.

- **Trunk.** Freeze one trunk per dataset and share it across the three heads. The preferred choice is the 2M-support, width-1024, seed 42 control at 650,874 updates, if its features are compatible with the M3 heads. If they are not, freeze the M3 campaign's own trunk instead and say so. Either way, record which training rows the trunk saw. Do not label inherited 4M features as 1M or 2M.
- **Arms.** O6 (operator), A2 (attention) and M256 (MLP), with matched parameter counts and the same updates as the M3 study, run on both datasets. That makes six head fits.
- **Primary contrasts.** O6 − M256 and O6 − A2 at B15, with all six budgets, coverage and density reported alongside. Use a 0.5-point benefit margin and 95% intervals, as before.
- **How to read it.**
  - If the MONET O6 − M256 gain stays above the margin, the mixing head is responsible for it.
  - If the gain vanishes, the earlier gain came from joint training.
  - E2 does not separate frozen and joint training on its own; that would need a separate contrast.
- **Stop rule.** Measure the cost per update on the first 2,000 updates. If the six-fit forecast exceeds 6 GPU-h, run all three arms at a shorter registered horizon on both datasets and record the change.

## E1, the main study: local ordering inside fixed windows (≤5 GPU-h)

Write and test this on CPU while E2 trains.

- **What stays fixed.** The retained overview, the named windows, window assignment, training support (2M), which points each window may hold, and the per-window fitting work. Reuse the window definitions from P1/M2 rebuilt at 2M support, or the existing ones if they already cover 2M. Record which you used.
- **Arms**, in the same windows on both datasets:
  - **L0:** the restricted overview alone, with no local head. This is the baseline every claim is measured against.
  - **L1:** a local head trained with the current fuzzy-neighbor objective.
  - **L2:** the same head trained with a ranking objective on within-window neighbors (for example, a listwise or margin loss on true kNN order). Choose one objective and register it before any outcome.
- **Measurements.**
  - B15 is the primary endpoint, with all six budgets.
  - Coverage serves as a guard; it should not move, since membership is fixed.
  - Seams and overlap at window edges.
  - Arrivals the windows have not seen.
  - Fixed and proportional budgets.
  - Scoring against both the 2M and 4M references, reusing the controls' references where they exist.
- **How to read it.**
  - If L2 or L1 beats L0 by more than 0.5 points on both datasets with coverage unchanged, the local ordering step is where the loss happens. That gives a concrete direction to scale.
  - If ranking improves but B15 does not, the result is partial and the cause is still unclear.
  - A null result does not show that the information is absent; objective, optimization and capacity explanations stay open. Say that plainly.
- **Cost.** Run a qualification probe of ≤0.3 GPU-h first, then forecast the full roster. If the forecast exceeds what is left of the 11-hour ceiling, run L0 and L2 on both datasets and defer L1.

## Filler: only when it fills a gap

- **P2 cost check (≤0.5 GPU-h, ≤1 CPU-h, GPU).** Run it only if E1 is not ready when E2 finishes. It measures the attention and gated arms on both datasets, and must include a full native state and resume check before forecasting a complete fit. This is a cost measurement, not a quality result.
- **M4 selector error decomposition (CPU only).** Run it during the GPU fits, on the saved M4 views and oracle. Split the 1.84 lost points into ranking error, calibration and density shift, on held-out calibration and on the reference tier. Do not train a new selector tonight; the output is a short note naming which selector change is worth testing.

## Rough timeline (EST)

| time | GPU | CPU |
| --- | --- | --- |
| 11:00 pm – midnight | E2 qualification, then six fits start | set up the campaign dir, register E1 and E2 rosters, independent registration review |
| midnight – 4:30 am | E2 fits | implement and unit-test E1; M4 decomposition |
| 4:30 – 5:00 am | E1 probe (or P2 check if E1 is not ready) | score E2 from saved artifacts |
| 5:00 – 10:00 am | E1 fits | E2 report and claim review; E1 scoring as fits land |
| 10:00 – 11:00 am | idle or P2 check | E1 report, morning summary |

## What to leave for the morning

- A `morning-summary.md` in this directory. It should give the E1 and E2 answers in a few sentences each, with point estimates and intervals for every registered contrast, what ran, what did not, measured GPU and CPU hours, and any failures with their causes. Report times in EST.
- Per-study result pages under `experiments/`, as in the structured campaign.
- A dated entry at the top of `latent-labs/logs/topics/basemap.md`, using `gsv:` paths.
- Saved model.pt, heads and coordinates for every fit, so any scoring repair can be done on CPU.
- An uncommitted working tree.
