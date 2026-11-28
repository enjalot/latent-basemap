# Basemap Universality and Capacity planning

**Date:** October 27, 2026, 19:23 UTC.
**Machine:** GSV.
**Status:** Documentation and existing-evidence review only. No experiment, training, projection, full source-truth computation, controller or resource allocation started.
**Assets:** `gsv:/home/enjalot/code/latent-labs/guides/plan-basemap-universality-capacity-20261027.md`, `gsv:/home/enjalot/code/latent-labs/guides/handoff-basemap-universality-capacity-20261027.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-27-basemap-draw-universality-reassessment.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-27-basemap-universality-source-record.json`.

## Request and scope

The owner requested a thorough follow-on experiment design after the current Design Space round, to understand the universality potential and limitations of learning a large embedding space with a given model size. The starting question was whether disjoint million-point training samples already represent a hundred-million-point population, and why 2M-to-4M gains seemed small. Existing datasets only; the active campaign continues separately.

## Evidence that changes the design

The August study really did compare three disjoint 2M supports in both MiniLM and SISAP CLIP with matching within-space initialization fingerprints. Its shared-evaluation FFR ranges are 0.367 and 0.486 percentage points. The score was historical 0.1%-budget recovery, not B15; its JSON does not retain the exact-versus-fuzzy truth branch for every score. Fitted-versus-cross-draw gaps remain approximately 5–7 percentage points.

The stored Procrustes disparities imply RMS aligned residuals divided by reference RMS radius of 0.681–0.887 for MiniLM and 0.620–0.650 for CLIP. The original mean point deviations near 0.0012 shrink with the panel normalization and do not establish nearly identical maps. The new reassessment and an addendum on the original study preserve this correction without changing old results. Source/proof files are retained in the 17-file audit record; no full exclusion proof or projection was rerun.

Completed Scale Explained results condition the scale effect on update budget and negative-window size. The September 103.8M-reference result demonstrates the difference between small-panel and full-density browsing. The Design Space depth review identifies only 33,766 unique supervised records in the sharing experiment despite millions of pair events. The plan consequently makes support, parameters, work, output dimension, reference density and actual supervision distinct axes.

## Proposed investigation

The plan contains U0–U8: measurement/population audit; disjoint draw-by-seed replication; training-size by parameter-count by work; sampling/locality-target controls; network versus output/target limits; rare and withheld-region coverage; full-reference density; downstream reliability; and replicated synthesis/confirmation.

The proposed core uses OpenAlex768 and MONET DINO PCA768. Training sizes are 524,288/1M/2M/4M and widths 1,024/2,048/4,096, corresponding to 3,545,346/12,595,714/47,211,522 parameters for the present 2D architecture. The core comprises 40 unique neural fits and 16 pinned UMAP fits after shared cells are counted once. Further controls and replication have explicit bounds, including a conditional extension to ten disjoint MONET 1M draws and a reserved 8M MONET support check before extending sample-sufficiency claims beyond 4M. Existing PCA exposure, local versus full source pools, family disjointness, approximate graph quality and reference-membership fractions remain visible.

The future resource proposal is 21 elapsed days, 420 GPU-stage hours, 6,000 CPU-core hours and 20 GiB new storage across the data volumes, retaining 60 GiB free on each. It is not an allocation. Runtime/storage calibration and actual round 2 closure precede admission. The handoff prompt includes the proposed ceilings so later execution has an explicit contract.

## Durable outputs and completion criteria

The planned campaign maintains a stable report, daily learning journal, experiment register, capacity table, evidence manifest and open-question ledger. Its final answer names the smallest tested adequate model per task/population/density and the unsupported ranges. Scientific completion requires the full contrasts, learning curves, tail/coverage evidence and qualified uncertainty; a completed screening roster is insufficient. An operational close with missing required comparisons must say incomplete/resource-limited.

Research indexes and the living basemap guide link the plan and reassessment. Current round 2 work, thresholds, protected roles, source data, runtime code and coordination files are unchanged by this planning work.

## Verification

Parameter counts, raw score ranges, normalized geometry residuals, rare-region sampling probabilities, core fit counts and proposed resource totals were recomputed with standard-library arithmetic. The source record retains the original study before its correction banner and point-in-time round 2 documents; those live documents can subsequently change.

Validation passed: all 34 local links in the four new Markdown documents and the original-study addendum resolve; U0–U8 are present once each; handoff and plan agree on the resource envelope; resource totals and the 40-neural/16-UMAP core count reconcile. JSON parsing and whitespace checks pass. Of the 17 source hashes, only the original study differs after capture, exactly because its correction banner was then added; its original full text is retained in the record. Both repositories' targeted `git diff --check` calls pass. Existing unrelated/concurrent changes are retained. No GPU-dependent validation was needed or run.
