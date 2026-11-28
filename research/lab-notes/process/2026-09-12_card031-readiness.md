# Fresh confirmation of the half-strength 3D scale model

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card031-confirmation/`; [frozen protocol](2026-09-12_autonomous-24h-followups/card031-half-scale-fresh-complement.md).

Card031 freezes 10,800 previously uninspected image queries, 1,200 from each of nine sources, drawn from the 84,471,903-row complement of the original 19,344,847-row pool. The historical directory name says 88M; the actual full corpus remains 103,816,750 rows. All three tested 2M heads were trained in the original pool.

The half-strength Card023 head is the selected treatment, ordinary Card018 is its control, and full-strength Card018 is descriptive. All checkpoints, source exclusions, query order, 250K reference, encoder-radius decile cuts and quality thresholds are frozen before projection. CPU admission passes 33 checks. Preparation took 13.2 CPU seconds with approximately 6.7 GiB peak RSS. Strict FP32 inference, a real device canary and independently checked encoder neighbors precede quality scoring. GPU-stage cap is 1,200 seconds; there is no training in this card.

The fresh panel tests whether Card023's development improvement transfers to complementary inputs relative to the original pool reference. It does not evaluate neighborhoods among all 103.8M points, introduce unseen source families, or replicate the training seed. The selected model must pass every original confirmation guard, followed by an independent saved-array and direct-distance audit, before a larger training or projection allocation.

Queue order is now 022 → 024 → 029 → 031 → 030. Card030's dependency changed before its launch; no model, dose, gate or active job changed. Root owns all runtimes and scorers. Card022 completed both 60K arms at 11:15 UTC and CPU scoring is running while Card024 performs its GPU admission tests.
