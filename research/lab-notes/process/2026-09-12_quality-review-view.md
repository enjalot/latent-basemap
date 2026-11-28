# What the quality scores preserve

**Machine:** GSV
**Assets:** [interactive page](http://gsv.local:5194/quality-review.html); `gsv:/home/enjalot/.agent/moonshine/basemap-quality-review/index.html`; [browser audit](2026-09-12_autonomous-24h-followups/quality-review-browser-audit.json).

Added a self-contained D3 explanation of inspection-budget recall, the older fixed-fraction convention, broad distance ordering and reconstruction. One slider illustrates the TriMap global-score formula using the fixed panel's PCA residual. A second figure shows all ten currently audited Card048 observations, with selectable vertical measures and a complete numerical table. Three predeclared checkpoints remain pending; the page says so explicitly.

The page explains that a global score around 0.977 is not 97.7% information preservation, distinguishes the 1,800-point diagnostic panel from the 10,660-query neighborhood instrument, and retains the separate fresh 2M verdict. It links to original metric literature, saved results, audit and protocol. Existing band, neighborhood-motion and text-format pages now link to it.

Browser validation passes 143 checks: all four metric views and values, slider endpoints/formula, keyboard focus, evidence links and desktop/mobile widths 1100/400/320. Mobile output was visually inspected. D3 is embedded; no external runtime dependency is required. This changes the research explanation, not the demo default or any scientific gate.
