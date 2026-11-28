# Public quality page: reference size and inspection budget

**Machine:** GSV. **Assets:** http://gsv.local:5194/quality-review.html, `gsv:/data/latent-basemap/sandbox/overseer-codex/card032-score.json`, archive `logs/process/2026-09-12_autonomous-24h-followups/quality-reference-density/`.

The quality page now shows all five audited Card032 heads at five reference sizes. A selector compares fixed budgets of 250 and 2,000 points with a 0.1% inspection fraction. The same 900 source-balanced queries are used at every size, but each reference has its own exact encoder-neighbor truth. Query positions are frozen: declining fixed-budget recall is not evidence that increasing corpus size moved these query coordinates.

At the 103,815,850-point reference, B250 recall is .04659/.09511 for the 6M 2D/3D heads and .05542/.10437 for the 12M 2D/3D heads. These 3D heads recover roughly twice as many neighbors within that budget. Architecture, initialization and dose also differ, so this is not an isolated causal effect of dimension. At a 0.1% inspection fraction, the four values are .86007/.87178/.87052/.88504, but that budget requires inspecting 103,816 points. The larger fractions cannot be presented as equivalent practical search effort.

Also make the candidate status explicit: the 2M half-strength 3D treatment passed fresh-query confirmation; the 4M version passed development gates but failed fresh sparse-region guards. No public default was replaced.

Browser checks: 415 pass across three widths (1100, 400, 320), all three density modes and all existing global plots, keyboard focus, exact source values, evidence links and overflow/errors. Desktop and narrow screenshots inspected. A separate two-panel Matplotlib SVG/PNG preserves the fixed-budget/fixed-fraction comparison for export. Its source and data receipts are archived alongside the served HTML.
