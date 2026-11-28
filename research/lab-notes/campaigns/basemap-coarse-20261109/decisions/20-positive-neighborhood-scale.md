# W3 decision — narrow the positive neighborhood scale

Recorded November 09, 2026, 3:19 AM EST, after complete W2 outcomes and before W3 work.

W2 self anchoring is better than M1 anchoring by the registered common point utility (0.823882 versus 0.817531), and improves R0.1% in all four paired comparisons. It still loses R0.1% against unchanged E1, while improving the OpenAlex broad recall and both sources' tails. This leaves a concrete question: does equal attraction to source ranks through 2,000 contribute to the tighter-budget loss?

Select one common self-anchor control for both sources, then change only the sampled positive columns to ranks 100 and 250. Use fresh unchanged E1 initializations, the same 458,752-update horizon, same full bank and far negatives, coordinate anchor, frame and numerical coefficient. Do not continue the already trained W2 function. The scale contrast can change gradient strength; it does not uniquely diagnose a mechanism.

The completed W2 controls forecast 0.817581 additional fitting hours and 6.431290 cumulative fitting hours. With 20% fit margin, extra per-fit guards and projection/request bounds, the new GPU-stage maximum is 1.098056 hours, for 7.415336 cumulative hours, below the 7.5-hour planning and 8-hour hard ceilings. Reserve two CPU-core hours. Both volumes retain the required free space.

This is an informative final fit pair within the requested 5–7 useful fitting hours. The remaining budget does not justify an unchanged extension of the low-value earlier fits. After this round, evaluate actual cost before closure; this decision neither authorizes another fit nor claims that unknown recipes cannot improve the map. Independent review of W2 scalar claims and this exact registration, root adoption and local commits precede launch.

[Exact registration](../registrations/pair-scale-v1.md) · [W2 interpretation](../experiments/warm-anchor-interpretation.md).
