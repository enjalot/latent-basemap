# Card077: 2M negative-policy new-query confirmation passes

Fixed 2M candidate passes new-query confirmation on the original 250K reference. Same training pair, not seed replication or full-reference validation.

Uniform-minus-ranked R_NX AUC +0.01348106, paired 95% CI [0.01113681397672836, 0.015829939371202216]. Overall gate True; failed checks []. Independent numerical audit 1474 checks PASS. All original thresholds remain unchanged; no public replacement.

Radius Spearman: {'original': 0.6445692441235361, 'ranked': 0.6431303720833079, 'uniform': 0.64659193557511}. Equal-source B250: {'original': 0.7522901234567901, 'ranked': 0.765851851851852, 'uniform': 0.767425925925926}. Guards are point margins, not confidence-bounded noninferiority. Policy includes sampling support, base-negative scaling, and RNG differences; no isolated mechanism claim.

First encoder audit failed at distance error 4.63056e-6 > frozen 4e-6. Original evidence preserved under card077-before-fp64-truth. Exhaustive FP64 recomputation on identical stored FP32 normalized inputs changed one of 10,800 neighbor sets before any quality score. New encoder audit passed without changing tolerance, model outputs, query draw, or gates. New queries have explicit support exclusions; prior whole-corpus coordinate/reference exposure is possible.
