# Card071: the existing4M finish is a tradeoff, not an upgrade

CPU-only rescore of Card053 unchanged-half continuation versus its Card0334M parent. No new training and no new gate. Twelve full-panel arithmetic/reproduction checks and19 separate provenance/interval audit checks passed. Prior053FAIL unchanged.

B250 recall on the250K reference rises.75756→.77409 (+.01653); sparse-decile B250 rises.51847→.54640. On the exposed1800co-ranking panel, inverse-K R_NX AUC falls.27887→.27531, delta−.00356 CI95[-.00643,-.00059]. T15 delta−.00687 CI[-.01159,-.00227]; C15 delta−.00663 CI[-.00968,-.00360]. CPD delta−.00205 CI[-.04225,+.03738] does not establish a global-distance change.

These measurements differ in reference population and scale. They show complementary quality changes, not a causal exchange of one metric for another. Extra40Kupdates,optimizer restart andLR1e-4 remain confounded in this historical arm. It is not evidence that a small-head finishing gain generalizes to4M, and it does not justify duplicate training of the existing control.

New RNX/T/C checked against independent prefix-sum and tie-aware implementations; all four intervals reproduced in a separate auditor, CPD via centered-rank Pearson arithmetic. Original instrument and saved coordinate hashes bound. No fresh data, no full103.8M evaluation, no neural inference repeated. First separate audit finished arithmetic but failed JSON serialization of NumPy booleans; original auditor preserved and values cast to Python bool, then rerun passed. Scores unchanged.
