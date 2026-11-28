# Card078: reference density limits the browsing-quality claim

All103,816,750 rows projected through fixed073ranked and075uniform2M heads; original023 coordinates reused. Exclusive GPU stage1,078.879seconds, no training/re-embedding. CPUscore272.214seconds plusaudit33.384seconds;2,099 independent checks PASS. Full-map memory bounded; source and output identities preserved.

| Reference rows | Original B250 | Ranked B250 | Uniform B250 | Uniform at 0.1% budget |
| --- | ---: | ---: | ---: | ---: |
| 250,000 | 0.74733 | 0.76237 | 0.76326 | 0.76326 |
| 1,000,000 | 0.61111 | 0.63741 | 0.63807 | 0.80719 |
| 4,000,000 | 0.38652 | 0.42156 | 0.41422 | 0.82652 |
| 16,000,000 | 0.20385 | 0.22763 | 0.22178 | 0.83733 |
| 103,815,850 | 0.07407 | 0.07711 | 0.08030 | 0.84874 |

Full-reference uniform-minus-ranked B250 {'difference': 0.0031851851851851854, 'source_stratified_CI95': [-0.0031129629629629628, 0.009112962962962955]}; uniform-minus-original {'difference': 0.006222222222222223, 'source_stratified_CI95': [-0.000444444444444445, 0.01296296296296296]}. Both intervals cross0. Uniform-minus-original at B103816 {'difference': 0.01014814814814815, 'source_stratified_CI95': [0.0017037037037037053, 0.019037037037037036]}: interval positive, but this is about104K inspected points, not fixed-effort browsing.

Radius Spearman original0.655946/ranked0.676987/uniform0.655341. Lower uniform-minus-ranked point correlation is descriptive; this card did not preregister a radius confidence interval or promotion gate. Exact all-final-inactive counts original145/ranked34/uniform15 of103.8M. This confirms that specific constant-output mechanism is rare in these heads, not that other bands or semantic ambiguity are absent.

Previously exposed900query IDs, excluded from all reference tiers, with separately recomputed/audited encoder truth per tier. These are not the new077confirmation queries or training seed replicates. Equal-source table; natural-corpus weights and source breakdown retained in score. Fixed and fractional budgets answer different operational questions. No public replacement.079one-arm base-weight contrast was registered before reading078quality outcomes; unchanged gates and reusedcontrols.
