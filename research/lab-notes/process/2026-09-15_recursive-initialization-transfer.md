# Recursive initialization transfer across three final engines

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-recursive-full-attempt2/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/matched-recursive-score-attempt1/`; http://gsv.local:5194/baseline-comparison.html?maps=recursive

## Recursive initialization changes the engine comparison

Giving the three engines the same recursive starting coordinates changes the B250 ordering. Modern upstream rises from **60.30% to 66.21%**, a gain of **5.91 percentage points** with a paired 95% interval of **4.76 to 7.06 points**. Its recursive-minus-random recall intervals are positive at all seven registered budgets. This is a substantial change in these fixed maps, beyond the small near-threshold gains seen in several earlier experiments.

We captured one native recursive initialization, then transferred its effective coordinates to each final engine. Each engine retained its final policy, including modern upstream’s `good_initialization=False` and cuML’s explicit serial epochs. The archived random-start entry arguments and RNG digests were reproduced before the coordinates changed. This tests how the final engines respond to a common initialization; it does not reproduce the full native recursive recipe or isolate Adam.

[Compare all six maps](http://gsv.local:5194/baseline-comparison.html?maps=recursive), paired by engine. Procrustes alignment, flat views of the same 3D maps, and the linked flashlight remain available. Each aligned map initially fits its own panel; enable **Shared frame** to compare them in one display extent. Display scale is not a neighborhood-radius metric.

| Engine and start | Recall B250 ↑ | Panel AUC ↑ | Direct distance ratio ↓ | Scale-fitted stress ↓ | Local-radius correlation ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Modern · random | 60.30% | 0.1819 | 1.3315 | 0.4095 | 0.5371 |
| Modern · recursive | 66.21% | 0.2730 | 1.2709 | 0.4055 | 0.5634 |
| Compatibility · random | 63.64% | 0.2369 | 1.2816 | 0.4061 | 0.5981 |
| Compatibility · recursive | 64.64% | 0.2763 | 1.2796 | 0.4301 | 0.5970 |
| cuML · random | 63.13% | 0.2394 | 1.2851 | 0.4064 | 0.6026 |
| cuML · recursive | 63.69% | 0.2755 | 1.2835 | 0.4300 | 0.6080 |

Modern benefits more from this initialization at B250: its registered four-map initialization interaction is **+4.91 points** relative to compatibility (**3.59 to 6.30**) and **+5.35 points** relative to cuML (**4.07 to 6.70**). With the recursive start, modern’s B250 advantage is **+1.56 points** over compatibility (**0.77 to 2.41**) and **+2.52 points** over cuML (**1.67 to 3.30**). Those intervals come from paired four-map or two-map draws, respectively; they are not differences of interval endpoints.

The remaining metrics show tradeoffs. Panel AUC improves for all three engines, but modern still has slightly lower AUC and lower local-radius correlation than the other recursive maps. Its direct distance ratio and global stress are lower. Recursive transfer increases stress for compatibility and cuML by about **0.024**, with positive paired intervals, while modern’s stress-change interval crosses zero. The compatibility recursive map also has **43 rows in exact duplicate-coordinate buckets**, with a largest bucket of four; the other five maps have two million unique coordinates.

The new numerical audit passed **131,586 checks**, with **135,298 checks inherited** from the random-start controls. Root review checked **300** receipt, coverage and claim conditions. All **117 new metric entries / 171 scalar components** across the nine registered comparisons are retained, alongside the 39 historical entries. The CPU pilot, full score, independent audit and root closure charged **721.35 seconds** against the 2,700-second score envelope; visualization work is accounted separately. The sealed producer report still contains a pre-audit pending sentence; the later audit and root terminal establish completion.

These are fitted-population, native 3D results on the same two million rows, 900 excluded queries, 1,999,100 references and 1,800-point panel. The 2,000-draw intervals describe source-stratified query or panel resampling on exposed development data, not uncertainty across initialization seeds or engine runs. Compatibility remains nondeterministic. The result supports testing initialization and final update policy together; it does not establish a universal winner, synergy, equivalence, or a promotion decision.

Result SHA: `c1a3fa9ec1073ac5b0a1530e2c40422c6a91507400fe53f11d651ea7adebb7f6`. Audit SHA: `6812b9187451aefa9235e986af980999a2f1ffe414d2ed3005b2ef85433f77c4`. Array archive SHA: `d3036270ff6e730c70507d1e0b3e9c1f95b3d34140f2dedcc3c30edd4b86a843`.
