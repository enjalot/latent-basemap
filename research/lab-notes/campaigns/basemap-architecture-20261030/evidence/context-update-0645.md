# Evidence refresh at 06:45 UTC

**Read-only planning update, October 30, 2026.** The [four-file snapshot](snapshot-0645/manifest.json) captures published KB reports at 06:45:28 UTC. The main report was updated at 06:36:53 UTC. These are results of the independent active universality campaign, not of the architecture researchers. Earlier frozen proposals retain their own evidence cutoffs. Execution must refresh the final campaign evidence after it closes.

## More fitted support and more insertion anchors are different interventions

The [native support study](snapshot-0645/native-support.md) compares native layouts fitted on 65,536 versus 262,144 training points. The large fit is inserted either through the old 65,536 anchors or through all 262,144 anchors. Layouts and support stay frozen during unseen arrival. All native fits use the registered 200-epoch recipe; changed support also changes graph targets, negative populations and total work. This is neither a pure model-capacity intervention nor a feed-forward neural architecture comparison.

At **one million clean unseen references**, the paired B250 changes are:

| Space / output | Larger fitted support, old insertion index | Denser insertion index, same large geometry |
| --- | ---: | ---: |
| OpenAlex / 2D | −1.265 pp [−1.618, −0.882] | +3.903 pp [3.454, 4.326] |
| OpenAlex / 3D | −2.111 pp [−2.536, −1.681] | +5.280 pp [4.762, 5.801] |
| MONET / 2D | −5.988 pp [−6.813, −5.186] | +9.902 pp [9.049, 10.739] |
| MONET / 3D | −2.424 pp [−3.145, −1.711] | +7.635 pp [6.837, 8.407] |

The common fitted-point panel also loses broad-budget recovery with the larger layouts. An insertion-only explanation is therefore insufficient. The source report names changed locality targets/objective and optimization dose as unresolved explanations. A denser native insertion index can be useful without establishing that larger fitted geometry is better. Exact source-anchor lookup and retained support have a real serving cost; they are not interchangeable with a small network's parameters.

The report preserves current 4M targets separately from original 1M targets under 4M competition. Some OpenAlex fixed-target contrasts remain resource limited. Do not fill those cells from a current-target result or infer an unreported paired interval from marginal means. Fits and support draws are not replicated.

## Better windows can help through their insertion rule

The [overview-window study](snapshot-0645/overview-charts.md) uses a frozen native 2D overview partition and fixed training support. Within each partition it compares root coordinates with filtering, root coordinates inserted through restricted anchors, and newly fitted local coordinates with those same anchors. The full partition change also changes local graphs and negative populations; only the named within-partition controls isolate the corresponding stages.

At **262,144 clean references**, within the overview partition:

| Space / contrast | B15 change, pp [95% interval] | B250 change | B2000 change |
| --- | ---: | ---: | ---: |
| OpenAlex / insertion rule | +1.079 [0.910, 1.247] | +8.122 | +11.112 |
| OpenAlex / additional local geometry | +0.785 [0.599, 0.980] | +3.351 | +0.951 |
| MONET / insertion rule | +3.304 [2.922, 3.711] | +13.669 | +9.715 |
| MONET / additional local geometry | +0.127 [−0.257, 0.518] | −0.435 | −0.858 [−1.195, −0.526] |

Thus OpenAlex has an identified additional tight-neighbor effect from local geometry in this fixed-fit comparison; MONET's corresponding tight effect is unresolved and its broad B2000 effect is negative. Both show useful insertion-rule effects. This does not reject local neural heads or make the source and overview partitions information-matched architecture controls.

Root-to-child median displacement is 0.2018 root RMS for OpenAlex and 0.2526 for MONET; sibling disagreement is 0.5290 and 0.6526 respectively. These are aligned same-record transitions without an adopted perceptual tolerance or continuous-pan claim. Full serving includes inherited root placement.

## Other new reported evidence

The [main report](snapshot-0645/report.md) now includes the OpenAlex negative-window comparison at 323,102 successful updates: B15 −0.161 pp [−0.317, 0.003], B250 −1.366 [−1.934, −0.812], B2000 −0.138 [−0.824, 0.490]. This is sampler sensitivity on an unchanged 650,874-update schedule, not convergence or the original medium-model 2M/4M experiment. Native neural 3D and coverage-selection findings retain their earlier reported scope.

The [resource report](snapshot-0645/resource-accounting.md) records 8.377/24 GPU-stage hours, 47.268/240 CPU core-hours and 5.063/6 GiB physical allocation for that separate campaign. These charges are not architecture research usage and are not a forecast for our proposed cards.

## Implications for the architecture program

Keep filtering, access/anchor selection and coordinate placement distinct. Match a proposed operator's input anchors and source information before crediting its iterative or attention computation. Measure a useful source-memory or local decoder against a strong control with the same information, and report the cost of obtaining that information. More anchors, more fitted examples, more model parameters and better local geometry remain separate hypotheses.

The active campaign is handling these distinctions explicitly and preserving resource-limited cells as unresolved. Its published interpretation is on a good track relative to the earlier narrow-evaluation concern. That assessment is limited to the documents reviewed here; it is not an independent rerun or a promotion decision.
