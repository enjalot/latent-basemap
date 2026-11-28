# Window resolution, population and local training exposure

Coordinator derivation, October 30, 2026. The calculations below concern an explicitly fixed partition and sampling model. They are not fitted laws for either corpus, proposed new datasets or architecture rejection thresholds.

Suppose a pointwise router assigns each record to exactly one of K named windows. Let p_j be reference-population mass in window j and q_j the query-population mass. Assume a fixed router, N iid references, an independently sampled query, and no additional query-specific eligibility exclusions. A query entering its assigned window has expected payload

`E[payload] = N * sum_j q_j p_j`.

When queries and references have the same distribution, this becomes `N * sum_j p_j^2 >= N/K`, in expectation over the reference draw as well as the query. Equal population window masses attain this expected lower bound. The arithmetic mean of realized window sizes is N/K even for a badly imbalanced partition, but it can understate the expected experience of same-distribution queries. The lower bound is not asserted for every realized reference-count vector weighted by the underlying query masses. Report the actual query-weighted distribution and its tails. If query and reference populations differ, the q_j p_j expression still applies under this model; the N/K lower bound need not.

Define `K_effective = 1 / sum_j p_j^2`. Then the same-distribution mean payload is N/K_effective. This is an occupancy statistic, not a count of independent learned functions or a source-neighbor coverage score.

For a perfectly balanced partition, these illustrative counts follow:

| Windows K | Expected reference draws/window at N=100M | Expected training draws/window at n=1M |
| ---: | ---: | ---: |
| 16 | 6,250,000 | 62,500 |
| 256 | 390,625 | 3,906.25 |
| 1,024 | 97,656.25 | 976.5625 |
| 4,096 | 24,414.0625 | 244.140625 |

The table counts draws. They are distinct records only with an additional no-repeat assumption; iid sampling from a finite corpus can revisit the same identity. A uniform sample without replacement from a fixed finite corpus also has expected regional count n times the regional population fraction, now with distinct identities. Increasing window count reduces expected records per component in either appropriate model. Under the homogeneous illustration, the ratio of expected served and training counts is N/n; this is not the expectation of a random ratio, which can be undefined in empty training windows. That ratio alone does not determine generalization: smaller local domains, shared features and a simple target can make fewer local examples sufficient. The table is a reason to measure distinct local exposure, not a minimum-sample rule.

For n iid training draws and a partition fixed independently of those draws, a window receives `Binomial(n,p_j)` visits and has empty probability `(1-p_j)^n`. For sampling n distinct identities without replacement from M records, of which M_j lie in the window, the count is hypergeometric and the empty probability is `choose(M-M_j,n)/choose(M,n)` (zero when too few outside records exist). A partition optimized on the same sample does not inherit these fixed-partition statements automatically. Repeated pair events also do not create new distinct records. In an actual card, count distinct positively supervised endpoints, edges and source-family coverage per component instead of substituting update count into n.

If each reference is stored in an average of m overlapping windows, total membership incidence is mN and the mean chart payload is mN/K. The query-weighted payload depends on the selection rule, overlap and load distribution. Returning multiple windows also requires charging their union, duplicate handling and coordinate copies. No overlap setting is free simply because each individual chart looks small.

## Consequences for architecture selection

A separate-head model allocates real parameters to each window. Under a fixed total local budget P, equal allocation leaves P/K parameters per head before routing overhead. A shared conditioned decoder can reuse most weights, but its possible chart IDs do not represent that many independently learned maps. A compositional code can describe many addresses while retaining few shared parameters; source coherence and adequate supervised combinations remain empirical questions. The [capacity note](capacity-theory.md) gives an illustrative case where smaller domains and fewer parameters cancel exactly.

A hierarchy can make route evaluation cheaper than comparing against every leaf. It does not change the payload or exposure arithmetic for the final selected leaves. A continuous field can share local coefficients across several projected neighborhoods; then those coefficients' distinct endpoint visits and projected aliasing replace a simple per-leaf count. A higher-dimensional code can improve source coverage at a given payload, but a claim of finer spatial zoom also needs the [navigation operation](navigation-contract.md) to be defined.

The proposed 48-hour program should therefore preserve one useful resolution question for a selected candidate: does improved source-neighbor coverage and local recovery survive at a smaller actual payload, with sufficient distinct exposure and affordable state? Use a bounded, prospectively selected contrast, and keep coverage and conditional geometry separate. A successful K16 mechanism screen is a valid finding even when useful 100M resolution remains open. A K256 comparison on a smaller population is also not automatically evidence at 100M.
