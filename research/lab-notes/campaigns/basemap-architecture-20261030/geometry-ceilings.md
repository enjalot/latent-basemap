# When a geometric obstruction applies to the benchmark

Coordinator scope note, October 30, 2026. This is a conditional mathematical diagnostic, not an estimated ceiling for either corpus or a new experiment requirement.

For one finite set V used as both queries and references, self exclusion only, distinct Euclidean distances and no coordinate collisions, a d-dimensional B-nearest-neighbor graph has indegree at most `kappa_strict(d) * B`. The constants are 5 in 2D and 12 in 3D. Bahadır and Ceyhan state this almost surely for their random point sets; the geometric proof applies to a deterministic configuration satisfying the no-tie assumptions. [Primary source, Lemma 4.2 and its definitions](https://arxiv.org/html/1606.01944v1).

The following counting consequence is our inference. Use an unweighted source graph with exactly k outgoing edges per vertex, an equal-weight average over all V, and `1 <= k,B <= |V|-1`. Let `a_v` count incoming source edges. Any admissible displayed configuration then satisfies

```text
mean recovered source-edge fraction at displayed budget B
    <= sum_v min(a_v, kappa_strict(d) * B) / (k * |V|).
```

Each recovered edge must be an edge of both graphs, so its incoming count cannot exceed either graph's incoming count. Summing over heads gives the expression. It may equal 1 and therefore say nothing. A nontrivial value would still bound only the stated common-population, strict-distance problem.

The current held-out query/reference benchmark is different. To see why the same argument fails, put reference r at the origin and every other reference at distance greater than 10. Put arbitrarily many distinct queries within distance 1 of r, without adding them to the reference set. Every query can have r as its unique nearest reference. The queries do not compete with one another, so their count is unconstrained by a kissing-number argument. This construction already works in one dimension with generic unequal distances.

Adding those queries to the reference population changes the candidate problem. Likewise, family-specific exclusions change which points compete. Coordinate collisions and tie-credit rules require their own analysis. A bound proved for one of these settings cannot silently be used for another.

For this architecture program, the useful lesson is to specify the query population, eligible reference population, tie rule and view-selection rule before invoking an output-geometry ceiling. The simpler six-leaf obstruction in [coordinator-math.md](coordinator-math.md) remains an existence counterexample, not evidence that it explains an observed plateau. No bound has been computed on corpus data here. This note does not authorize a new graph, reference scan or rejection of a research family.
