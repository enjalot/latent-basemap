# Independent review of geometry-ceilings.md

Reviewer: M3 independent reviewer. Frozen October 30, 2026, 04:55 UTC.

**Verdict: sound within its stated scope. No required repair, experiment, admission condition, or portfolio change.** The note gives a valid conditional bound for a common query/reference population and correctly explains why it does not establish a ceiling for the held-out query/reference benchmark. This review uses the primary paper and symbolic arguments only; it does not inspect corpus data or generate numerical examples.

## Stable findings

### G1 — Optional editorial clarification: state the counting metric's domain

Severity: low editorial priority; not a mathematical defect.

The equation assumes an unweighted source graph with exactly `k` outgoing edges at every vertex, an equal-weight average over every vertex of the same finite set, and `1 <= k, B <= |V|-1`. These conventions are naturally implied by the note's nearest-neighbor graph language. Stating them beside the equation would prevent someone from reusing its denominator for varying candidate counts, weighted queries, or per-query exclusions. No change is necessary for the claim as written.

### G2 — Verified: deterministic adaptation and strict kissing constants

Severity: none; closed by source and proof check.

[Bahadır–Ceyhan, Definition 4.1 and Lemma 4.2](https://arxiv.org/html/1606.01944v1) define `kappa'(d)` using unit vectors with pairwise distances strictly greater than one. This is the note's `kappa_strict`: 5 in dimension 2 and 12 in dimension 3. Randomness supplies the absence of ties; the geometric argument otherwise applies to fixed configurations.

Reviewer proof check: translate a receiving vertex to the origin. Among its incoming B-neighbor vertices, select the farthest remaining point `u`, then remove it and all remaining incoming vertices closer to `u` than the origin is. At most B vertices are removed: `u` itself and at most B−1 closer competitors. Repeating produces selected vertices whose mutual distances exceed the larger radius, by the no-tie assumption. Their directions have pairwise angles greater than 60 degrees, so there are at most `kappa_strict(d)` selections. Thus the original incoming count is at most `B*kappa_strict(d)`.

The note's deterministic assumptions are sufficient. Collisions or credited ties are outside this proof, as the note already says.

### G3 — Verified: intersection-edge counting bound

Severity: none; closed by independent derivation.

Let `E_s` be the specified source graph, `E_y` the displayed B-neighbor graph, and `I = E_s intersection E_y`. At each head `v`, the recovered incoming count satisfies

```
indeg_I(v) <= min(indeg_E_s(v), indeg_E_y(v))
           <= min(a_v, kappa_strict(d) * B).
```

Since `|E_s| = k*|V|`, summing these counts and dividing by `k*|V|` gives exactly the note's equal-query mean recovered source-edge fraction. The source graph need not itself come from a low-dimensional embedding. This is a necessary upper bound, not an assertion that the upper bound is attainable. It may be uninformative. For B below k, the separate per-query bound `B/k` can tighten it, but omitting that tightening does not invalidate the stated bound.

### G4 — Verified: disjoint query/reference counterexample

Severity: none; closed by independent symbolic check.

For a query `q` within distance one of the origin reference `r`, and another reference `r'` farther than ten from the origin, the reverse triangle inequality gives `||q-r'|| > 9`, while `||q-r|| < 1`. Thus `r` is the unique nearest eligible reference. Any finite number of distinct queries can be placed in that neighborhood; in one dimension, generic choices in `(0,1)` avoid distance ties. Other queries are not eligible references and cannot displace `r`.

Consequently, a dimension-only incoming-count bound of this form fails for disjoint query/reference populations. This refutes transfer of this particular same-population argument; it does not claim that every possible geometric constraint on a bipartite benchmark disappears. Query-specific exclusions likewise require a separate argument because they change which competitors count.

### G5 — Verified: no current-corpus ceiling or new gate is claimed

Severity: none; closed by scope audit.

The opening, equation qualification, benchmark counterexample, and final paragraph consistently limit the claim. The note explicitly says that no corpus bound has been computed and authorizes no graph construction, reference scan, or rejection of a research family. It should remain a scope safeguard.

Only the linked six-leaf section of [coordinator-math.md](../coordinator-math.md) was used as mathematical context. Its angle-and-radius argument is a valid existence obstruction to preserving all six strict leaf-to-center nearest-neighbor relations in one plane. The high-dimensional example contains other distance ties, but its direct argument needs only the six strict relations; it is not an application of the globally tie-free lemma. Neither artifact treats that example as evidence about obstruction frequency, recall at larger budgets, or an observed corpus plateau.

## Receipt and disposition

The companion [hash receipt](geometry-ceilings-review-manifest.json) identifies the reviewed note and context file. Existing M3 review and closure artifacts were preserved. No new computation beyond metadata hashing, data or model loads, graph construction, queue operations, GPU work, or child-agent work occurred for this audit. No follow-up test is needed to validate these mathematical claims; any future corpus-specific claim would need its own correctly specified population and metric.
