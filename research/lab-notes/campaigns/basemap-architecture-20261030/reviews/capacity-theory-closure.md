# Closure of the capacity theory review

Independent reviewer: `review_m2_flow`. Frozen 2026-10-30 04:51 UTC. Checked the actual revised [capacity-theory.md](../capacity-theory.md) against the preserved [review](capacity-theory-review.md) and [response](capacity-theory-response.md). No new experiment or source theorem was needed.

**All requested corrections are closed.** The revisions preserve the valid formulas and remove the identified scope ambiguity. No new substantive defect or experimental gate was introduced.

| Finding | Verified repair | Status |
| --- | --- | --- |
| C1: density quantifier | Line 57 now says growth *can* increase competition, retains the density note's conditions, and gives the exact isometric exception. It distinguishes approximation accuracy from projection-induced competition with an exactly known map. | Closed |
| C2: Yarotsky scope | Line 9 now specifies positive integer smoothness, the unit `W^{s,infinity}` ball, uniform error, weights and computation units, and the small-error asymptotic regime. These match the primary theorem already independently verified. | Closed |
| C3: local-error aggregate | Line 27 identifies maximum error or a normalized weighted mean of equal local errors and correctly distinguishes an unnormalized sum. The cancellation and allocation formulas remain unchanged and correct under their illustrative assumptions. | Optional clarification completed |
| C4: coupling versus conflict | Line 47 now gives the harmful-sharing condition `g_b^T J_b J_a^T g_a < 0`, correctly corresponding to a positive first-order loss change under gradient descent. It also states differentiability and retains the limitations concerning Adam and shared parameters. | Optional clarification completed |
| C5: source and universality distinction | The composition assumptions, statistical versus graph-data distinction, and lack of a corpus-wide or neighborhood-universality guarantee remain explicit. | Verified; no repair required |

The note supports architectural hypotheses and bounded comparisons. It still does not identify the corpora's intrinsic dimensions, prove that a useful 2D/3D target exists, or certify that a particular optimizer learns it. Those remain empirical questions, not unresolved defects in this theory note.

Reviewed artifact SHA-256 values:

```text
capacity-theory.md
a2bc0f7b30a917f897da7b65ce591af7b9ac61338f6d87197a7abd897235e854
reviews/capacity-theory-response.md
bafd8d98d096461e6ed4315ab40ae7e831effe2dfba694a6a22dd7e3fb7b4b10
```

Preservation checks matched the prior recorded hashes: capacity review `bf0e507a98338275858f1409c95e181eddec49210beeadb2870553783441a84b`; M2 round-one review `737c25d6693c0bc605d614b86d75bfdd10d14e4abbd26235ebf90c1fbdaf3f87`; M2 closure `78cca69fb1124f002c61c75acfd8a9cc7454162b9cc9ec4c296b6383e9e2ebe0`; M2 closure manifest `6f9fcdd48b7a48fe7be44a5b76f448dc6e913d17b85d9be8ec3cb1faf632c261`. This closure is the only file written for this check.
