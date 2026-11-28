# P3 round three response to independent review

2026-10-30. Review hash: `963f72845bcb5e38c7224899d0210fe7d96e81f7aac339e1426f4c2cc10f815a`. The [binding revision](round3-revised.md) accepts all three requested repairs. Frozen proposal, math, source ledger and manifest are preserved.

| Finding | Disposition | Concrete repair and closure evidence |
|---|---|---|
| R3-1: mean Amdahl share does not rule out p95 gain | Accepted | Withdraw the mean-to-tail inference. Restrict Amdahl and break-even equations to fixed work or valid additive means; keep measured complete-path p95 as the original endpoint. State the pointwise-lower-bound condition needed for a quantile bound and forbid summing isolated component p95s. Synthetic 94/6 request fixture reproduces the reviewer's counterexample. |
| R3-2: early-only cache check misses late/ID faults | Accepted | Preserve 128 direct rows but select early/late, representative boundary neighbors and largest-gap fillers after freezing the tile plan. Validate every metadata ID/order/count/unique binding and tile coverage. Compare direct canonical bytes through the actual production ID gather, including repeats/reordering. Synthetic later-tile shift, duplicate ID and wrong-gather fixtures must fail. Wrong bindings are validity failures, not compiler negatives. |
| R3-3: joint projection retains coupling | Accepted | State that recurrence is removed while shared-head and joint-projection coupling remain. Derive the exterior hidden/display cross derivative and add that direction to the already budgeted finite-backward qualification. Preserve the 35D norm and all serving arithmetic. |

Also accepted the useful accounting clarification: the registered timing workload is 2,958,000 projected rows across two spaces, including 986,000 teacher rows, with warmups and repeated calibration rows counted. The maximum four-consumer feature traffic is 17.527 TB of logical reads. These refine the future ledger; no fit or allowance increases.

The ordinary-distance rank theorem, full-reference maximum, finite-panel/precision limitations, native-source versus teacher-agreement separation and matched P/D information contract remain unchanged. I agree with the reviewer that a useful training-stage result may survive an unfavorable serving result, and that a pre-fit cost deferral supplies no student-quality evidence.

The 06:45 evidence update is recorded only as a later context addendum. Native anchor/insertion effects do not validate the proposed operator. R4 remains a separate unadmitted comparison and has priority only after this R3 revision is submitted for closure.

The [synthetic receipt](round3-revision-fixture-results.json) verifies the three algebra/validator witnesses within the original CPU limits. No real cache, GPU, model, source graph, corpus role or queue was touched. Future production validation is specified, not claimed completed.
