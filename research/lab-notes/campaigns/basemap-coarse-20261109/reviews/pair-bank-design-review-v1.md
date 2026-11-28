# Independent pair-bank coverage design review

November 08, 2026, 11:27 PM EST. **PASS as a prospective design; no numerical work or launch is admitted.**

Scope: `decisions/12-pair-bank-design.md` and the already reviewed D2 findings only. No A2 outcomes, implementation, graphs, models, arrays or new computations were inspected. The later reason, exact roster and resource admission remain conditional on completed A2 evidence and review/commit gates.

The proposed short full-bank RANK versus short A2 RANK contrast is scientifically useful. It holds source support, residual architecture, coordinate objective/stream, horizon, initialization and the original-bank coefficient calibration fixed while changing the pair bank. Preserving all original rows avoids redefining the old anchors' targets. Calibration on the frozen old bank addresses a material confound: otherwise expanded-bank gradients could alter the coefficient as well as the training examples. Exact warmup/coefficient agreement must be verified; its failure cannot silently become a successful controlled comparison.

The design appropriately limits the claim to the effect of this expanded bank and its resulting sampled triples. A gain would not uniquely establish finite coverage as the cause of earlier failures, and a loss would not rule out other coverage or loss designs. Every A row being present in the bank also does not by itself prove that every row received a nonzero weighted training contribution. Final gradient diagnostics on the original 32 batches remain an old-bank diagnostic, not a full-bank gradient estimate.

The later exact registration should freeze the following details before any preparation:

- Name and hash-bind all six inherited arrays; specify their preserved prefix, canonical/stable-ID interpretation and the exact complement/order of appended A rows. Require each A row exactly once and unchanged inherited values, ranks and negatives.
- Supply source-specific PCG64 seeds, permutation/draw order, integer sampling semantics, final padded-batch handling and pending-row order across retries. Retain the registered initial-plus-at-most-15-retry rule, self/positive exclusions, FP32 search/candidate arithmetic, cutoff and tie policy. Predeclare witnesses on appended rows as well as prefix-preservation checks.
- Bind the A2 comparator, old calibration bank/events/RNG state and exact initialization/warmup/coefficient equality requirements. Specify full-bank anchor/rank sampling, the switch after calibration, pair RNG restoration and ramp semantics. Report bank census separately from effective sampled coverage if making a claim about training exposure.
- Preserve both sources, unchanged panels and both reference tiers, all six budgets, paired-family contrasts, fixed M1 baseline, package/request measurements and exposed-selection qualifications. A new surrogate readout on the expanded bank would require its own declared estimand; the old-bank diagnostic cannot substitute for unseen coarse quality.
- Provide complete graph/fit/consumer CPU and GPU bounds, storage requirements and live accounting, charging preparation and failed attempts. Measured A2 rates, the graph forecast and its uncertainty must determine admission; 20% margin is an allowance, not a runtime guarantee. No long full-bank fit follows automatically.

These are requirements for the later exact card rather than objections requiring an immediate design rewrite. The current note preserves the intended scientific distinction and appropriately defers launch.
