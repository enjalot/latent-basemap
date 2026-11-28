# Preliminary independent review of the 48-hour portfolio

Frozen 2026-10-30 05:05 UTC. **Retain the allocation as a working ceiling.** Its arithmetic is sound, and it avoids the earlier mistake of making tight recall the only reason to continue an investigation. Four small accounting/interpretation rules should be explicit before the final execution handoff. No evidence here requires another experiment, a larger budget or rejection of a track.

I independently read [program-48h.md](../program-48h.md), [comparison-contract.md](../comparison-contract.md) and [findings.md](../findings.md), checked the relevant rules in the [exploration framework](../../../../guides/basemap-exploration-evaluation.md), and read the [navigation contract](../navigation-contract.md). I inspected only the cost portions of the preserved first-round revisions to verify the 18.75-hour subtotal. I did not use another portfolio review as a substitute for this audit. No experiments, corpus/model loads or resource reservations were performed. All M4 reviews are preserved.

This is a preliminary review of the allocation and selection policy. The exact R2 roster is deliberately pending. Its absence is **not an objection**, and this review does not demand premature choices among those cards.

## What already holds

The stage arithmetic is `19 + 18 + 6 + 5 = 48`. The first-round initial requests are:

| Track | P1 | P2 | P3 | P4 | M1 | M2 | M3 | M4 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU-stage hours | 2.00 | 2.00 | 2.25 | 2.50 | 2.50 | 2.50 | 2.00 | 3.00 | **18.75** |

Thus the first-round requests fit the 19-hour breadth envelope, with 0.25 hours unassigned. These are complete-card forecasts, including their own listed pilots, scoring and allowances. They are not measured runtimes or evidence that all cards will qualify. Second-round alternatives must replace or resize these slots; they do not add a second breadth allowance.

Up to three deeper investigations at at most six hours each fit 18 hours. The stronger restriction—each also remains inside its selected card's actual allowance—is correct. Shared operating-range work is additional declared contrasts, not a second invoice for the initial cards' mandatory scoring. Embedded card contingencies and a global reserve can coexist: their presence is conservative budgeting, not itself double counting. The actual charge must still have one owner.

The occupied-reservation definition is appropriate. CPU work while retaining a GPU reservation still consumes GPU-stage time; off-reservation CPU work has a separate ledger. On multiple authorized GPUs, charge the integral of the number of reserved devices over time, not elapsed wall time. Sharing a producer saves execution cost once; it does not erase that producer's inherited information or downstream state.

The scientific structure also survives review. Within-track contrasts are primary; mismatched cross-track scores are descriptive. Validity, mechanism, utility and promotion remain separate decisions. A diagnostic must resolve a named uncertainty. Underexposure, active optimization, incomplete controls and resource limits are not family rejections. The program retains explicit room for the owner's higher-dimensional/window question while refusing to fill quotas with invalid experiments. No threshold in the synthesis establishes a universal capacity law.

## Stable objections and minimal repairs

These are medium-severity handoff ambiguities, not current arithmetic failures or permission to expand the program. Existing prose already points in the right direction; the repairs make its enforcement unambiguous.

| ID | Issue and concrete failure mode | Minimal repair and closure evidence |
|---|---|---|
| **B1 — medium: diagnostic denominator and classification** | “The smaller applicable allowance inside its selected branch” does not identify the denominator or cumulative counter for the 15% ceiling. A two-hour screen could incorrectly borrow the ceiling from an unselected six-hour track total, reset its diagnostic counter at a later checkpoint, or relabel the same retry as depth. | Define the allocation unit prospectively. For a diagnostic attached to an admitted branch with cap A, require cumulative diagnostic time D ≤ 0.15A and within the explicit remaining branch allowance, regardless of which ledger bucket pays. An unselected conditional request does not enlarge A. Preserve the framework's single diagnostic continuation for the same question; a different primary depth allocation needs its declared contrast/uncertainty and a recorded selection decision. Close with this rule in the program, not another experiment. |
| **B2 — medium: reserve transfers and shared-cost reconciliation** | One ledger owner prevents duplicate actual charges, but the handoff also needs to prevent a reserve draw from silently overriding a card cap, or a shared operating-range slot from repeating a density contrast already funded inside a selected depth card. Conversely, subtracting forecast shared savings before the common asset actually qualifies can overcommit the portfolio. | Require an allocation ledger with immutable card/version, task/asset ID, producer and consumers, owning bucket, original/revised cap, attempted charge, remaining commitment and transfer reason. Register a reserve transfer before incurring it, preserve the old forecast and state which scope it buys or replaces. Distinguish actual incremental execution cost from attributed dependency cost. Reconcile shared assets/contrasts when the roster freezes; reserve savings only after compatibility and ownership are established. No exact roster is required now. |
| **B3 — medium: resource caps must precede cost pilots** | The resource paragraph says CPU, memory, scratch and retention caps will bind *after* final-roster cost-only qualification. Qualification itself allocates tensors, reads data and can fill scratch. A capped GPU pilot is not automatically a bounded host/disk operation. | State a two-step admission: first give each pilot provisional hard GPU/CPU/wall-time, host/device-memory, scratch and retained-output limits plus free-space-floor checks; then use its observations to qualify or reject the complete card. Stop the pilot at its limits. Final caps may be refined after measurement, but the measurement is not uncapped. This requests a sequencing rule, not final numerical portfolio caps today. |
| **B4 — medium: selection-conditioned uncertainty** | The contract acknowledges exposed development selection and conditional query intervals, but a reader could still treat a selected deeper result's nominal interval as an unconditional program-wide claim. Reusing the same query families for selection and follow-up is not fresh confirmation; within-card multiplicity control does not automatically cover selection among eight tracks and adaptive questions. | Add an explicit sentence that reused-development follow-up intervals remain exploratory/conditional on selection, with no unqualified portfolio-wide 95% claim. Keep all initial dispositions and selection reasons visible, including invalid, stopped and unadmitted cards. A separately authorized confirmation role or prospectively valid selection-aware procedure is needed for stronger confirmation, not for continuing this exploratory program. No extra role or experiment is demanded by this review. |

For B1, concrete arithmetic helps: 15% of a two-hour initial branch is **0.30 hours**; 15% of a separately admitted four-hour branch is **0.60 hours**. A 1.25-hour learned2 comparison is not a small diagnostic under either allowance. The root program already correctly requires P1's request to be selected as a primary deeper comparison. Preserve that rule. The five-hour portfolio reserve is not an alternative denominator, and 15% is a ceiling, not a requirement to spend that much.

Primary deeper work may legitimately continue the same pair when additional exposure answers a declared unresolved question. The point is not to prohibit continuation, but to retain the distinction between a planned deeper scientific comparison and repeated unchanged rescue work. A primary allocation cannot retroactively turn an invalid screen into a positive mechanism result.

For B2, the first-round cards illustrate why task-level ownership matters. Some conditional cards already include denser-reference scoring; M2 also proposes a bounded K64 routing contrast. If selected, those exact activities cannot also become “new” shared-stage contrasts. A genuinely different tier, resolution or controlled combination can use the six-hour stage when declared and priced. Similarly, a shared producer can appear in every descendant's dependency description while its actual occupied GPU interval appears only once in the execution total. The program already states the principle; the ledger makes it checkable.

## Screening, operating range and promises

I find no need to reopen the breadth rule as an eight-way leaderboard. A screen can establish a routing effect, a useful navigation/geometry tradeoff, a systems benefit or an informative narrow negative. It must retain the decisive comparison and its complete profile. “One decisive first comparison per track” should mean one admitted **card**, potentially with several indispensable arms, not a forced two-fit budget. The common contrast menu is not a waiver of the selected version's repaired controls. This is already consistent with the program's instruction to select exact cards and drop optional scope first.

The common framework's 2M-support/1M-reference primary benchmark also matters: smaller architecture panels can establish mechanism and feasibility at their declared setting, not inherit the stronger primary benchmark or promotion interpretation. The program need not force every cheap screen onto that population. It must preserve the smaller-panel label when comparing or selecting it.

Selection can reasonably use expected information gained per cost, uncertainty resolved and diversity of mechanisms. It need not be an automatic ranking by B15 or p-value. However, no selection policy can recover a missing decisive comparator or turn a cheap underexposed miss into a family-wide negative. The current comparison contract handles this correctly; B4 adds the needed statistical reporting boundary after selection.

The six-hour operating-range envelope is internally honest: density, finer windows and component integration are competing priorities; not all are promised. Naming the mandatory contrast and ordered optional alternatives when the roster freezes is an appropriate pending task, not a missing result now. Its admission must still price both sides of the contrast, compatible truth, projection and scoring. Existing larger references are not cost-free just because they already reside on disk.

Any resulting “operating range” should be a table of **tested conditions**, not an interpolated continuous guarantee. One denser panel tests that tier; it does not establish behavior at all intermediate populations or at 100M. Increasing chart count changes payload, capacity per chart and supervision per chart, so the registered question must say which are held fixed and which jointly change. The program already warns that sixteen charts do not establish useful 100M detail; a balanced 100M/16 partition alone has 6.25M records per chart before overlap.

The navigation contract provides a further legitimate boundary: point-selected named views and discrete switches can be useful without arbitrary-rectangle selection or continuous spatial zoom. The first-stage cost promise should not silently acquire those product capabilities. The present program explicitly excludes an implicit product build and large new graph work, which is the right scope. If only the mechanism cards fit and the shared stage is unadmitted, report the remaining operating-range question as untested rather than imply that the full range deliverable completed.

## Handoff and snapshot identity

Keep the 19/18/6/5 structure as a provisional maximum. Repair B1–B4 in prose and the eventual ledger schema; select the exact R1/R2 cards after their reviews. Final qualification may leave hours unused or reduce breadth. That is preferable to weakening one arm after quality is visible. None of these repairs requires accessing the active campaign's protected outcomes or disturbing its queues.

Reviewed working-file SHA256 values:

```text
program-48h.md       54ff478a473edb48d45a37ec959f195154dff3e93465f40eefbe3e893069f000
comparison-contract.md 25fa7c07961c98c0679630799a595c17089a395a9760a39daf706a0d6a1263a0
findings.md          c4ad9c1dab3b0736bd599ab5a8794f2b6fd1b2ec99fcfe3004908331d66f338e
navigation-contract.md 59c4038ffaf430fd02ba7374af5ceba2a50480b224440eaa82252e7b4c4886e3
exploration framework 4eee8d47338b7a06723ea794c44fe2d856a5058f9a65d7fceb0c7f281dd67703
```
