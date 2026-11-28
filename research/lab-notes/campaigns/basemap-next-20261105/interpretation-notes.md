# Reading the overnight comparisons

Prepared November 5, 2026, 12:26 am EST, before either study's retrieval outcomes.
These notes guide interpretation; they add no gates, arms or stopping rules.

## E1: what would locate the loss?

L1−L0 and L2−L0 ask whether a learned local layout recovers ordering that the
restricted overview misses. Membership and its source-neighbor coverage are
fixed. L2−L1 asks whether changing this particular objective helps, holding the
head, accepted event stream and work fixed. A positive result in only one
source is a source-specific mechanism lead, not the registered two-source
benefit. A 3D result is secondary to the 2D question.

The ranking task compares graph-neighbor candidates with uniformly sampled
within-window points. Exact source distances determine which candidate is
closer. It does not explicitly mine difficult negatives or teach the order
among all of a query's nearest neighbors. High training pair accuracy with
poor B15 could therefore mean that the sampled task is too easy or operates
at the wrong neighborhood scale. It would not show that the representation
contains no finer detail. Conversely, low pair accuracy would leave fitting,
capacity and conflicting geometric constraints plausible. Cumulative training
pair accuracy is descriptive training evidence, not held-out ranking accuracy.

A gain at broad budgets with little B15 change suggests better coarse ordering
without an established fine-ordering benefit. A B15 gain with worse broad
budgets is a demonstrated tradeoff. Neither pattern identifies its cause by
itself. Useful next discriminators include a matched difficult-negative
objective, a capacity contrast at fixed objective, or an objective-scale
contrast. Such work needs a new registered identity; it is not an unchanged
retry of tonight's recipe.

Local ordering and global continuity are separate questions. We export local
maps and retain the original overview, measure the jump between two candidate
charts in that overview's frame, and report which source edges cross windows.
Union coverage says what a two-window view could expose; it does not establish
that overlapping training or blending would preserve ordering. If ordering
improves but jumps are large, overlap or seam constraints become a concrete
next question rather than a reason to erase the ordering result.

The distance objectives also leave each chart's translation and rotation
unconstrained by an explicit seam loss. A large raw jump can therefore include
coordinate-frame drift. Rigid alignment fitted only on frozen calibration
correspondences, then measured on separate exposed seam points, would preserve
local distances and distinguish this drift from incompatible chart geometry.
Allowing scale as well would preserve ranks but alter distances and the fitted
losses; it should be labeled as a separate extension. Neither diagnostic is
admitted as an additional experiment tonight.

## E2: what would identify a head effect?

The six fits share a frozen trunk within each source, use matched head parameter
counts and complete the same registered horizon. A surviving O6 advantage is
evidence for that complete head design on this representation. Count matching
allocates different amounts of capacity to the decoder, so it does not isolate
the operator from decoder allocation.

The old M3 result used joint training and different support. If the old MONET
gap disappears here, possible explanations include the fixed representation,
support change and head allocation. A matched frozen/joint contrast at the
same support could distinguish the representation-training explanation. It
would not be justified to attribute the historical gap to joint training from
tonight's comparison alone.

## Scope shared by both studies

The 4M reference tier changes both competition and the exact source-neighbor
target set; proportional budgets grow as well. Its contrasts describe the
operating range of the fixed maps, not crowding alone. Development and fitted
B/C queries were unseen by the A2M trunk and head, but their panels are exposed
and differ in how they were sampled. Panel differences do not by themselves
measure a causal new-point penalty.

Family bootstrap intervals quantify query-population uncertainty conditional
on one fitted realization and its support. They do not establish robustness
to another seed, support selection or a new domain. The morning review must
separate implementation validity, mechanism evidence, application utility and
promotion readiness, and name the observation that would distinguish remaining
explanations.
