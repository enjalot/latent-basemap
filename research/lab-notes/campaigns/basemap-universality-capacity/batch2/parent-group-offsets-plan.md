# Can whole parent groups remove cross-parent seams?

Registered October 30, 7:51 p.m. Eastern after source review and complete resource admission. [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-parent-group-offsets-v1.json). [Triggering evidence](cross-parent-seams.md) · [Earlier translation study](frame-translations.md).

H29 improved agreement between fine 3D charts and their parents. H30 then showed that the parent frames disagree across parent boundaries. H34 asks how much of that disagreement is removable by translating each parent and all four of its children together. This preserves every within-parent relation and each child-to-parent difference, while allowing the group to move relative to the fixed 2D overview.

The earlier H10 translation study used 16 independent 2D charts, weaker support and barycentric insertion. This follow-up uses the completed 262,144-support native 3D hierarchy, 64 fine charts and frozen H29 rigid frames. Its constraint is new: the same translation must apply to a parent and all of its children. It does not refit geometry, change candidate visibility or claim learned sharing across scales.

Two training-only controls fit one zero-mean translation per parent. One minimizes parent-to-parent disagreement; the other minimizes child-to-child disagreement across parent boundaries. Both use the exact quadratic optimum, with no adjustable penalty or sweep. The unchanged H29 rigid frames are the baseline. Training variance within an edge and inconsistency around graph cycles are reported separately as limits on this particular translation class.

Before any correspondence placement, freeze every positive-length fine-chart face crossing a parent boundary and select 64 original training points from each incident fine chart nearest that face, with stable source-ID ties. Each edge therefore has 128 correspondences and equal training weight. The same point is inserted independently into both incident children and both parents, excluding its own source ID. These training roles remain disjoint from the existing exposed evaluation families. Corners do not count as faces; boundary selection never uses seam outcomes.

Evaluation reuses H30's exact query placements and nearest-face choices. Report within-parent and cross-parent eligibility, mean intervals and tails, root movement, parent-child discrepancy, fine and parent seams, original boundary cohorts and distance-to-face cohorts. The source quality, density and coverage profiles remain the exact H24 raw-chart profiles because display translations are never passed to the owner-window lookup. No mixed-chart retrieval or continuous-seam guarantee is inferred.

All graph/solver, order, duplicate, reload and preservation checks must pass before evaluation. Fitting only uses training correspondences; the same 1,024 exposed query families supply conditional exploratory intervals. No confirmation, fresh draw, seed replication, neural training, new source graph or new data is introduced.

The provisional roster is one CPU qualification plus preparation, bounded GPU correspondence placement, CPU fitting and independent CPU analysis for each dataset. A fourfold calibrated placement forecast must fit its 600-second stage. Both complete pipelines must fit the original fit and numerical cutoffs, actual charges plus all pending full bounds, and actual storage plus all pending reservations and closeout. Failures remain unresolved without an unchanged retry. This study does not extend the 36-hour deadline.


Admitted full bounds: 0.344 GPU-stage hours, 2.000 CPU-core hours and 0.027 GiB. Actual storage plus all new reservations and closeout was 5.995 GiB; the additional largest-stage materialization allowance also fit. All original cutoffs remain unchanged. The first admission attempt waited for the final H33 CPU reservation to close; no numerical work ran before successful admission.
