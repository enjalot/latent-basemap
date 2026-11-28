# From a good hidden partition to a usable window

Coordinator design note, October 30, 2026. This adds an application distinction to the [comparison contract](comparison-contract.md). It proposes measurements for a future experiment; it reports no new corpus result.

A high-dimensional router can place source neighbors in the same named chart while assigning that chart's members to disconnected or overlapping regions of the 2D overview. That is a useful source partition, but it does not automatically define the window a viewer should enter when zooming at an arbitrary overview location. Conversely, a rectangular overview tree has an obvious spatial selection rule but can exclude source neighbors separated by the overview's distortion.

The research program should keep this tradeoff visible. It should not reject a useful point-selected view because it lacks continuous pan, or claim seamless spatial zoom from source coverage alone.

## Three navigation operations

| Operation | Available input | Minimum complete behavior |
| --- | --- | --- |
| Select a detail view around an existing record | Record identity/canonical input, current release, optionally the current view | A frozen rule chooses one eligible named view or exposes a bounded list. Show its actual membership, coordinates and fallback. |
| Enter a window from an overview region | Camera/rectangle and a frozen view registry; placed-record indexes may be read | A registered deterministic policy selects a named view or list without source-neighbor truth. A point router alone does not define this operation. |
| Move between named views | Source and destination view IDs, the same record when available, frozen transition state | Canonical destination coordinates remain authoritative. Unsupported correspondences and newly appearing/disappearing records have an explicit policy. A same-point nonlinear transition is not automatically a camera transform. |

The minimal A study can implement the first operation and a discrete switch for the third. If it does, label the product capability **point-selected named views**. Continuous spatial zoom or arbitrary-viewport selection remains a separate capability to establish. For a finite registered hierarchy, the second operation can use its fixed parent/child tree; a newly learned high-dimensional tree must explain how those nodes appear on the overview.

## A small stable API

The following interfaces express the dependencies; they are not a required implementation language:

```text
root(x, release) -> coordinate
memberships(x, release) -> ordered eligible view IDs, margins, flags
place(x, view_id, release) -> canonical coordinate or ineligible
window_registry(release) -> parent IDs, overview footprints, view metadata
select_region(rectangle, release) -> immutable-registry view IDs or unsupported
select_region(rectangle, release, population_revision)
    -> population-aware view IDs and the index revision used, or unsupported
switch(record, from_view, to_view, release)
    -> canonical endpoint, correspondence availability, visibility policy
```

The release fixes preprocessing, weights, the membership function, view frames and the selection policy. It does not contain a complete roster of every future record. A registry-only selector is invariant for the same rectangle/release. A population-aware selector can change when the declared placed-record index changes, without changing any canonical coordinate; return that population revision explicitly. Inputs must distinguish raw encoder vectors from already canonical/PCA-transformed vectors. A missing transition is different from a missing membership. New references can extend a view's stored records without changing its coordinate function. A policy that fits a new map for a requested rectangle has a different contract and must not be introduced through this API implicitly.

## Measure source coherence and overview accessibility separately

Source coverage C versus actual payload remains the main routing measurement. For an architecture that promises spatially accessible windows, add a bounded overview audit using the same frozen memberships:

- How many named views are required to cover a prospectively chosen overview rectangle or parent node? Report overlap and the cap on returned views.
- How much of a chart lies outside its registered overview footprint? How much unrelated overview population lies inside it? State whether footprints are rectangles, polygons or a fixed tree; do not compare different footprint complexity without charging it.
- What fraction of overview-neighbor relations cross chart boundaries, alongside the already required source-neighbor boundary fraction? These need not move together.
- How often does the declared point/region selection policy choose an empty, overloaded or poorly covered view? Compare the actual policy with a clearly labeled oracle only as a diagnostic gap.
- At a switch, what are source-neighbor turnover, overlap availability and visible membership changes? Measure user-visible displacement only under a registered common display/camera frame. Fixed same-record cohorts and actual appearance/disappearance traces answer different questions.

These can initially use existing small, exposed panels. They do not require a new dataset, a new large source graph or an interactive product build. They must not become mandatory expensive deployment work for every first mechanism screen.

Do not subtract unrelated canonical chart coordinates as a universal seam score. Keep within-view source fidelity, admissible shared-ID transition residuals, and user-visible motion separate. Transition residuals use a training-fitted frozen transform, heldout overlap IDs and declared similarity-invariant normalization, with degenerate-radius and ill-conditioned cases explicit. A top-one partition has no admissible same-point sibling overlap, so that metric is N/A. For a 2D/3D switch or unrelated frames without a common display convention, displacement is also N/A; report the discrete change and neighbor/membership turnover. N/A is neither zero error nor automatic failure.

## The compatibility pressure can be written explicitly

Let frozen overview coordinates be `p_i`, soft chart responsibilities `a_ic`, chart centers `m_c`, and a source-neighbor graph have weights `w_ij`. Two possible training terms are

```text
L_source = sum_(i,j) w_ij ||a_i - a_j||²
L_overview = sum_i sum_c a_ic ||p_i - m_c||².
```

For fixed nonnegative responsibilities with positive chart mass, the minimizing `m_c` is their weighted overview mean. This elementary result does not make a chart connected or make its bounding box selective. `L_source` favors source-coherent assignments; `L_overview` favors compact overview footprints. A distorted frozen overview can make those pressures conflict. Balance, entropy, hardening and overlap introduce further choices.

These equations are illustrative hypotheses, not a new prescribed loss. If a researcher adds such a term, compare its source-coverage/payload and overview-accessibility effects at a declared coefficient chosen without development utility. Do not silently optimize toward a visually compact partition and interpret its lost source coverage as an unavoidable limitation of high-dimensional routing.

An architecture can instead learn the overview and hierarchy together. That changes the original coordinate frame and requires its own root-quality, movement and persistence accounting. A frozen final release can still be persistent, but it is not an improvement to an unchanged inherited overview.

## Implication for the 48-hour selection

The first portfolio should contain an explicit route from richer internal geometry to better displayed windows. Prefer a candidate whose selection and frame semantics are already complete. Keep a scientifically useful hidden partition even if its first interface is point-selected, and label the remaining navigation work. A gain in a source-aware chart must not be sold as arbitrary spatial zoom until the relevant operation is tested.
