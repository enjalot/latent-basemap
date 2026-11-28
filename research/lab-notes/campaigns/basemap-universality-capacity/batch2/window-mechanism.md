# What changes when a window becomes finer?

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-window-mechanism-v1.json) · [Question synthesis](window-synthesis.md) · [Exclusion diagnosis](finer-exclusion.md) · [Accounting](resource-accounting.md)

H26 separates the effects of visibility, insertion anchors and fitted geometry. Both datasets use one million clean unseen references, native 3D charts, the same 262k support and fixed 2D overview. Existing coarse and fine endpoints are reused; only the two intermediate controls are new.

| Cell | Fitted coordinates | Insertion anchors | Visible window |
|---|---|---|---|
| A: coarse | Existing 16-window fit | Parent 16-window support | Parent window |
| B: visibility only | Exact A coordinates | Exact A placement | Nested 64-window leaf |
| C: anchor restriction | Existing 16-window fit | Nested 64-window support | Nested leaf |
| D: fine | Existing 64-window fit | Same anchors as C | Same leaf |

A→B isolates the effect of excluding competitors and source targets while keeping coordinates exact. B→C isolates anchor restriction in the same fitted geometry. C→D changes the fitted geometry with anchors, placement rule and visibility held fixed. That last intervention includes the original fitting graph and negative population; it is not a pure parameter-capacity change. These are effects along one fixed sequence, not a complete factorial.

Exactly the same 1,024 exposed families and original float32 source targets are used. Each new profile has an independent full-reference rank oracle across all 64 owners. Retained-target ranks cannot worsen under visibility alone. Per-target fractional-tie credits separate gains, losses and exclusion penalties; the three steps must sum to the endpoint change for every query.

New full bounds: 0.567 GPU-stage hours, 5.433 CPU-core hours, 0.069 GiB. No new fit, graph, dataset, embedding, scientific replication or confirmation is introduced. The new construction uses inherited reference roots and owners, so its timing is not whole-request serving latency.

## OpenAlex

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [A: coarse](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [B: visibility](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-mechanism-v1/1000000-visibility.json) | 6.823 | 26.914 | 39.310 | 53.027 | 44.434 |
| [C: restricted anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-mechanism-v1/1000000-restricted_anchors.json) | 6.198 | 26.836 | 39.368 | 56.055 | 44.434 |
| [D: fine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/finer-support-v1/1000000-dense.json) | 7.129 | 28.001 | 39.473 | 50.195 | 44.434 |

Linked profiles retain absolute uncertainty, all six budgets, tails, inverse budgets, source excess, coordinate density/collisions, candidate counts and the original boundary cohorts.

| Change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| visibility_only | -0.202 [-0.560, +0.156] | -5.488 [-6.426, -4.557] | -12.331 [-13.503, -11.113] |
| anchor_restriction | -0.625 [-0.983, -0.254] | -0.078 [-0.482, +0.384] | +0.059 [-0.260, +0.404] |
| fitted_geometry | +0.931 [+0.501, +1.361] | +1.165 [+0.632, +1.719] | +0.104 [-0.345, +0.566] |
| local_construction | +0.306 [-0.195, +0.781] | +1.087 [+0.482, +1.725] | +0.163 [-0.339, +0.697] |
| total_partition | +0.104 [-0.430, +0.651] | -4.401 [-5.501, -3.229] | -12.168 [-13.470, -10.801] |

Scientific status **complete**. [Complete paired profiles, exact gain/loss accounting and unchanged utility guards](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-mechanism-v1/contrasts.json).

Restricted-anchor construction: 108.2s worker elapsed, including 35.2s source loading and 22.4s placement. [Invariance and component costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/window-mechanism-v1/projection.json).

## MONET

| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [A: coarse](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [B: visibility](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-mechanism-v1/1000000-visibility.json) | 14.492 | 51.543 | 62.708 | 27.148 | 64.382 |
| [C: restricted anchors](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-mechanism-v1/1000000-restricted_anchors.json) | 13.900 | 51.204 | 62.546 | 30.078 | 64.382 |
| [D: fine](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/finer-support-v1/1000000-dense.json) | 14.668 | 52.689 | 62.585 | 27.637 | 64.382 |

Linked profiles retain absolute uncertainty, all six budgets, tails, inverse budgets, source excess, coordinate density/collisions, candidate counts and the original boundary cohorts.

| Change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| visibility_only | -0.273 [-0.645, +0.078] | -5.892 [-6.862, -4.941] | -8.607 [-9.694, -7.545] |
| anchor_restriction | -0.592 [-0.964, -0.221] | -0.339 [-0.664, -0.026] | -0.163 [-0.332, +0.000] |
| fitted_geometry | +0.768 [+0.221, +1.328] | +1.484 [+0.957, +2.038] | +0.039 [-0.345, +0.475] |
| local_construction | +0.176 [-0.404, +0.788] | +1.146 [+0.560, +1.738] | -0.124 [-0.508, +0.293] |
| total_partition | -0.098 [-0.788, +0.625] | -4.746 [-5.879, -3.633] | -8.730 [-9.922, -7.539] |

Scientific status **complete**. [Complete paired profiles, exact gain/loss accounting and unchanged utility guards](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-mechanism-v1/contrasts.json).

Restricted-anchor construction: 255.9s worker elapsed, including 158.3s source loading and 21.2s placement. [Invariance and component costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/window-mechanism-v1/projection.json).

Validity, mechanism, utility and promotion are separate. This is a one-million mechanism study. H27 independently tests full-population scaling. Existing [H24 seam and insertion profiles](finer-support.md) provide context; this experiment adds no continuity or production-latency claim.
