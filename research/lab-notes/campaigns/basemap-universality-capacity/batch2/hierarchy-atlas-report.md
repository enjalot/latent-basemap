# Can frozen local charts map unseen points?

The registered comparison uses 65,536 training points in each of OpenAlex and MONET. A training-only source hierarchy has 16 leaves. One global native 2D layout and 16 local layouts are fitted and then frozen. Heldout reference populations of 65,536 and 262,144 are inserted independently; all 4,096 exposed development queries stay out of fitting. The first 512 training points also receive a separate fitted-layout diagnostic.

These are reusable chart maps with a fixed overview. Placement currently uses exhaustive source-anchor lookup and weighted interpolation. A chart returns the same new-point position regardless of which other new points arrive. Known training IDs retain their saved coordinates; the insertion routine is used only for family-disjoint unseen points. This contract differs from a feed-forward global network.

| Control | What changes | What it identifies |
|---|---|---|
| Root, all references | Global coordinates and all eligible references | Whole-map baseline with the same training support |
| Root, selected window | Candidate membership only | Effect of filtering at unchanged coordinates |
| Root, local anchors | Same window; insertion anchors restricted to that leaf | Effect of the insertion rule |
| Local chart, selected window | Same candidate membership, anchor IDs and interpolation; trained coordinates change | Local geometry relative to the restricted-root control |
| Inherited neural context | Existing 4M-trained network, identical evaluation population | Descriptive context; training information and cost differ |

Global and local graph targets and negative populations differ as part of the atlas construction. This is not an isolated network-capacity test. Coordinate agreement alone cannot establish useful detail. Every retrieval denominator remains the full source15 neighborhood, including neighbors outside the window.

[Frozen numerical registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-atlas-v1.json) · [Full stage forecasts](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-atlas-job-forecast-v1.json) · [Execution qualification repair](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-atlas-execution-v2.json)

The full job bounds total 1.411 GPU-stage hours and 23.111 CPU-core hours. They are reservations for the initial investigation, not measured spending. All actual charges, including failed qualifications, remain in the shared batch ledger. No new embedding copy is stored. Serving requires the canonical support vectors in RAM in addition to the router and coordinates; reconstruction and lookup costs are explicitly measured.

The added fixed-target comparison ranks the original 65,536-reference source neighbors among 262,144 candidates without changing coordinates. At fixed candidate budgets, this isolates added competition; current-target scoring separately measures changes in the source neighborhood. Fractional candidate budgets also grow with population.

## Current evidence

- openalex: source/family audit and frozen router complete; leaf sizes 4,096–4,096. No quality claim follows from partition completion.
- openalex: [global training-only layout complete](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/global-fit.json); quality and unseen insertion are separate results.
- openalex: [local training-only layout complete](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/local-fit.json); quality and unseen insertion are separate results.
- openalex: [frozen insertion, transition movement and prototype costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/projection.json); source search, transfers and interpolation remain separately timed.

openalex, fitted, window_filter: B15 change +1.003 percentage points [+0.326, +1.758]; B250 -10.990 [-13.047, -8.997]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/fitted-contrasts.json).

openalex, fitted, local_system: B15 change +6.042 percentage points [+4.974, +7.122]; B250 +5.677 [+4.583, +6.745]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/fitted-contrasts.json).

openalex, 65536, window_filter: B15 change +0.874 percentage points [+0.692, +1.058]; B250 +1.647 [+1.084, +2.194]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/65536-contrasts.json).

openalex, 65536, local_system: B15 change +0.859 percentage points [+0.612, +1.100]; B250 +4.580 [+4.069, +5.083]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/65536-contrasts.json).

openalex, 65536, insertion_rule: B15 change -0.005 percentage points [-0.181, +0.161]; B250 +0.444 [+0.151, +0.733]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/65536-contrasts.json).

openalex, 65536, local_geometry: B15 change +0.864 percentage points [+0.648, +1.076]; B250 +4.136 [+3.641, +4.622]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/65536-contrasts.json).

openalex, 262144, window_filter: B15 change +0.545 percentage points [+0.413, +0.662]; B250 +2.253 [+1.842, +2.671]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-contrasts.json).

openalex, 262144, local_system: B15 change +0.317 percentage points [+0.138, +0.505]; B250 +3.730 [+3.231, +4.219]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-contrasts.json).

openalex, 262144, insertion_rule: B15 change -0.101 percentage points [-0.246, +0.047]; B250 +0.008 [-0.309, +0.299]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-contrasts.json).

openalex, 262144, local_geometry: B15 change +0.418 percentage points [+0.254, +0.578]; B250 +3.722 [+3.301, +4.173]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-contrasts.json).

openalex, 262144-fixed65536, root_all-competition-fixed-targets: B15 change -2.622 percentage points [-2.832, -2.415]; B250 -12.091 [-12.544, -11.647]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, root_all-target-change-at262144: B15 change +0.687 percentage points [+0.553, +0.824]; B250 +2.905 [+2.606, +3.201]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, root_window-competition-fixed-targets: B15 change -3.075 percentage points [-3.286, -2.871]; B250 -11.982 [-12.393, -11.585]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, root_window-target-change-at262144: B15 change +0.811 percentage points [+0.664, +0.947]; B250 +3.402 [+3.079, +3.705]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, root_local_anchors-competition-fixed-targets: B15 change -3.218 percentage points [-3.413, -3.026]; B250 -12.095 [-12.485, -11.706]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, root_local_anchors-target-change-at262144: B15 change +0.858 percentage points [+0.706, +0.999]; B250 +3.078 [+2.765, +3.376]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, local_window-competition-fixed-targets: B15 change -3.774 percentage points [-3.994, -3.548]; B250 -13.547 [-13.942, -13.149]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, local_window-target-change-at262144: B15 change +0.968 percentage points [+0.819, +1.115]; B250 +4.116 [+3.768, +4.466]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, neural_context-competition-fixed-targets: B15 change -9.012 percentage points [-9.333, -8.701]; B250 -19.587 [-20.080, -19.093]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).

openalex, 262144-fixed65536, neural_context-target-change-at262144: B15 change +2.619 percentage points [+2.396, +2.853]; B250 +10.503 [+10.013, +10.973]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-contrasts.json).
- monet: source/family audit and frozen router complete; leaf sizes 4,095–4,097. No quality claim follows from partition completion.
- monet: [global training-only layout complete](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/global-fit.json); quality and unseen insertion are separate results.
- monet: [local training-only layout complete](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/local-fit.json); quality and unseen insertion are separate results.
- monet: [frozen insertion, transition movement and prototype costs](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/projection.json); source search, transfers and interpolation remain separately timed.

monet, fitted, window_filter: B15 change -8.542 percentage points [-10.391, -6.705]; B250 -35.898 [-38.803, -33.047]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/fitted-contrasts.json).

monet, fitted, local_system: B15 change +3.555 percentage points [+2.487, +4.609]; B250 +2.344 [+1.341, +3.320]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/fitted-contrasts.json).

monet, 65536, window_filter: B15 change -4.224 percentage points [-4.775, -3.683]; B250 -13.799 [-14.844, -12.790]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/65536-contrasts.json).

monet, 65536, local_system: B15 change +0.190 percentage points [-0.233, +0.604]; B250 +2.158 [+1.662, +2.695]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/65536-contrasts.json).

monet, 65536, insertion_rule: B15 change -1.191 percentage points [-1.483, -0.910]; B250 +0.015 [-0.236, +0.265]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/65536-contrasts.json).

monet, 65536, local_geometry: B15 change +1.382 percentage points [+1.022, +1.751]; B250 +2.144 [+1.667, +2.663]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/65536-contrasts.json).

monet, 262144, window_filter: B15 change -1.095 percentage points [-1.470, -0.726]; B250 -9.618 [-10.571, -8.643]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-contrasts.json).

monet, 262144, local_system: B15 change -1.273 percentage points [-1.662, -0.902]; B250 +1.595 [+1.014, +2.183]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-contrasts.json).

monet, 262144, insertion_rule: B15 change -2.191 percentage points [-2.523, -1.881]; B250 -1.071 [-1.406, -0.732]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-contrasts.json).

monet, 262144, local_geometry: B15 change +0.918 percentage points [+0.604, +1.231]; B250 +2.666 [+2.150, +3.231]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-contrasts.json).

monet, 262144-fixed65536, root_all-competition-fixed-targets: B15 change -13.437 percentage points [-14.009, -12.884]; B250 -13.245 [-13.820, -12.684]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, root_all-target-change-at262144: B15 change +5.680 percentage points [+5.319, +6.066]; B250 +5.765 [+5.366, +6.170]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, root_window-competition-fixed-targets: B15 change -9.191 percentage points [-9.590, -8.789]; B250 -9.373 [-9.828, -8.932]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, root_window-target-change-at262144: B15 change +4.562 percentage points [+4.227, +4.901]; B250 +6.074 [+5.653, +6.502]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, root_local_anchors-competition-fixed-targets: B15 change -9.246 percentage points [-9.653, -8.830]; B250 -9.979 [-10.438, -9.525]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, root_local_anchors-target-change-at262144: B15 change +3.618 percentage points [+3.338, +3.923]; B250 +5.594 [+5.182, +6.009]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, local_window-competition-fixed-targets: B15 change -10.007 percentage points [-10.433, -9.591]; B250 -9.668 [-10.122, -9.246]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, local_window-target-change-at262144: B15 change +3.914 percentage points [+3.610, +4.214]; B250 +5.806 [+5.368, +6.223]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, neural_context-competition-fixed-targets: B15 change -23.315 percentage points [-23.934, -22.747]; B250 -14.795 [-15.342, -14.235]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

monet, 262144-fixed65536, neural_context-target-change-at262144: B15 change +9.162 percentage points [+8.680, +9.598]; B250 +10.008 [+9.557, +10.472]. [All paired outcomes and unchanged margins](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-contrasts.json).

## Full-population quality and window coverage

| Space / population | Method | B15 | B250 | B2000 | Coverage | Zero B15 |
|---|---|---:|---:|---:|---:|---:|
| openalex / fitted | root_all | 8.84% | 45.16% | 74.23% | 100.00% | 46.29% |
| openalex / fitted | root_window | 9.84% | 34.17% | 48.46% | 53.85% | 39.45% |
| openalex / fitted | local_window | 15.89% | 39.84% | 48.95% | 53.85% | 19.73% |
| openalex / 65536 | root_all | 3.75% | 22.06% | 54.19% | 100.00% | 74.41% |
| openalex / 65536 | root_window | 4.62% | 23.70% | 47.58% | 52.96% | 66.43% |
| openalex / 65536 | root_local_anchors | 4.62% | 24.15% | 48.02% | 52.96% | 65.33% |
| openalex / 65536 | local_window | 5.48% | 28.28% | 49.18% | 52.96% | 62.50% |
| openalex / 65536 | neural_context | 12.65% | 51.63% | 70.19% | 100.00% | 31.15% |
| openalex / 262144 | root_all | 1.81% | 12.87% | 36.11% | 100.00% | 85.33% |
| openalex / 262144 | root_window | 2.36% | 15.12% | 36.39% | 55.86% | 79.88% |
| openalex / 262144 | root_local_anchors | 2.26% | 15.13% | 36.77% | 55.86% | 80.32% |
| openalex / 262144 | local_window | 2.68% | 18.85% | 40.84% | 55.86% | 77.78% |
| openalex / 262144 | neural_context | 6.26% | 42.55% | 66.50% | 100.00% | 53.05% |
| openalex / 262144-fixed65536 | root_all | 1.13% | 9.96% | 30.98% | 100.00% | 88.33% |
| openalex / 262144-fixed65536 | root_window | 1.55% | 11.72% | 31.50% | 52.96% | 83.72% |
| openalex / 262144-fixed65536 | root_local_anchors | 1.40% | 12.05% | 31.93% | 52.96% | 85.23% |
| openalex / 262144-fixed65536 | local_window | 1.71% | 14.74% | 35.75% | 52.96% | 82.57% |
| openalex / 262144-fixed65536 | neural_context | 3.64% | 32.04% | 58.32% | 100.00% | 64.40% |
| monet / fitted | root_all | 29.57% | 79.22% | 85.52% | 100.00% | 11.52% |
| monet / fitted | root_window | 21.03% | 43.32% | 48.57% | 51.38% | 16.99% |
| monet / fitted | local_window | 24.58% | 45.66% | 49.01% | 51.38% | 10.94% |
| monet / 65536 | root_all | 19.54% | 50.63% | 68.69% | 100.00% | 44.31% |
| monet / 65536 | root_window | 15.32% | 36.83% | 47.45% | 49.96% | 39.40% |
| monet / 65536 | root_local_anchors | 14.13% | 36.85% | 47.76% | 49.96% | 45.53% |
| monet / 65536 | local_window | 15.51% | 38.99% | 48.26% | 49.96% | 40.26% |
| monet / 65536 | neural_context | 33.38% | 79.96% | 87.47% | 100.00% | 10.52% |
| monet / 262144 | root_all | 11.79% | 43.15% | 62.13% | 100.00% | 51.71% |
| monet / 262144 | root_window | 10.69% | 33.53% | 46.33% | 54.32% | 49.17% |
| monet / 262144 | root_local_anchors | 8.50% | 32.46% | 46.46% | 54.32% | 55.40% |
| monet / 262144 | local_window | 9.42% | 35.13% | 48.38% | 54.32% | 51.59% |
| monet / 262144 | neural_context | 19.23% | 75.17% | 87.58% | 100.00% | 23.02% |
| monet / 262144-fixed65536 | root_all | 6.11% | 37.38% | 56.87% | 100.00% | 58.91% |
| monet / 262144-fixed65536 | root_window | 6.13% | 27.46% | 40.65% | 49.96% | 56.54% |
| monet / 262144-fixed65536 | root_local_anchors | 4.88% | 26.87% | 40.93% | 49.96% | 63.28% |
| monet / 262144-fixed65536 | local_window | 5.50% | 29.32% | 42.89% | 49.96% | 58.84% |
| monet / 262144-fixed65536 | neural_context | 10.07% | 65.17% | 83.06% | 100.00% | 33.74% |

[Six-budget summary CSV](atlas-profiles.csv). Each linked numerical profile retains all conditional intervals, query tails, unreachable inverse targets, source excess, boundary/source-window cohorts and per-chart density.

## Validity and limits

The native-layout fixture replays exactly and verifies that the supplied graph was used. A restricted-scoring fixture exposed a limitation of the legacy dense diagnostic oracle: it leaves map-top15 diagnostics empty when a window contains zero true neighbors. Production tree scores were independently checked against a complete exact eligible-neighbor sort for those cases. Recall, ranks, ties and the full-source loss decomposition agree. The GPU adapter canonicalizes reversed NumPy views before transferring them to Torch. The original failed attempts remain recorded; no experimental threshold or production scoring definition was changed.

The older GPU qualification ran once from an already submitted queue entry after its queue file was retired; its predicted array-stride failure is charged. The successor controller checks retirement again at worker launch. Both native fitting and other research branches continue independently.

Fitted-support and heldout-reference diagnostics have different populations. Their difference does not isolate generalization error. Local coordinates are meaningful within a named chart; concatenating unrelated chart frames does not define global distances or global RNX. Training-support alignment supplies a separate transition measure, including possible reflections. All outcomes are exploratory; confirmation remains sealed.

[Hierarchy plan](hierarchy-plan.md) · [Window coverage study](hierarchy-window-report.md) · [Resource ledger](resource-accounting.md)
