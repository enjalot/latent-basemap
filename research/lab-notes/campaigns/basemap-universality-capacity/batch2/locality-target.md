# Does the native training neighborhood limit useful detail?

[Design](locality-target-plan.md) · [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-locality-target-v1.json) · [Support controls](local-support.md) · [Synthesis](window-synthesis.md)

H33 holds the 262,144 support points, 16 windows, native 3D optimizer, initialization, overview, arrival rule and evaluation roles fixed. It compares the inherited 15-neighbor target with a 64-neighbor target and a bounded radius target. The radius is each training point’s 15th-neighbor distance in the old 65,536-point support; its new degree is bounded between 15 and 64.

All source neighborhoods, radii and degrees are constructed and hashed before fitting. The radius target uses the standard fuzzy membership calculation within each degree group. This changes both the neighborhood target and optimization work; it is not an equal-work or pure-capacity comparison. It is a native-chart pilot for the original locality question, not completion of the planned neural variable-radius controls.

Full new bounds: 2.100 GPU-stage hours, 11.033 CPU-core hours and 0.038 GiB. [Measured accounting](resource-accounting.md).

Only the new native charts, query/frame arrays and detailed profiles are retained. Complete graphs and reference coordinates are constructed in RAM, with identities and numerical witnesses recorded. The entire GPU lease includes dependent fitting and scoring time. No new whole-request latency claim is made.

**Implementation qualification: passed.** Uniform-degree controls must reproduce the pinned standard graph, initial coordinates and native optimizer output exactly. The variable-degree graph has an independent weight oracle. [Qualification](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/hierarchy-locality-target-qualification-v1.json).

![Separate unseen and fitted training target effects](figures/locality-fit-insertion-v2.svg)

## OpenAlex

**Radius intervention:** mean directed degree 54.36; 37.89% of points reach the 64-neighbor cap and 0.00% reach the 15-neighbor floor. A capped target need not preserve the entire old source radius. [All 16 degree distributions, source-radius ratios and exact graph witnesses](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/targets.json).

Native fits completed in 100.64 seconds, following 5.23 seconds of measured neighborhood construction. These are components of the charged stage, not its total cost. All original native initializations match exactly. [Graphs, fuzzy weights, connectivity and fit identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/fit.json).

### One million

| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Fixed 15](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [Fixed 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/1000000-fixed64.json) | 6.647 | 31.790 | 51.745 | 53.711 | 65.866 |
| [Bounded radius](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/1000000-radius64.json) | 6.426 | 32.103 | 51.699 | 54.883 | 65.866 |

Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.

### Four million

| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Fixed 15](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-d3_dense.json) | 3.574 | 22.988 | 45.312 | 67.285 | 68.685 |
| [Fixed 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/4000000-fixed64.json) | 3.262 | 21.686 | 44.889 | 70.605 | 68.685 |
| [Bounded radius](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/4000000-radius64.json) | 3.288 | 22.129 | 45.059 | 68.457 | 68.685 |

Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.

### Four million, fixed old one-million targets

| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Fixed 15](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/4000000-fixed1000000-d3_dense.json) | 2.383 | 17.878 | 39.902 | 75.000 | 65.866 |
| [Fixed 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/4000000-fixed1000000-fixed64.json) | 2.122 | 17.096 | 39.408 | 77.930 | 65.866 |
| [Bounded radius](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/4000000-fixed1000000-radius64.json) | 2.025 | 17.240 | 39.707 | 79.492 | 65.866 |

Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.

| Population / change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| 1000000 / fixed64_minus_fixed15 | -0.378 [-0.742, -0.013] | -0.612 [-1.198, -0.071] | +0.104 [-0.417, +0.599] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / radius64_minus_fixed15 | -0.599 [-1.016, -0.189] | -0.299 [-0.859, +0.286] | +0.059 [-0.449, +0.527] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / radius64_minus_fixed64 | -0.221 [-0.573, +0.111] | +0.312 [-0.137, +0.775] | -0.046 [-0.443, +0.345] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / fixed64_minus_fixed15 | -0.313 [-0.645, +0.013] | -1.302 [-1.934, -0.710] | -0.423 [-0.957, +0.098] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / radius64_minus_fixed15 | -0.286 [-0.605, +0.013] | -0.859 [-1.510, -0.202] | -0.254 [-0.853, +0.332] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / radius64_minus_fixed64 | +0.026 [-0.248, +0.293] | +0.443 [-0.039, +0.911] | +0.169 [-0.287, +0.664] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: passed |
| 4000000-fixed1000000 / fixed64_minus_fixed15 | -0.260 [-0.527, +0.013] | -0.781 [-1.283, -0.247] | -0.495 [-1.022, +0.033] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / radius64_minus_fixed15 | -0.358 [-0.625, -0.104] | -0.638 [-1.230, -0.085] | -0.195 [-0.729, +0.345] | B2000_guard: not passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / radius64_minus_fixed64 | -0.098 [-0.352, +0.156] | +0.143 [-0.254, +0.573] | +0.299 [-0.130, +0.742] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |

[All paired contrasts, fixed-target competition and target replacement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/contrasts.json). Scientific status **complete**. Intervals condition on these fixed maps and 1,024 exposed families; they do not include fit variation or simultaneous inference.

| Training target | Overview discrepancy | Sibling discrepancy | Movement from fixed 15 | Reflected chart frames |
|---|---|---|---|---|
| fixed64 | 0.2332 | 0.5688 | 0.0792 | 8 |
| radius64 | 0.2378 | 0.5561 | 0.0753 | 7 |

[Movement intervals, tails and frame scales](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/movement.json). All frames use the same old training correspondences and overview RMS. These are sampled same-point disagreements and version changes, not continuous seams or arrival drift.

**Bounded execution: complete.** None [Attempt receipt](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/locality-target-v1/run-attempt.json).

## MONET

**Radius intervention:** mean directed degree 54.61; 35.92% of points reach the 64-neighbor cap and 0.01% reach the 15-neighbor floor. A capped target need not preserve the entire old source radius. [All 16 degree distributions, source-radius ratios and exact graph witnesses](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/targets.json).

Native fits completed in 95.56 seconds, following 4.36 seconds of measured neighborhood construction. These are components of the charged stage, not its total cost. All original native initializations match exactly. [Graphs, fuzzy weights, connectivity and fit identities](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/fit.json).

### One million

| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Fixed 15](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [Fixed 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/1000000-fixed64.json) | 14.368 | 57.383 | 71.934 | 28.613 | 75.124 |
| [Bounded radius](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/1000000-radius64.json) | 14.284 | 57.246 | 71.934 | 28.711 | 75.124 |

Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.

### Four million

| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Fixed 15](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-d3_dense.json) | 8.014 | 43.145 | 67.988 | 45.996 | 77.461 |
| [Fixed 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/4000000-fixed64.json) | 8.047 | 42.194 | 68.424 | 46.875 | 77.461 |
| [Bounded radius](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/4000000-radius64.json) | 7.630 | 41.647 | 68.509 | 48.633 | 77.461 |

Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.

### Four million, fixed old one-million targets

| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Fixed 15](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/4000000-fixed1000000-d3_dense.json) | 4.837 | 36.126 | 64.492 | 55.371 | 75.124 |
| [Fixed 64](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/4000000-fixed1000000-fixed64.json) | 4.688 | 35.052 | 64.883 | 57.617 | 75.124 |
| [Bounded radius](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/4000000-fixed1000000-radius64.json) | 4.635 | 35.547 | 64.863 | 56.934 | 75.124 |

Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.

| Population / change | B15, pp [95% CI] | B250 | B2000 | Registered guards |
|---|---|---|---|---|
| 1000000 / fixed64_minus_fixed15 | -0.397 [-0.951, +0.182] | -0.052 [-0.612, +0.501] | +0.618 [+0.176, +1.081] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / radius64_minus_fixed15 | -0.482 [-1.042, +0.098] | -0.189 [-0.729, +0.352] | +0.618 [+0.175, +1.113] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 1000000 / radius64_minus_fixed64 | -0.085 [-0.651, +0.449] | -0.137 [-0.586, +0.306] | +0.000 [-0.299, +0.280] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / fixed64_minus_fixed15 | +0.033 [-0.449, +0.554] | -0.951 [-1.764, -0.156] | +0.436 [-0.117, +1.029] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / radius64_minus_fixed15 | -0.384 [-0.873, +0.130] | -1.497 [-2.331, -0.722] | +0.521 [-0.072, +1.152] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000 / radius64_minus_fixed64 | -0.417 [-0.931, +0.059] | -0.547 [-1.302, +0.189] | +0.085 [-0.280, +0.469] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / fixed64_minus_fixed15 | -0.150 [-0.534, +0.241] | -1.074 [-1.842, -0.358] | +0.391 [-0.150, +0.964] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / radius64_minus_fixed15 | -0.202 [-0.579, +0.195] | -0.579 [-1.354, +0.182] | +0.371 [-0.137, +0.925] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |
| 4000000-fixed1000000 / radius64_minus_fixed64 | -0.052 [-0.423, +0.306] | +0.495 [-0.189, +1.191] | -0.020 [-0.397, +0.358] | B2000_guard: passed, useful_B15: not passed, zero_B15_guard: not passed |

[All paired contrasts, fixed-target competition and target replacement](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/contrasts.json). Scientific status **complete**. Intervals condition on these fixed maps and 1,024 exposed families; they do not include fit variation or simultaneous inference.

| Training target | Overview discrepancy | Sibling discrepancy | Movement from fixed 15 | Reflected chart frames |
|---|---|---|---|---|
| fixed64 | 0.2911 | 0.6601 | 0.0667 | 7 |
| radius64 | 0.2921 | 0.6593 | 0.0570 | 10 |

[Movement intervals, tails and frame scales](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/movement.json). All frames use the same old training correspondences and overview RMS. These are sampled same-point disagreements and version changes, not continuous seams or arrival drift.

**Bounded execution: complete.** None [Attempt receipt](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/locality-target-v1/run-attempt.json).

Validity, mechanism, utility and promotion remain separate. No promotion or confirmation is assessed. A failed utility guard applies to the tested recipe; a resource limit leaves the comparison unresolved.
