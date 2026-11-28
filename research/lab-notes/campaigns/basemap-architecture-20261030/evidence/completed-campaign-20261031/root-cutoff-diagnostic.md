# Precision moves the boundary; cutoff weights preserve the overview jump

[Prospective design](root-cutoff-diagnostic-plan.md) · [Original finite paths](chart-boundary-paths.md) · [End-to-end kernel test](tapered-root-pipeline-plan.md) · [Synthesis](window-synthesis.md)

H46 separates two explanations for the overview jumps seen in H44. It uses exactly the same source endpoints and root support. Float64 source distances change where the finite path crosses the router. A second control holds those neighbors and distances fixed while subtracting the15th anchor’s interpolation weight before normalization.

The original exponential rule gives the final selected anchor positive weight. When that anchor is replaced, its coordinate contribution can jump. The cutoff ablation removes that contribution; it is a diagnostic change to the root function and can change ownership. It does not repair disagreement between learned chart heads.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-root-cutoff-diagnostic-v1.json). New bounds: **3.739 CPU-core hours, zero GPU-stage hours and 0.023 GiB**. [Accounting](resource-accounting.md).

| Dataset | Completed new FP64 paths | Original-kernel median root gap | Taper median gap | 15th-neighbor switches | Same first14 neighbors |
|---|---:|---:|---:|---:|---:|
| [OpenAlex](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/root-cutoff-diagnostic-v1/analysis.json) | 30/32 | 0.0501843 | 0 | 23/30 | 30/30 |
| [MONET](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/root-cutoff-diagnostic-v1/analysis.json) | 31/32 | 0.0765655 | 0 | 21/31 | 31/31 |

All32 original endpoint pairs retain their owners under float64 in each dataset. The microscopic original FP32 final brackets no longer cross after this arithmetic change. Re-locating the threshold with the same bounded procedure recovers30/31 valid paths and substantial root gaps. Thus a moved threshold is not evidence that higher precision removes the mechanism.

The cutoff ablation changes at least one owner in **every** new final bracket. No tied-distance fallback occurs in these probes. Median ablation gaps are zero at the public float32 coordinate resolution; maximum residuals are about1.2×10⁻⁷ and2.4×10⁻⁷ overview units. These finite measurements do not prove continuity.

![Precision and cutoff controls](figures/root-cutoff-diagnostic-v1.svg)

**Validity:** fixed source identities, qualified independent reductions/ties and exact interpolation controls. **Mechanism:** source precision shifts thresholds; positive cutoff weights retain finite anchor-exchange jumps. **Utility:** not established by this diagnostic. **Promotion:** not assessed.

Synthetic paths can leave the data manifold, may share endpoints and were selected for a boundary investigation. Quantiles are descriptive, not confidence intervals or natural-arrival frequencies. The end-to-end follow-up uses the production FP32 neighbor arithmetic under its own registration.
