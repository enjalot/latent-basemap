# P4 serving repair and full-fit readiness

Updated November 1, 08:24 EST. The repaired fresh-process check **passed for parent, J, C and R_HX**, using the original retained pilot models. Each fresh process reproduced exact saved coordinates through states1,0,1. No optimization or utility measurements were repeated.

The defect was a file-binding checker receiving descriptive strings and booleans. The repaired adapter authenticates the actual model, fit and registration file bindings and preserves the descriptive metadata. [Result](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/serving-repair-v1/result.json) · [measured receipt](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/jobs/p4-serving-repair-v1/receipt.json). This task charged11.220360 CPU seconds and12.107696 occupied GPU seconds. Historical failed attempts remain charged.

This establishes fresh-process serving correctness for32 pilot rows per map, with uncontrolled OS page cache. It does not establish full-fit quality, cold-disk performance or promotion readiness. Saved-state coordinates and point model weights remain available.

The [independent scientific production review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p4-production-registration-review-v1.md) passes the unchanged MONET recipe: two1024-update warm producers, then J/C/R_HX each161,551 residual updates, retaining80,000. Production starts from the registered initializer; the192-warm-update pilot weights are not reused as production starts. The original graph has been prepared on CPU alongside the R4 GPU work.

[Production forecast](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/p4-production-forecast.json) reserves7000 GPU-stage seconds for complete fitting, based on measured paired update windows and full-source loading, within the unchanged9000-second card ceiling including earlier work. The queued job retains exact event tapes, optimizer checkpoints, inference exports and the required online loss/gradient/actual AdamW-step observations at the initial,80,000 and161,551 windows. It runs independently of unfinished R4 scoring and P4 CPU evaluation.

The pilot's J/C saturation flags are recipe diagnostics. They do not authorize a changed initializer, cap or loss, or reject the architecture. Full fits and frozen-panel evaluation are the next distinguishing observations. P4 scoring repair remains necessary; it does not gate registered fitting under the owner steer.
