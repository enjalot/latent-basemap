# Resource accounting

Updated 2026-10-29T13:03:21.805392+00:00. [Campaign](README.md) · [Operations](operations.md) · [Evidence](evidence/manifest.json)

Resource **charges** and measured consumption are different. This table makes the distinction explicit. The same 864 CPU-core-hour ceiling includes conservative charges and outstanding reservations. Historical scheduler admission work was initially missing from the ledger; it is now conservatively charged, and new admissions are instrumented. No resource ceiling was raised.

| CPU item | Core hours | Basis |
|---|---:|---|
| Closed numerical-stage measured CPU | 93.850 | Raw child/controller usage in stage receipts. |
| Additional failed-stage conservative charge | 0.737 | Failed attempts use the larger of measured CPU and wall × reserved cores including controller. |
| Historical admission overhead bound | 25.756 | Conservative bound for previously unmetered scheduler startup/admission; includes lock wait and is not a measurement of CPU used. |
| Instrumented admission overhead | 1.381 | Measured scheduler startup/admission plus 0.02 CPU-second per attempt for exit/write overhead. |
| Other bookkeeping/preparation charges | 1.234 | Measured queue/report CPU and separately stated preparation/closure allowances; detailed bases remain in accounting JSON. |
| Total closed/accounted CPU charge | 122.958 | Used for the resource ceiling; combines measured usage and declared conservative allowances. |
| Closed/accounted plus outstanding CPU reservations | 122.958 | Full reservations remain for active or unreceipted interrupted jobs. Pending, never admitted numerical jobs are not spending. |

Closed numerical GPU-stage time: **30.807 hours**. Accounted plus outstanding GPU reservation: **30.807 / 34 hours**. GPU-stage charges include source loading and evaluation performed inside the GPU lease; they are not a measure of CUDA kernel time alone.

Current physical campaign allocation: **16.040 / 20 GiB**. Content-identical hardlinks count once per filesystem; verified compressed artifacts count at actual allocation. The long-lived queue can retain an older, more conservative duplicate-hardlink display, while fresh admission checks and this report use physical allocation. Free-space floors are unchanged.

Embedding/PCA corpus construction and other upstream dependencies remain inherited; unknown historical costs are not treated as zero. This batch charges its new source reads, target construction, failed attempts, fits, projection, evaluation, archival and reporting. [Immutable campaign limits](/data2/latent-basemap-research/universality-capacity-20261028/campaign.json) (gsv).

The historical admission bound is derived from retained scheduler decision logs and process-start ticks, with a conservative timing margin. See [the audit snapshot](/data2/latent-basemap-research/universality-capacity-20261028/audits/admission-overhead-history-snapshot-v1.json) (gsv) and [the accounting entry](/data2/latent-basemap-research/universality-capacity-20261028/accounting/historical-admission-overhead-v1.json) (gsv).
