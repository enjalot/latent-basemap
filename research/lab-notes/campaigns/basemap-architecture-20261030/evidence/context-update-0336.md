# Evidence update: distinguish the two overview baselines

**Read October 30, 2026, 03:36 UTC.** This is a read-only synthesis of exposed campaign reports. It adds no numerical work and does not amend their registrations. Earlier explicitly timestamped proposal snapshots remain historical records, not errors merely because new results arrived.

## Neural overview versus native atlas overview

Two reports concern different maps and populations. Do not transfer one set of coverage/latency numbers to the other.

| System | Training/insertion contract | Reference population | 16-window source15 coverage | Mean loaded rows |
| --- | --- | --- | --- | --- |
| OpenAlex retained A4M small neural 2D overview | Frozen pointwise neural map; tree from independent alignment-fit coordinates | Clean 1,000,000 | 79.60% [78.86,80.27] | 62,515 |
| MONET retained A4M small neural 2D overview | Same neural-map/tree contract | Clean 1,000,000 | 91.16% [90.56,91.74] | 62,540 |
| OpenAlex native atlas global 2D overview | Native global chart fitted on 65,536 training support; frozen full-support insertion | Clean 262,144 | 61.55% | 18,082 |
| MONET native atlas global 2D overview | Same native-chart/insertion contract | Clean 262,144 | 73.89% | 17,174 |

The first two rows are from [H0 neural window ceilings](../../basemap-universality-capacity/batch2/hierarchy-window-report.md). The latter rows are from [H1 overview routing](../../basemap-universality-capacity/batch2/seam-report.md). The rows differ in fitting support, projection method and reference population. They are contextual baselines, not a paired neural-versus-native contrast. H1's reported warm singleton costs and 192 MiB support refer to its native insertion pipeline, not the neural forward pass.

The neural window report also measures finer partitions at clean1M:

| Space | Windows | Source15 coverage | Mean payload | With registered overlap: coverage / mean payload |
| --- | ---: | ---: | ---: | --- |
| OpenAlex | 64 | 68.90% | 15,666 | 77.68% / 28,984 |
| MONET | 64 | 86.65% | 15,699 | 91.58% / 28,982 |
| OpenAlex | 256 | 56.11% | 3,963 | 67.71% / 7,880 |
| MONET | 256 | 79.61% | 3,981 | 87.38% / 8,094 |

**Architecture implication:** a new latent router must be compared with the declared parent neural overview at matched loading/payload, not credited with outperforming the weaker contextual source tree alone. Sixteen windows may be adequate for an initial mechanism contrast, but do not establish a useful window size at a 100M population. Holding chart count, payload and training examples per chart fixed are three different experiments. A later selected architecture needs a bounded resolution/coverage contrast or an explicit unresolved limitation.

## Native 3D detail now has more MONET evidence

The [native3D detail report](../../basemap-universality-capacity/batch2/native3d-detail.md) now has paired MONET profiles. At 262,144 clean heldout references, the local-window 3D-minus-2D changes are B15 +3.024 percentage points [2.736,3.298], B250 +5.356 [4.868,5.827], B2000 +2.069 [1.711,2.430], with zero B15 down 12.207 points. The global native-root dimension control improves B15 by +4.110 points on this population. These are separate dimension contrasts, not proof that local3D beats global3D.

The same 65,536 support, windows and fuzzy graph work are retained; output dimension changes initialization shape and the realized optimizer stream. This is frozen-anchor insertion evidence, not a new neural architecture or seed replication. In this read, OpenAlex detail quality remains pending, and the overview-partition local-chart report remains pending.

Global neural native3D is already positive in both spaces at the primary clean1M panel: full-work B15 changes MONET +3.237 points and OpenAlex +2.075. Dense MONET gains coexist with low absolute fine recovery. The [live report](../../basemap-universality-capacity/batch2/report.md) remains the latest source; retain primary GPU-coordinate versus CPU-density arithmetic distinctions.
