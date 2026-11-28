# R1: label and tolerance scores at scale

**Question.** Does the gap between B15 and label agreement seen on the 255K panel hold at millions of references, and how much of the embedding's label accuracy does each map keep?

**Instrument.** 4,096 development queries, 1M, 2M and 4M clean references (prefixes of one role), and all 6,275,644 for the two wide global maps. Retention is map score over embedding score, with 95% paired intervals over query families. The embedding ceiling is the 15-neighbor label vote.

## OpenAlex: share of the embedding's 15-neighbor vote accuracy

Ceilings at 4M references: field 69.4%, subfield 55.4%, topic 47.6%. At 6.28M: 69.2%, 55.5%, 47.8%.

| Map | References | B15 | In true top 1% | Field | Subfield | Topic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UC_W2048_D3` global 3D | 1M | 6.13% | 74.9% | 91% [89, 93] | 77% [75, 80] | 64% [61, 66] |
| `UC_W2048_D3` | 4M | 2.70% | 75.3% | 89% [87, 91] | 75% [73, 78] | 61% [58, 63] |
| `UC_W2048_D3` | 6.28M | 2.02% | 75.3% | 88% [87, 90] | 74% [72, 77] | 60% [58, 63] |
| `UC_W2048_D2` global 2D | 4M | 1.31% | 65.0% | 84% [82, 86] | 66% [64, 68] | 46% [43, 48] |
| `UC_W2048_D2` | 6.28M | 0.97% | 64.9% | 85% [83, 87] | 67% [65, 69] | 46% [44, 49] |
| `UC_W1024_D3` | 4M | 2.04% | 72.4% | 87% [85, 89] | 71% [69, 73] | 51% [49, 54] |
| `UC_W1024_D2` | 4M | 0.92% | 63.0% | 83% [81, 85] | 60% [58, 63] | 41% [38, 43] |
| `DENSE_L16` 16 windows | 4M | 4.44% | 66.1% | 85% [83, 86] | 69% [66, 71] | 59% [56, 62] |
| `DENSE_L64` 64 windows | 4M | 4.91% | 70.6% | 85% [83, 86] | 70% [68, 73] | 60% [58, 63] |
| `W14_SELF_ANCHOR_U458752` best student | 4M | 1.49% | 67.5% | 86% [84, 87] | 64% [62, 67] | 46% [43, 48] |
| `BENCH_D3` (context, overlaps dev rows) | 4M | 1.21% | 62.1% | 83% [81, 85] | 59% [57, 62] | 38% [35, 40] |
| `BENCH_D2` (context, overlaps dev rows) | 4M | 0.42% | 46.1% | 79% [77, 81] | 49% [47, 52] | 23% [21, 25] |

## MONET: tolerance, and DINO maps read in CLIP space

MONET has no topic labels. CLIP retention is (mean CLIP cosine of the map's 15 nearest minus random) over (same for the DINO-truth 15).

| Map, 4M references | B15 | R0.1% | R1% | In true top 0.1% | In true top 1% | Similarity retention | CLIP retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UC_W2048_D3` | 6.46% | 84.7% | 90.9% | 76.6% | 93.8% | 74.9% | 76.5% |
| `UC_W1024_D2` | 3.44% | 82.2% | 90.9% | 64.1% | 88.9% | 67.1% | 70.7% |
| `DENSE_L16` | 8.84% | 68.7% | 72.9% | 74.3% | 89.4% | 73.3% | 74.7% |
| `W14_SELF_ANCHOR_U458752` | 3.83% | 80.8% | 90.9% | 65.0% | 86.8% | 66.5% | 71.2% |

The CLIP alignment holds. DINO-truth neighbors have CLIP cosine 0.781 at 4M references; random references 0.481, and the neighbors of a different query 0.479. If rows were misaligned the first number would match the other two. DINO store rows matched the source files byte for byte on 2,048 sampled rows.

## What changed our understanding

- The 255K finding holds at scale. Global 3D keeps about 89% of field accuracy and 60% of topic accuracy, and these barely move from 1M to 6.28M references. The 64-window layout's B15 is about 1.8 times the global 3D map's at 4M references (4.91% against 2.70%), and it keeps the same topic accuracy (60% against 61%) and less field accuracy (85% against 89%).
- Retention is much flatter across population than B15. From 1M to 6.28M references, B15 for global 3D falls threefold (6.13% to 2.02%); topic retention moves from 64% to 60%.
- A third dimension is worth 15 points of topic retention in width 2048 (61% against 46% at 4M). Width from 1024 to 2048 is worth 10 in 3D.
- On MONET the CLIP reading compresses differences in the same way. B15 varies by a factor of 2.6 across these four maps, CLIP retention by 71% to 77%.
- `EXISTING_W1024_D3__none` scored the same as `UC_W1024_D3` on these metrics, as expected for one model.

## Against the proposed G1 thresholds

- Global 3D topic retention is 61% at 4M and 60% at full population, well below the proposed 80%. The detail layer is not ruled out for label-level use.
- Field retention at full population is 88% for 3D and 85% for 2D. The 2D interval [83, 87] straddles the 85% line.
- Read together, these fall in the plan's third branch, that the topic-level gap is the target for Part B. The thresholds are proposals for the owner to confirm.

## Caveats

- Each map is one seed. R3 gives the spread.
- OpenAlex topics come from a classifier and are noisy, so the embedding ceiling is only 48%.
- Labels cover 99.6% of queries and references. 15 of 4,096 queries are unlabeled and are left out of those levels; unlabeled references are left out of votes and of the agreement denominator.
- `BENCH_*` queries overlap training rows, so those rows are context only.
- Full-population truth was computed on CPU. The same code reproduces 100% of the saved truth ids at 1M, 2M and 4M references. At 1M and 2M some tied neighbors differ in mass by up to 0.5, so saved truth is used wherever it exists.

## Checks and assets

Recall scores agree with the saved coarse measurement CSV to within 1e-8 on every shared map, tier and metric.

- Scores: `gsv:/data2/latent-basemap-research/ruler-20261109/r1/r1-scores.csv` and `r1/monet-clip-second-opinion.csv`.
- Per-query arrays: `gsv:/data2/latent-basemap-research/ruler-20261109/r1/per-query/`.
- Code: `gsv:~/code/latent-basemap/basemap/ruler/score.py`, `experiments/ruler_20261109/r1.py`, `r1_report.py`, `monet_clip.py`.
