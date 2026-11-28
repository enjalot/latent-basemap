# Source composition across the reserved training blocks

Updated 2026-10-29T13:03:21.471006+00:00. [Campaign](README.md) · [Register](register.md) · [Cohort quality](cohort-report.md) · [Plan coverage](plan-coverage.md)

This source-only survey covers the frozen prospective training union:12M OpenAlex and23M MONET records. It partitions each reserved stream at complete-family boundaries near one million rows and compares all blocks using the same64 calibration-defined regions. The larger eligible reference inventory is outside this survey. No learned-map universality conclusion follows from source-mixture similarity.

The region counts and centroid-distance distributions are exhaustive for each finite block, conditional on the existing encoder and fixed region centers. Row weighting and equal-family weighting answer different composition questions. Fixed512-row source probes are retained per block, with family-bootstrap intervals for their mean centroid distance; these intervals do not estimate map, draw or region-fit robustness.

## openalex: 12 blocks, 12,000,000 rows

| Block | Rows | Families | Row-composition TV from A1 | Equal-family TV from A1 | Mean centroid distance | Distance p90 |
|---|---:|---:|---:|---:|---:|---:|
| A-block1 | 1,000,000 | 999,860 | 0.000000 | 0.000000 | 0.89280 | 0.94371 |
| A-block2 | 1,000,000 | 999,873 | 0.004507 | 0.004496 | 0.89277 | 0.94370 |
| A-block3 | 1,000,000 | 999,880 | 0.004621 | 0.004626 | 0.89287 | 0.94371 |
| A-block4 | 1,000,000 | 999,859 | 0.004606 | 0.004602 | 0.89281 | 0.94370 |
| B-block1 | 1,000,000 | 999,877 | 0.004493 | 0.004512 | 0.89277 | 0.94369 |
| B-block2 | 1,000,000 | 999,884 | 0.004431 | 0.004434 | 0.89283 | 0.94368 |
| B-block3 | 1,000,000 | 999,863 | 0.005392 | 0.005401 | 0.89281 | 0.94363 |
| B-block4 | 1,000,000 | 999,865 | 0.004977 | 0.004973 | 0.89285 | 0.94373 |
| C-block1 | 1,000,000 | 999,867 | 0.004461 | 0.004460 | 0.89285 | 0.94370 |
| C-block2 | 1,000,000 | 999,856 | 0.004346 | 0.004342 | 0.89282 | 0.94375 |
| C-block3 | 1,000,000 | 999,868 | 0.004825 | 0.004818 | 0.89286 | 0.94371 |
| C-block4 | 1,000,000 | 999,863 | 0.004306 | 0.004305 | 0.89286 | 0.94371 |

![Source composition differences](figures/source-block-composition-openalex.svg)
[Exact report](/data2/latent-basemap-research/universality-capacity-20261028/reports/source-block-survey-openalex-v1.json) (gsv) · [All64 region counts and weighting schemes](source-block-survey-openalex.csv).4,000,000 existing A4M assignments were reused;8,000,000 additional rows were assigned. Predictor parity passed on all16,384 calibration rows. Registered bounds and measured elapsed time remain in the report and stage receipt.

## monet: 23 blocks, 23,000,000 rows

| Block | Rows | Families | Row-composition TV from A1 | Equal-family TV from A1 | Mean centroid distance | Distance p90 |
|---|---:|---:|---:|---:|---:|---:|
| A-block1 | 1,000,000 | 999,976 | 0.000000 | 0.000000 | 0.90255 | 0.99490 |
| A-block2 | 1,000,000 | 999,985 | 0.004078 | 0.004078 | 0.90291 | 0.99488 |
| A-block3 | 1,000,000 | 999,984 | 0.004343 | 0.004344 | 0.90283 | 0.99491 |
| A-block4 | 1,000,000 | 999,984 | 0.004107 | 0.004111 | 0.90268 | 0.99488 |
| A-block5 | 1,000,000 | 999,984 | 0.003629 | 0.003629 | 0.90269 | 0.99492 |
| A-block6 | 1,000,000 | 999,987 | 0.003523 | 0.003527 | 0.90242 | 0.99489 |
| A-block7 | 1,000,000 | 999,970 | 0.003852 | 0.003846 | 0.90265 | 0.99488 |
| A-block8 | 1,000,000 | 999,984 | 0.004232 | 0.004230 | 0.90262 | 0.99489 |
| B-block1 | 1,000,000 | 999,987 | 0.003628 | 0.003627 | 0.90256 | 0.99488 |
| B-block2 | 1,000,000 | 999,980 | 0.003878 | 0.003881 | 0.90250 | 0.99491 |
| B-block3 | 1,000,000 | 999,981 | 0.003901 | 0.003902 | 0.90244 | 0.99487 |
| B-block4 | 1,000,000 | 999,980 | 0.004615 | 0.004619 | 0.90272 | 0.99490 |
| C-block1 | 1,000,000 | 999,985 | 0.003695 | 0.003693 | 0.90260 | 0.99489 |
| C-block2 | 1,000,000 | 999,985 | 0.004155 | 0.004155 | 0.90267 | 0.99489 |
| C-block3 | 1,000,000 | 999,988 | 0.003624 | 0.003626 | 0.90276 | 0.99489 |
| C-block4 | 1,000,000 | 999,975 | 0.004144 | 0.004142 | 0.90286 | 0.99490 |
| D-block1 | 1,000,000 | 999,982 | 0.004016 | 0.004018 | 0.90262 | 0.99490 |
| E-block1 | 1,000,000 | 999,986 | 0.003957 | 0.003961 | 0.90272 | 0.99490 |
| F-block1 | 1,000,000 | 999,988 | 0.004344 | 0.004346 | 0.90255 | 0.99490 |
| G-block1 | 1,000,000 | 999,986 | 0.003922 | 0.003923 | 0.90241 | 0.99490 |
| H-block1 | 1,000,000 | 999,980 | 0.003891 | 0.003889 | 0.90260 | 0.99491 |
| I-block1 | 1,000,000 | 999,980 | 0.004414 | 0.004420 | 0.90284 | 0.99491 |
| J-block1 | 1,000,000 | 999,977 | 0.003626 | 0.003625 | 0.90267 | 0.99488 |

![Source composition differences](figures/source-block-composition-monet.svg)
[Exact report](/data2/latent-basemap-research/universality-capacity-20261028/reports/source-block-survey-monet-v1.json) (gsv) · [All64 region counts and weighting schemes](source-block-survey-monet.csv).4,000,000 existing A4M assignments were reused;19,000,000 additional rows were assigned. Predictor parity passed on all16,384 calibration rows. Registered bounds and measured elapsed time remain in the report and stage receipt.

**Validity:** frozen whole-family boundaries and source-only probe identities, qualified fixed-region assignment, and no heldout confirmation opening. **Mechanism:** coarse source composition, not quality equivalence. **Utility:** a basis for deciding whether coverage interventions should target an unusual block or finer variation within common regions. **Promotion:** not assessed.

Centroid distance is not nearest-support distance, local intrinsic dimension or a semantic rarity label. Small total variation at64 regions cannot rule out rare missing subregions. An outlying block is descriptive evidence and would require a separately identified targeted fit; it must not silently enter the original random-draw variance estimate.
