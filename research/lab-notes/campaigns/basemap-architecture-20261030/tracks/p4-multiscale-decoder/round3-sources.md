# P4 round 3 primary-source reading ledger

Checked 2026-10-30. Source claims below are separated from the proposed basemap transfer. The repository literature index was checked: K-Planes already has [canonical note 0299](../../../../markdowns/0299-k-planes.md); no duplicate canonical note is requested. The four papers below supply new third-round reading. Earlier Fourier/K-Planes/Instant-NGP assumptions remain in [R2's ledger](round2-sources.md).

## ACORN

**Julien N. P. Martel, David B. Lindell, Connor Z. Lin, Eric R. Chan, Marco Monteiro, Gordon Wetzstein. _ACORN: Adaptive Coordinate Networks for Neural Scene Representation_. ACM Transactions on Graphics / SIGGRAPH, 2021.** [Primary paper](https://arxiv.org/html/2105.02788v1), [publisher record](https://doi.org/10.1145/3450626.3459785).

Read §3.1–3.3, Equations 1–3 and 7–12, Algorithm 1. A shared coordinate encoder maps a block's position/scale to a feature grid; local coordinates interpolate that grid and use a small decoder. Grid generation is reused across queries. An integer program chooses split/stay/merge actions under an active-block budget using estimated fitting errors, with volume-weighted costs. Its demonstrations fit images and 3D occupancy. Our finite chart-basis compiler borrows grid reuse; eligibility stays frozen, and we import neither adaptive partitions nor physical coordinate/volume assumptions. The paper's speed/quality results are not basemap predictions.

## TensoRF

**Anpei Chen, Zexiang Xu, Andreas Geiger, Jingyi Yu, Hao Su. _TensoRF: Tensorial Radiance Fields_. ECCV, 2022.** [Primary paper](https://arxiv.org/html/2203.09517v1), [proceedings paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136920332.pdf).

Read §3, Equations 1–5, §4.2–4.3 (especially Equation 12), and §4.4–5. CP uses vector outer products; vector-matrix decomposition relaxes paired modes into matrices. Multilinearity permits factor interpolation instead of reconstructing voxel corners. Its axes are known XYZ plus appearance channels. Optimization also uses distinct factor/decoder learning rates, factor regularization and progressive upsampling. Our rank-four chart×flattened-table matrix constrains named-window variation; projected source axes lack spatial meaning. This card does not inherit the paper's optimization recipe or performance results.

## KiloNeRF

**Christian Reiser, Songyou Peng, Yiyi Liao, Andreas Geiger. _KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs_. ICCV, 2021.** [Primary paper](https://arxiv.org/html/2103.13744v1), [ICCV record](https://openaccess.thecvf.com/content/ICCV2021/html/Reiser_KiloNeRF_Speeding_Up_Neural_Radiance_Fields_With_Thousands_of_Tiny_ICCV_2021_paper.html), [official implementation](https://github.com/creiser/kilonerf).

Read §3.2–3.5, Equations 6–7, and §4.1. Known 3D bounding-box cells select independent small MLPs. The method trains a NeRF teacher, distills density/color queries, then fine-tunes on images; the teacher also produces an occupancy grid. Efficient grouping and specialized kernels matter: the paper explicitly reports that a naive implementation can lose the speed advantage. It evaluates bounded real/synthetic radiance scenes. This motivates our full-input dense local control and complete producer/paging bill. We use neither a teacher nor occupancy pruning, and semantic embeddings are not 3D scene coordinates.

## Local Implicit Grid Representations

**Chiyu “Max” Jiang, Avneesh Sud, Ameesh Makadia, Jingwei Huang, Matthias Nießner, Thomas Funkhouser. _Local Implicit Grid Representations for 3D Scenes_. CVPR, 2020.** [Primary paper](https://arxiv.org/html/2003.08981v1), [CVPR record](https://openaccess.thecvf.com/content_CVPR_2020/html/Jiang_Local_Implicit_Grid_Representations_for_3D_Scenes_CVPR_2020_paper.html).

Read §3.2–3.4, Equations 1–4. A part autoencoder learns a shared implicit decoder; inference optimizes local latent codes against observations. Overlapping cells blend decoded scalar values with interpolation weights, yielding C0 continuity in the common physical frame. Tests concern geometry reconstruction from shape/point observations. The shared-prior idea is relevant, but latent optimization for each new scene would be a producer/contract change. Its overlap argument cannot license averaging independently framed basemap coordinates. Our top-one charts have no sibling overlap and use no arrival-time optimization.

## Internal frozen dependencies and remaining limits

- [P1 R1 revision](../p1-latent-atlas/round1-revised.md) and [closure](../../reviews/p1-latent-atlas/round1-closure.md): fixed eligibility, local sampler, full-source coverage decomposition and conditional geometry claims. Its actual 2D parent/tree and proposed fit are not assumed available for this native3D card.
- [P4 R2 revision](round2-revised.md): exact Fourier convention, bounded address versus learned-feature ranges, complete marginal-support accounting and on-support nullspace qualifications. The new observer dimensions/costs are recalculated for R3.
- [Comparison contract](../../comparison-contract.md), [navigation contract](../../navigation-contract.md), and [R3 brief](../../round3-brief.md): fixed populations/eligibility, actual serving state and one replacement allocation inside 48 hours.

No paper above establishes that source embeddings admit low-rank chart tables, that local marginal occupancy implies joint support, or that learned feature reconstruction improves displayed neighbor recovery. Those remain falsifiable hypotheses of the proposed matched-window experiment. No performance number from these papers is used in the GPU-stage forecast.
