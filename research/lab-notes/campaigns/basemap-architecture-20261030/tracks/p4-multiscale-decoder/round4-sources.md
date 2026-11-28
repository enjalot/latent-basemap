# P4 R4 primary-source ledger

Read October 30, 2026. These sources concern low-dimensional physical coordinate fields, not 768D semantic basemaps. Equations were checked in the primary papers. The allocation theorem, bitmap representation, occupancy-moment control and cost arithmetic in [our math](round4-math.md) are our derivations. No published timing or accuracy number is used as a basemap forecast.

## Instant Neural Graphics Primitives with a Multiresolution Hash Encoding

**Thomas Müller, Alex Evans, Christoph Schied and Alexander Keller. 2022. ACM Transactions on Graphics 41(4), Article 102, SIGGRAPH 2022.** [Primary paper](https://arxiv.org/html/2201.05989v2); [author-hosted published-version PDF](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf).

Checked §3 Equations2–4, §4 auxiliary inputs/implementation, and §5 tasks. Geometric resolution spacing and capped arrays bound encoding state; XOR hashing shares fine-vertex entries. Interpolation and an MLP combine levels and auxiliary inputs. Tests concern image approximation, signed distance, radiance caching and radiance fields. Our bitset-rank lookup removes collision sharing without inheriting throughput or fixing projection aliasing. Their AppendixE occupancy acceleration is not our allocation rule.

## Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes

**Towaki Takikawa, Joey Litalien, Kangxue Yin, Karsten Kreis, Charles Loop, Derek Nowrouzezahrai, Alec Jacobson, Morgan McGuire and Sanja Fidler. 2021. CVPR.** [Primary paper](https://arxiv.org/html/2101.10994v1); [author project and venue metadata](https://research.nvidia.com/labs/toronto-ai/nglod/).

Checked §3.2 Equations2–3, §3.3 Equation4 and §3.4. The method allocates an octree around known surface geometry, interpolates corner features, sums multilevel features and decodes signed distances using level-specific networks. Training supervises each level against signed distances; continuous LOD blends predicted distances. Surface-aware traversal is integral to rendering. The relevant precedent is sparse local feature allocation and summation. We have neither known surfaces nor SDF targets, and do not import its LOD blending as a persistent-chart transition guarantee. Venue/author metadata came from the project because the CVF endpoint returned403.

## Plenoxels: Radiance Fields without Neural Networks

**Sara Fridovich-Keil and Alex Yu (equal contribution), Matthew Tancik, Qinhong Chen, Benjamin Recht and Angjoo Kanazawa. 2022. CVPR.** [Primary paper](https://arxiv.org/html/2112.05131v1); [author project and final authorship order](https://alexyu.net/plenoxels/).

Checked §§3.2–3.5, especially pruning in §3.4 and Equation3. Sparse voxels store density and spherical-harmonic coefficients, with trilinear interpolation and differentiable volume rendering from calibrated images. Coarse-to-fine refinement prunes using rendering contribution or density; dilation protects neighboring interpolation support. Reconstruction and total-variation terms supervise optimization. This is evidence that sparsity criteria and interpolation boundaries need explicit treatment, not evidence that unvisited semantic addresses are safely expendable. R4 initializes absent fine residual values to zero and retains coarse/full-input paths; it does not claim fidelity-preserving pruning of an existing fitted field. The early arXiv version reverses the two equal-contribution authors relative to the final project citation.

## Source-to-decision record

| Mechanism considered | Decision for this card | Limit kept explicit |
|---|---|---|
| Fixed-budget hash grids | Do not add a hash arm; use exact allocated-slot lookup | Hash sharing and projected feature aliasing are separate effects |
| Surface-aware sparse octrees | Use occupancy only on small projected planes | No known physical support/manifold or source-neighbor locality theorem |
| Error/density pruning during a fit | Do not add a warm fit or online allocation controller | Training density can miss rare but useful corrections |
| Frozen support-selected coefficients | One conditional A/U/D allocation package | Fixed quotas, strong controls, full producer costs and limited attribution |

The existing [R3 sources](round3-sources.md) remain relevant to fixed-chart sharing and compilation but are not new evidence for R4. The [06:45 campaign context](../../evidence/context-update-0645.md) supplies the dated basemap evidence cutoff for this round; its native anchor-window results are not neural-field measurements. Earlier round files and reviews are preserved.
