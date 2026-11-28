# P4 primary-source bibliography and reading ledger

Read 2026-10-30 for independent round one. These sources motivate mechanisms; none establishes large-unseen-population basemap performance. Paper bodies and the specified equations/sections were read, rather than relying on search summaries. The proposal's tensor shapes, residual caps, proofs, and experiment budgets are our adaptations. No third-party summaries are used as scientific support.

## S1 — Parametric UMAP

**Tim Sainburg, Leland McInnes, Timothy Q. Gentner.** *Parametric UMAP Embeddings for Representation and Semisupervised Learning.* Neural Computation 33(11), 2881–2907, 2021. [Primary full text](https://arxiv.org/html/2009.12981v4); [journal article in PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8516496/); [authors' experiment repository](https://github.com/timsainb/ParametricUMAP_paper).

Read §§2.2–2.4, 4.1, 5.6. The paper directly trains a neural mapping from sampled graph relationships and contrasts this with indirectly fitting an embedding. Section 2.4 explains the minibatch advantage and the cross-batch relationships omitted by the original parametric-t-SNE batching construction. This supports direct displayed-relation supervision and a reusable pointwise API. It does not imply that our current sampler equals dense UMAP cross entropy or that adding a decoder improves fidelity. Our hidden code has an auxiliary geometric objective, while its displayed residual receives the principal geometric gradients. Reconstruction is deliberately omitted from the first experiment. The reported examples do not certify 1M→100M generalization.

## S2 — FiLM

**Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, Aaron Courville.** *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018. [Primary full text](https://arxiv.org/html/1709.07871v2); [official implementation](https://github.com/ethanjperez/film); [FiLM layer source](https://raw.githubusercontent.com/ethanjperez/film/master/vr/models/filmed_net.py).

Read §2.1 Eqs. (1)–(2), §2.2, and §4.3's conditioning/normalization ablations. FiLM uses conditional feature-wise affine transformations. Its two parameters per channel make shared conditioning much cheaper than generating a full matrix. The official layer directly computes gain×activation+bias. Our adaptation conditions on continuous scale and frozen window geometry, with bounded positive gains and leaky activations. The original visual-question-answering experiments are neither neighborhood-preservation evidence nor a continuity theorem. Section 4.3 specifically finds that restricting gains to bounded or positive ranges hurts the original task. Our bounded-gain design therefore has a documented expressivity risk, accepted initially to isolate a stable residual intervention. Conditional modulation can also learn to ignore the condition.

## S3 — HyperNetworks

**David Ha, Andrew M. Dai, Quoc V. Le.** *HyperNetworks.* ICLR 2017. [Primary PDF](https://arxiv.org/pdf/1609.09106); [arXiv record](https://arxiv.org/abs/1609.09106).

Read §3.1 Eqs. (1)–(3), §3.2, and §4.2/Table 2. The static construction factors generated kernels through compact layer embeddings; its parameter count and relaxed sharing motivate our optional conditional low-rank decoder update. Our state describes a window rather than a recurrent sequence or convolutional layer. We generate only rank-8 coefficients and FiLM vectors, not a dense network per query. A useful negative appears in Table 2: compressed Hyper Residual Networks lose CIFAR accuracy against the corresponding wider residual controls. Thus sharing can limit distinct computations; reduced state is not free accuracy. A full hypernetwork is deferred until a matched FiLM decoder shows an expressivity limitation.

## S4 — LIIF

**Yinbo Chen, Sifei Liu, Xiaolong Wang.** *Learning Continuous Image Representation With Local Implicit Image Function.* CVPR 2021, 8628–8638. [Primary paper](https://arxiv.org/pdf/2012.09161); [CVF publication](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Learning_Continuous_Image_Representation_With_Local_Implicit_Image_Function_CVPR_2021_paper.html); [official decoder source](https://raw.githubusercontent.com/yinboc/liif/main/models/liif.py).

Read §3 Eqs. (1)–(5), §4, and Table 3. LIIF jointly learns an encoder and a shared local decoder; relative coordinates and requested cell size condition output. Its local ensemble addresses discontinuities caused by switching nearest feature codes. The implementation explicitly appends relative coordinates/cell sizes and combines four predictions. Our adaptation is the joint code/shared condition-aware decoder, not its image lattice or feature lookup. A basemap lacks known low-dimensional source coordinates and aligned RGB targets. Averaging independently valid map frames can collapse them, so LIIF-style coordinate voting is not transplanted. Window placement remains a pointwise evaluation of the one named state.

## S5 — Auxiliary-coordinate parametric embeddings

**Miguel A. Carreira-Perpiñán, Max Vladymyrov.** *A Fast, Universal Algorithm to Learn Parametric Nonlinear Embeddings.* NeurIPS 2015. [Primary PDF](https://papers.nips.cc/paper/5972-a-fast-universal-algorithm-to-learn-parametric-nonlinear-embeddings.pdf); [proceedings record](https://papers.nips.cc/paper_files/paper/2015/hash/02522a2b2726fb0a03bb19f2d8d9524d-Abstract.html).

Read §2 including Theorem 2.2, §3 Eqs. (4)–(5), penalty scheduling discussion, and §4's optimization comparison. The constrained formulation makes free coordinates and a parametric mapping agree through alternating embedding and regression steps. The paper's convergence conditions include adequately solved subproblems and increasing penalty. Our optional diagnostic adds both a latent-code table and globally indexed displayed coordinates at a few scales. It differs from freezing inconsistent local teachers and regressing their average. The paper does not promise fast convergence for our sparse stochastic losses, hidden bottleneck, bounded residual, or million-row tables. Its free-embedding comparison is objective-specific, not a universal upper bound on neighborhood recall.

## S6 — Multi-scale parametric t-SNE

**Francesco Crecchi, Cyril de Bodt, Michel Verleysen, John A. Lee, Davide Bacciu.** *Perplexity-free Parametric t-SNE.* ESANN 2020. [Primary PDF](https://arxiv.org/pdf/2010.01359); [author publication page](https://pages.di.unipi.it/crecchi/publication/crecchi-2020/); [official implementation](https://github.com/FrancescoCrecchi/Multiscale-Parametric-t-SNE).

Read §§2–5. Section 2 averages affinities across a ladder of source perplexities; §3 trains a neural map on those affinities and changes the activation recipe. Section 4 reports RNX across neighborhood sizes and distinguishes fitted from inserted populations. This is a strong simpler baseline concept: several source scales can be combined into one target without a conditional decoder. It is not a continuous family of outputs indexed by scale. Our minimum deliberately keeps the source target fixed and interprets scale as a deformation allowance; semantic multiscale-target learning would be a separate intervention. The paper's activation change is another reason not to attribute gains solely to a new architecture.

## S7 — BACON

**David B. Lindell, Dave Van Veen, Jeong Joon Park, Gordon Wetzstein.** *BACON: Band-Limited Coordinate Networks for Multiscale Scene Representation.* CVPR 2022. [Primary full text](https://arxiv.org/html/2112.04645v2); [CVF publication](https://openaccess.thecvf.com/content/CVPR2022/html/Lindell_BACON_Band-Limited_Coordinate_Networks_for_Multiscale_Scene_Representation_CVPR_2022_paper.html); [official implementation](https://github.com/computational-imaging/bacon).

Read §§3.1–3.3, Eqs. (1)–(5), and limitations. Multiplicative sine filters with fixed bounded frequencies provide intermediate outputs whose frequency bounds can be calculated as sums of layer bandwidths. This is a useful example of a real architectural scale guarantee, stronger than merely appending a scalar zoom value. We do not claim that guarantee for FiLM residuals. Nor would a spectral limit in a learned 64D code automatically mean a source-geodesic frequency limit. Our progressive residual blocks borrow a coarse-to-fine computation pattern without importing BACON's theorem. A literal 32D grid or Fourier sampling scheme would also face dimensional sampling costs absent in image/3D-scene domains.

## S8 — Identity paths and activation placement

**Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun.** *Identity Mappings in Deep Residual Networks.* ECCV 2016. [Primary full text](https://arxiv.org/html/1603.05027v3); [official implementation](https://github.com/KaimingHe/resnet-1k-layers).

Read §2 Eqs. (3)–(8) and §4. The additive identity path gives direct forward/backward terms; placing nonlinearities before residual transformations avoids an activation after the addition that can block that path. Our adaptation uses an untouched parent-coordinate path, preactivation detail blocks, and a direct source-to-code linear skip. These design choices address an explicit terminal-rectifier failure mechanism but are not a proof of injectivity or nonzero Jacobians. Dimension-reducing matrices, weight cancellation, pair-loss stationary points, and tanh saturation can still collapse distinct source inputs. The current frozen parent is retained exactly, including any preexisting defect.

## S9 — The sampled objective is part of the method

**Sebastian Damrich, Fred A. Hamprecht.** *On UMAP's True Loss Function.* NeurIPS 2021. [Primary paper](https://proceedings.neurips.cc/paper/2021/file/2de5d16682c3c35007e4e92982f1a2ba-Paper.pdf); [authors' institutional copy](https://hci.iwr.uni-heidelberg.de/sites/default/files/publications/files/1675958088/damrich_21_on.pdf).

Read §5, Eq. (12), Theorem 5.1/Eq. (13), and the dataset-size discussion. The analyzed sampling schemes change attraction/repulsion weights relative to the nominal dense loss; the parametric formula includes the batch construction. This prevents us from describing an arbitrary sampled relation objective as an unbiased dense UMAP objective. Our mathematical objective is explicitly the expectation under the declared event distribution, and architectures share actual pair streams for the causal comparison. The paper's particular formula is not asserted to describe the current local trainer, which has versioned kernels, optional rank negatives, endpoint reuse, and other modifications. Those implementation identities must be audited in a future run.

## Local primary implementation inspected

- `/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py`: `ResidualBottleneckMLP`'s input/down/neck residual blocks, terminal `up` ReLU, and linear output; used to define frozen neck extraction and exact parent counts.
- `/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/core.py`: `_low_dim_qs` kernel choices; training forward/endpoint reuse, sampled BCE, optional correlation branch, and update checks. The proposal requires native kernel/graph/event bindings and does not edit this code.
- `/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/utils/losses.py`: correlation loss returns zero on zero-variance batches; this is not adopted as a collapse remedy.

Primary source access had routine limitations: PMC later returned a browser check, so the arXiv full text supplied the relevant sections. LIIF's CVF PDF returned 403, so its arXiv paper was read. BACON's PDF exceeded the web tool's size limit; the complete arXiv HTML supplied its method and limitations. No papers or model weights were downloaded to the shared data volumes, and no package was installed.
