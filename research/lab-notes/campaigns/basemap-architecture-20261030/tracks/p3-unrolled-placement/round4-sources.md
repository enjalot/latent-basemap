# P3 round four primary-source ledger

2026-10-30. Read the complete R4 brief, selection/admission/precision/learning-record contracts, frozen 06:45 context and own prior rounds. The main research index and campaign literature map were searched before this reading. No new canonical KB note or shared index was edited, and no other developing R4 draft was read. Source results below are distinct from our own rank, support and function-class derivations.

## Model Compression

**Cristian Bucila, Rich Caruana and Alexandru Niculescu-Mizil (2006). “Model Compression.” Proceedings of the 12th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 535–541.** [Author-hosted primary PDF](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf). DOI: 10.1145/1150402.1150464; publisher fetch returned 403, so the paper itself was read from the author's site.

Read §2, §2.1–2.3/Algorithm 1, §3.1–3.2 and Tables 2–4. Ensembles label extra inputs, then compact networks imitate their outputs. MUNGE uses neighboring training cases to generate local feature perturbations; independent feature sampling loses conditional structure. The experiments use 4,000 original training cases, a 1,000-case validation set and synthetic transfer sets reaching 400,000 cases. Compression is strong on several binary tasks, while ADULT remains a reported failure with architecture and pseudo-data explanations unresolved.

**Transfer:** the full expensive producer can be absent from inference. **Limit:** transfer-data production/distribution and model selection are part of the method. Our fixed one-million-row support and direct native-objective control differ from this setup. We do not generate new embedding neighbors or assume arbitrary pseudo embeddings approximate the source manifold. The reported compression factors are not forecasts for a 768D neural projector.

## Does Knowledge Distillation Really Work?

**Samuel Stanton, Pavel Izmailov, Polina Kirichenko, Alexander A. Alemi and Andrew Gordon Wilson (2021). “Does Knowledge Distillation Really Work?” Advances in Neural Information Processing Systems 34.** [Official paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/376c6b9ff3bedbbea56751a84fffc10c-Paper.pdf).

Read §3.1–3.2, §4.1–4.4, §5.1–5.2 and §6.1–6.2, including Figures 1–6 and Table 1. The authors separately measure prediction fidelity and task generalization. Their main classification experiments use teacher supervision alone, avoiding true-label confounding. Extra transfer inputs, data recycling and optimizer changes affect the two quantities differently. In a LayerNorm ResNet-20 self-distillation experiment, the teacher weights provide a known exact solution; even 5,000 SGD epochs give only 83.3% training agreement, while initialization sufficiently near the final teacher changes the outcome.

**Transfer:** distinguish fitted error, unseen agreement and source utility; poor fidelity need not establish insufficient capacity. **Limit:** these empirical classification results do not prove a particular optimization obstruction for our MLP or justify more epochs here. Our registered candidate combines native source supervision with teacher coordinates, and its control matches the native training without those extra labels.

## Relational Knowledge Distillation

**Wonpyo Park, Dongju Kim, Yan Lu and Minsu Cho (2019). “Relational Knowledge Distillation.” CVPR, 3967–3976.** [Official record](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html), [author manuscript v2](https://arxiv.org/pdf/1904.05068v2).

Rechecked §3.1–3.2, equations 1–11, especially normalized pair-distance targets, normalized angle targets and the all-minibatch-tuples rule. Those targets preserve different properties from individual outputs, and the paper warns about tasks requiring individual values. The existing [0245 note](../../../../markdowns/0245-relational-knowledge-distillation.md) remains the canonical KB entry.

**Transfer and limit:** relational agreement can ignore frame changes but costs relation computation and leaves invariances. Our sparse-chain failure concerns incomplete constraints, not enforcing all complete-set distances. We select one coordinate-target recipe; no unpriced relational sweep or guarantee is imported.

## Architecture dependence and previously read scope

**Gregor Urban, Krzysztof J. Geras, Samira Ebrahimi Kahou, Ozlem Aslan, Shengjie Wang, Abdelrahman Mohamed, Matthai Philipose, Matt Richardson and Rich Caruana (2017). “Do Deep Convolutional Nets Really Need to be Deep and Convolutional?” ICLR.** [Author manuscript v4](https://arxiv.org/pdf/1603.05691v4).

The prior round read §2's producer/augmentation/tuning protocol and §3/Tables 1–2 directly; see the preserved [R3 source ledger](round3-sources.md). Equal-parameter architecture gaps remained after distillation in that setting. This motivates a scoped compiler negative, not a claim that our chosen width is sufficient or insufficient. Teacher labels and feature inheritance are different information interventions; the R4 students inherit neither teacher weights nor teacher features.

## Our claims and local evidence

| Claim | Basis and qualification |
|---|---|
| The entire canonical-input producer can be replaced in the serving API | Explicit student computation; empirical utility and latency unknown |
| Its first linear layer can make a teacher function unrepresentable | Own kernel/fiber proof with a simple-spectrum quadratic on a sphere; not a corpus dimension claim |
| Perfect fitted targets can fail in an unseen source direction | Own legal unit-circle/linear-function witness, with a SiLU representation identity |
| Coordinate error preserves ranks only relative to a gap | Own R3 triangle proof, retained with arithmetic/tie/full-reference scope |
| A mean-error transfer bound requires population and support assumptions | Own density-ratio, Markov and union-bound derivation; empirical fitting error supplies none of those assumptions by itself |
| Sparse relational constraints can permit nonedge collisions | Own four-point chain witness; full-batch constraints may expose that particular collision |
| More native anchors and changed local geometry are distinct interventions | Frozen [06:45 context](../../evidence/context-update-0645.md); separate campaign evidence, not support for this architecture |

The [0233 regression failures](../../../../markdowns/0233-auxiliary-coordinates-parametric-embedding.md) remain relevant negative evidence with their original recipe scope. No old checkpoint, source-array role, graph or protected outcome was opened. Tiny checks in this track concern synthetic functions and arithmetic only.
