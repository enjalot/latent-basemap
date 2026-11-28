# P3 round three primary-source ledger

Read independently on 2026-10-30. The campaign [literature map](../../literature-map.md) and main index were checked first. Existing notes [0241, Sobolev Training](../../../../markdowns/0241-sobolev-training.md), [0245, Relational KD](../../../../markdowns/0245-relational-knowledge-distillation.md), and [0298, SMACOF](../../../../markdowns/0298-smacof-majorization.md) already cover those canonical methods; this proposal does not create duplicate KB notes. The full paper equations and limitations, rather than only those summaries, informed the choices below.

## Ba and Caruana: a learning construction need not be the final representation

**Lei Jimmy Ba and Rich Caruana (2014). “Do Deep Nets Really Need to be Deep?” Advances in Neural Information Processing Systems 27.** [Official paper](https://papers.nips.cc/paper/5484-do-deep-nets-really-need-to-be-deep.pdf), [official record](https://papers.neurips.cc/paper_files/paper/2014/hash/b0c355a9dedccb50e5537e8f2e3f0810-Abstract.html).

Read §2.1–2.3, equations 1–2, and §3/Table 1, including the transfer-set caveat. The method regresses teacher logits using squared loss; a factored linear input matrix is a training parameterization that can be folded. Table 1 separates a12M-parameter shallow mimic at 21.6% TIMIT error from a12M deep baseline at 21.9%; the 125M ensemble producer has 18.5% error. The compact mimic therefore does not equal the best teacher in that comparison. The paper also reports worse transfer when reusing teacher-training points rather than obtaining a broader transfer set.

**Transfer:** distinguish the machinery that learns a useful function from the machinery needed to evaluate it. **Limit:** classification logits are not map coordinates, teacher/transfer-set construction is extra work, and the reported cases give no guarantee for our 64-unit replacement or unseen source neighborhoods. We retain the producer and direct-source consumer controls rather than invoking a general shallow-equivalence theorem.

## Urban and colleagues: distillation does not remove all architecture constraints

**Gregor Urban, Krzysztof J. Geras, Samira Ebrahimi Kahou, Ozlem Aslan, Shengjie Wang, Abdelrahman Mohamed, Matthai Philipose, Matt Richardson and Rich Caruana (2017). “Do Deep Convolutional Nets Really Need to be Deep and Convolutional?” ICLR 2017.** [Author manuscript, version 4](https://arxiv.org/pdf/1603.05691v4).

Read §2's producer, logit-regression, augmentation, architecture and Bayesian-tuning protocol; §3/Tables 1–2; and the discussion. This study makes the stronger teacher and architecture budget explicit. At 10M parameters, Table 2 reports 69.5% for the one-hidden-layer bottleneck student,87.3% with one convolutional layer, and 92.6% with four; the ensemble teacher reaches 93.8%. These are task-specific empirical gaps, not impossibility theorems. Student transfer data include precomputed augmented examples and teacher predictions, with 160 epochs saved for the compared students.

**Transfer:** a failed compiler may be capacity-, data- or optimization-limited, even with informative targets. Retaining T's entire feature function avoids pretending we have compressed its learned representation into a shallow raw-input head. **Limit:** CIFAR results do not predict our rank loss, inference latency or necessary hidden width. A bounded negative must remain scoped to the tested compiler.

## Relational knowledge distillation: geometry targets have invariances and a bill

**Wonpyo Park, Dongju Kim, Yan Lu and Minsu Cho (2019). “Relational Knowledge Distillation.” CVPR 2019,3967–3976.** [Official publication](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html), [author manuscript, version 2](https://arxiv.org/pdf/1904.05068v2).

Read §3.1–3.2, equations 1–11. The distance target divides pair distance by the minibatch's mean pair distance; angle targets use normalized displacement vectors. Both use Huber penalties, and the framework permits a task loss plus weighted distillation. The paper samples all available tuples within each minibatch and explicitly notes that relational targets alone can be inadequate where individual output values matter.

**Transfer:** source utility, teacher relational agreement and coordinate-frame agreement are distinct. **Limit:** normalized distances/angles do not fix translation, orthogonal frame or scale, and fitting sampled tuples does not establish all-reference rankings. Our first card retains one canonical teacher frame and a simple output target; it does not quietly add all-pairs/triplets, a new sampler or a relation-loss sweep. The existing 0245 note is the appropriate KB entry.

## Sobolev Training: derivative information is additional supervision, not a certificate

**Wojciech M. Czarnecki, Simon Osindero, Max Jaderberg, Grzegorz Świrszcz and Razvan Pascanu (2017). “Sobolev Training for Neural Networks.” Advances in Neural Information Processing Systems 30.** [Official paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/758a06618c69880a6cee5314ee42d52f-Paper.pdf).

Read §2/equations 1–2, §3/Theorems 1–2 and Propositions 1–2, §4.1's Ackley caveat and §4.2's projected policy-derivative objective. The stated approximation result assumes a C1 target on a compact set and allows unspecified network size. Finite value/derivative interpolation is a different statement from uniform generalization. The stochastic method uses projections to avoid storing a full derivative tensor; those targets still require teacher computation. Low-data, high-frequency regression is an explicitly discussed failure setting.

**Transfer:** derivative targets could improve approximation between fitted points, motivating the pathwise error calculation in round3-math. **Limit:** sampled derivative error gives no worst-direction or reference-gap certificate. R2's sharp branches could be expensive to reproduce. This first comparison has no derivative loss or hidden higher-order autodiff; such a target would require a new conditional control/cost card. Existing 0241 is retained.

## Internal sources, retained negative evidence and claim boundaries

Read the frozen M3 [R2 proposal](../m3-spectral-operator/round2-proposal.md) and [independent review](../../reviews/m3-spectral-operator/round2-review.md). Its nonlinear finite operator provides a related compilation question; its linear limit provides a valid folding example. Its 496 gates/512 field values and larger target cache cannot be substituted into this 371-feature/35-output recipe without changing cost and information. No developing third-round work was read.

The [October 26 exploration review](../../../../reviews/2026-10-26-basemap-exploration-review.md), [auxiliary-coordinate note 0233](../../../../markdowns/0233-auxiliary-coordinates-parametric-embedding.md), and [P2A planning section](../../../../../guides/plan-basemap-cross-domain-exploration-20261026.md#p2a-distill-a-useful-neighborhood-teacher) preserve earlier regression failures and the need to score teacher, student and actual insertion separately. Those are internal observations/plans, not results from the distillation papers or a universal capacity bound.

| Submission claim | Support and limit |
|---|---|
| A finite teacher may be useful for learning but replaceable at serving | Literature motivation plus a prospective controlled experiment; no current fit |
| Complete z removes teacher-input ambiguity for squared regression | Own conditional-variance decomposition; capacity/generalization remain unknown |
| A coordinate-error bound plus a teacher rank gap preserves top-B | Own triangle-inequality proof, with separate finite-precision conditions |
| Mean MSE alone cannot guarantee source recall | Own unit-circle construction, checked on tiny synthetic arrays |
| Sampled derivatives do not give a uniform-domain bound | Own bump/direction-nullspace witnesses, consistent with the source's separate finite/global statements |
| The static replacement saves material total latency | **Unknown.** Amdahl accounting and measured complete-path admission are required |
| Hidden geometry or compiled global coordinates give usable windows | **Not claimed.** Eligibility is global F and no new navigation rule is supplied |

No teacher, consumer, numerical source role, source graph, protected panel or GPU was accessed. The CPU receipt checks the submitted algebra/accounting, not any paper's experimental result or a production implementation.
