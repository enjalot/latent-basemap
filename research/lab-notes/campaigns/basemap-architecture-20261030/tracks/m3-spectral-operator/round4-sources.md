# M3 round 4 primary-source ledger

October30,2026. Sources were checked through their primary papers/publisher records. All transfer statements below are our proposed use or limitation, not results reported for basemaps. No secondary summary supplies an experimental claim. The mathematical and source-valid counterexamples in [math](round4-math.md) are new local derivations.

## 1. MgNO: Efficient Parameterization of Linear Operators via Multigrid

**Juncai He, Xinliang Liu, Jinchao Xu. 2024. International Conference on Learning Representations (ICLR2024).** [Official proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/eb3c8135137c8a60425a0320869ad87e-Abstract-Conference.html), [primary paper, arXiv v3](https://arxiv.org/html/2310.19809v3), [conference PDF](https://openreview.net/attachment?id=8OxL034uEr&name=pdf).

Checked:§3.1 Theorem3.1;§4.1 equations6–9;§4.2 equation10; AppendixB algorithm. The paper uses multigrid to parameterize linear maps between function channels, with nonlinear activations outside those maps. Equation9's energy-norm approximation concerns an elliptic multigrid construction with a mesh-independent constant; it is not an unconditional guarantee for arbitrary learned transfers. Equation10 places GELU between blocks. Our finite64-node folding observation applies to a fixed linear block followed by a fixed value readout, not to all MgNO layers together. Private source-anchor relationships lack the spatial discretization and elliptic approximation structure used to motivate the paper. Its universality result does not establish useful basemap geometry or a favorable finite-memory budget.

## 2. A Full Approximation Scheme Multilevel Method for Nonlinear Variational Inequalities

**Ed Bueler, Patrick E. Farrell. 2024. SIAM Journal on Scientific Computing46(4), A2421–A2444. DOI10.1137/23M1594200.** [Publisher](https://epubs.siam.org/doi/full/10.1137/23M1594200), [primary preprint](https://arxiv.org/pdf/2308.06888), [author institutional record](https://ora.ox.ac.uk/objects/uuid%3A3b46948a-feb3-49b7-9e36-30cb41155c91). The inspected preprint is the August2023 draft;2024 is the journal publication year.

Checked:abstract/introduction,§5 Example5.1 and Lemmas5.2/5.4,§6 equations6.1–6.5 and Algorithm6.1,§7 stopping discussion. FASCD combines full approximation with defect-constraint decomposition. Example5.1 shows that naive constraint coarsening can fail fine-level admissibility. Its transfer inclusions make all levels admissible; the paper demonstrates nearly mesh-independent behavior on its numerical examples, rather than providing a universal nonlinear rate. Its formulation handles bound-constrained variational inequalities. Our probability simplex also requires mass preservation, and our single local Galerkin Newton step is not its FAS algorithm. The transferable lesson is to prove constraint compatibility explicitly. Our two-trial descent/positivity proof is separate and imports no performance guarantee.

## 3. Iterative Methods by Space Decomposition and Subspace Correction

**Jinchao Xu. 1992. SIAM Review34(4),581–613. DOI10.1137/1034116.** [Primary publisher record and abstract](https://epubs.siam.org/doi/10.1137/1034116), [author-hosted paper copy](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Xu1992.pdf).

Access/claim boundary: the publisher abstract and bibliographic record were readable; the scanned author copy did not provide useful full-text extraction. No numbered theorem or constant is quoted from that inaccessible text. The verified abstract presents a common symmetric-positive-definite framework for parallel and successive subspace corrections, including multigrid, with convergence depending on the chosen decomposition and subspace solvers. We use that framing only. Our SPD bounds, mass argument, Armijo bound and oblique-transfer ascent example are derived explicitly in the companion note. A source-derived partition alone supplies no proven approximation/stable-decomposition property for our evolving error.

## Checked local context and preserved comparisons

- [Fourth-round brief](../../round4-brief.md), [selection policy](../../selection-policy.md), [admission and budget](../../admission-and-budget.md), [precision/scope](../../precision-and-scope.md), [learning record](../../learning-record-template.md), [navigation contract](../../navigation-contract.md).
- [Frozen06:45 evidence update](../../evidence/context-update-0645.md): insertion support and fitted geometry are different factors. No runtime artifact reuse or hierarchy evidence is inferred.
- Own frozen [R2 revision](round2-revised.md), [R3 proposal](round3-proposal.md), [R3 math](round3-math.md), [R3 revised specification](round3-revised.md). R3 remains six steps at1/3. New half-step and coarse rules belong only to R4.
- [GRAND](https://proceedings.mlr.press/v139/chamberlain21a/chamberlain21a.pdf), [GraphiT](https://arxiv.org/pdf/2106.05667) and [Graphormer](https://papers.nips.cc/paper_files/paper/2021/file/f1c1592588411002af340cbaedd6fc33-Paper.pdf) were checked in the preserved [R3 source ledger](round3-sources.md). This round retains its structural-attention information discipline and derives its own solver bound.

No developing peer R4 draft or developing review was read. The research index/previously read literature map did not contain a dedicated MgNO/FASCD note; this ledger does not create or overwrite a shared canonical note.
