# M4 round 4 primary-source ledger

Verified October 30, 2026. Sources below support particular statistical or architectural ideas. None studied this persistent-view serving contract or establishes its corpus utility. All bibliography links are primary sources. No paper code, weights or dataset was downloaded or executed.

## 1. Finite hypothesis testing for risk qualification

**Anastasios N. Angelopoulos, Stephen Bates, Emmanuel J. Candès, Michael I. Jordan and Lihua Lei. _Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control._ arXiv:2110.01052, first submitted 2021; inspected version v4, April 27, 2022.** [Primary version](https://arxiv.org/html/2110.01052v4).

Checked §1.3, Definition 1, §2.1–2.3, Theorem 1, Proposition 8 and selective classification §4. The framework tests nulls that candidate risk exceeds a target and uses familywise error control to return an acceptable set. Its simultaneous conclusion permits a data-dependent choice within that set; tests need not be independent. The setup separates model training from iid calibration. Section 4 treats error conditional on making a prediction, rather than counting abstention as zero error. Our finite region/view tests instantiate this logic with fixed predicates and binomial losses. Our two-direction inadequacy test, exact integer implementation, menu size, population binding and sample-power calculation are application derivations. The HTML body displays a later rendering date; the cited archival version identifier/date above is explicit. No venue claim is inferred from that date.

## 2. Exact binomial inversion as an earlier selective-prediction tool

**Yonatan Geifman and Ran El-Yaniv. _Selective Classification for Deep Neural Networks._ Advances in Neural Information Processing Systems 30, 2017, pp. 4878–4887.** [Official proceedings page](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), [primary PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf).

Checked §2–3, Lemma 3.1/equation (4), Algorithm 1 and Theorem 3.2. The paper defines selective risk as expected loss divided by coverage and uses a binomial-tail inversion to upper-bound a fixed classifier's error from iid labeled examples. Its procedure searches confidence thresholds with a corrected confidence allocation. Our use is narrower: exact tail tests for a finite family fixed before calibration; we do not import the adaptive search proof. A confidence score can order candidates without being a calibrated probability. Region/source/reference changes and shared-family dependence must be analyzed separately. No ImageNet performance number is used as a forecast for maps.

## 3. A learned reject head is a different, unselected architecture

**Yonatan Geifman and Ran El-Yaniv. _SelectiveNet: A Deep Neural Network with an Integrated Reject Option._ Proceedings of the 36th International Conference on Machine Learning, PMLR 97:2151–2159, 2019.** [Official paper page](https://proceedings.mlr.press/v97/geifman19a.html), [primary PDF](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf).

Checked §2, §4–5 and Table 1. The shared network has prediction, selection and auxiliary heads. Training combines selective empirical risk with a quadratic penalty for falling below target coverage and an auxiliary full-data prediction loss. Test selection thresholds the sigmoid selection head at .5. The paper explicitly discusses mismatch between training target and test coverage; in its CIFAR-10 Table 1, target .90 yields SelectiveNet test coverage **87.74±.32%**. This verified number illustrates why a training constraint is not automatically a deployment guarantee. Our potential transfer would predict regional utility and rejection together, but requires region-distribution labels, a same-information table comparator and separate calibration. No such fit is included in R4. Table 1's uncertainty convention and dataset protocol are the paper's, not a confidence interval for this campaign.

## 4. Marginal expected risk is not simultaneous region qualification

**Anastasios N. Angelopoulos, Stephen Bates, Adam Fisch, Lihua Lei and Tal Schuster. _Conformal Risk Control._ arXiv:2208.02814, first submitted 2022; inspected version v4, June 13, 2025.** [Primary metadata](https://arxiv.org/abs/2208.02814), [primary version](https://arxiv.org/html/2208.02814v4).

Checked §1.1 equation (4), §2.1 Theorem 1 and its assumptions. For exchangeable, bounded, nonincreasing and right-continuous loss functions, the calibration rule uses `n/(n+1)*empirical_risk+B/(n+1)` and the theorem bounds expected test loss. The endpoint must satisfy the target loss bound. This expectation averages calibration and test randomness; it is not the same statement as a high-probability guarantee for every finite region in one released table. Nonmonotone risk requires additional construction. Our candidate does not claim to be an application of this theorem. Its point is to keep different meanings of “calibrated” separate; no conference metadata beyond the verified archival version is needed here.

## Claim boundaries and local inputs

- **From papers:** risk/coverage definitions, finite multiple-testing risk-control connection, fixed binomial-tail inversion, an integrated learned reject architecture, and the distinction between expectation and high-probability risk statements.
- **Our derivations:** exact two-direction integer tests at alpha=.1; 94-family best-case requirement under a 960-test allocation; identical-mean/different-heterogeneity example; correction-to-table equivalence; exact population version invalidation; whole-scene fallback/payload accounting.
- **Not established:** iid family sampling in the inherited corpus, independence from all inherited training/admission, conditional query-law stability, nontrivial acceptance coverage, high-quality absolute geometry, new-domain generalization or affordability of repeated calibration at 100 million references.

Local context is the frozen [06:45 evidence update](../../evidence/context-update-0645.md), [R2 revised bank](round2-revised.md), [R3 math](round3-math.md) and [R3 revision](round3-revised.md), plus the common [navigation](../../navigation-contract.md), [selection](../../selection-policy.md), [resource admission](../../admission-and-budget.md) and [precision](../../precision-and-scope.md) contracts. Earlier proposals retain their historical evidence cutoffs and claims.
