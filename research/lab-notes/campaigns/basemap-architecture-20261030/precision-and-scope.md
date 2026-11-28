# What a short architecture screen can resolve

**Planning analysis, October 30, 2026. No corpus estimates are computed here.** The equations and numerical illustrations below explain how to interpret the proposed screens. They do not replace the registered family-resampling procedure, allocate new query roles, or promise a particular detection power.

The program should spend its limited GPU hours on complete comparisons. A small estimate, an imprecise estimate and a result conditional on one training draw are different limitations. Increasing the number of scored queries addresses only some of them.

## The paired quantity and its population

For a frozen candidate and control, let `D_q = R_candidate(q) − R_control(q)` at one declared budget, with each recovery in [0,1]. Thus D lies in [−1,1]. Query IDs, full-reference source truth, eligibility policy and tie semantics are part of the estimand. Changing references or window rules changes the question even when the displayed metric name is unchanged.

If queries belong to families, record family counts and weights. A point-weighted mean is `sum_g w_g * mean(D in family g)`, with `w_g = n_g / sum_h n_h`. Equal-family weighting is a different population summary. Do not silently replace one with the other. Resampling needs to preserve the chosen estimator and the matched candidate/control outcomes. In a cluster-resampled point-mean calculation, preserve the registered ratio of replicated point sums to replicated point counts; averaging family means instead changes the estimand.

Independent-family assumptions are substantive, not a consequence of assigning family IDs. Hansen and Lee's clustered-sample theory allows arbitrary dependence within groups but assumes independence between groups and conditions that prevent one group from dominating. The basemap procedure should disclose that scope; the paper is not a theorem validating every inferred family partition. [Primary paper, sections 2–6](https://arxiv.org/pdf/1902.01497).

## A useful-effect margin needs adequate precision

As an illustration only, suppose there are n independent, equally weighted paired observations with standard deviation sigma_D, a normal approximation, a fixed contrast and no selection. For the null **H0: delta=0**, the approximate two-sided 5% test's 80%-power effect size is

`delta ≈ (1.96 + 0.8416) * sigma_D / sqrt(n)`.

| Independent paired units | sigma_D=.05 | sigma_D=.10 | sigma_D=.20 |
| ---: | ---: | ---: | ---: |
| 256 | 0.876 pp | 1.751 pp | 3.502 pp |
| 1,024 | 0.438 pp | 0.876 pp | 1.751 pp |
| 4,096 | 0.219 pp | 0.438 pp | 0.876 pp |

These are sensitivity calculations, not estimated variances or promised powers for the actual queries. Unequal weights, within-family dependence, simultaneous contrasts, skewed tails and adaptive selection can materially change them. In particular, a 0.5-percentage-point useful-effect margin does not mean every 4,096-query comparison can resolve that margin, and a cohort with 256 records need not provide 256 independent units.

Detecting a difference from zero is also distinct from clearing a positive useful margin g. Under the same illustrative normal model, having the lower endpoint of a two-sided 95% interval exceed g with 80% probability requires approximately `delta = g + 2.8016*SE`. At n=4,096 and sigma_D=.10, the zero-null table gives 0.438 pp, while clearing a 0.5 pp margin this way requires about **0.938 pp**. This is not a new campaign gate or an argument to change the registered margins; it specifies what the table does and does not calculate.

Before a precision-driven continuation, use the registered paired family contributions to estimate what additional **permitted** query coverage could resolve. Do not infer power from a candidate's p-value or compute a retrospective power number as another success score. If no authorized independent information can narrow the relevant uncertainty within cost, retain “inconclusive” and stop the unchanged question. A wide interval is not a family rejection.

A null interval overlapping zero does not establish equivalence. To support “no useful benefit within this scope,” its appropriate upper bound must exclude the prospectively declared useful gain; a retention claim needs the appropriate lower bound above the harm margin. Retain simultaneous/selection qualifications and the other registered utility axes. A bounded diagnostic may explain an uncertainty without converting the original result into a pass. Inspecting further checkpoints or selecting a promising track does not create an unconditional 95% claim: use a prospectively valid sequential/selection procedure where such a claim is required, or keep the continuation exploratory and conditional on selection.

## Query precision cannot supply training robustness

For an illustrative crossed random-effects model,

`D_rq = mu + a_r + b_q + e_rq`,

assume independent zero-mean fit effects a, query effects b and residuals e, T independent **paired candidate/control fit replicates** and Q independent query units, with every pair scored on every query unit. T counts paired contrasts, not the number of individual models fitted. Then

`Var(mean D) = sigma_a²/T + sigma_b²/Q + sigma_e²/(T*Q)`.

This is an explanatory model, not an asserted covariance structure for the basemap. It makes the limitation explicit: adding queries cannot eliminate variation between fits. A conditional query interval for one fixed pair omits that between-fit uncertainty. Reusing one control fit in every pair or retaining a common random producer can induce dependence not represented by the independent-a formula; condition on that producer and name what was actually replicated. Replaying a deterministic checkpoint is not another fit. Changing only head initialization while retaining an encoder, support and router does not measure the variation of those fixed producers. Reusing the same support while changing the optimizer seed does not establish support-draw robustness.

Bouthillier and colleagues study variability from data sampling, initialization and hyperparameter choices in complete benchmark pipelines. Their empirical results motivate keeping these axes separate. They do not supply basemap-specific variance estimates, justify opening protected roles, or make their proposed resampling procedure an automatic substitute for the existing benchmark contract. [Primary paper](https://arxiv.org/pdf/2103.03098).

The 48-hour program may select one second-seed or support-draw comparison when it answers a consequential uncertainty. That investment competes with further architectures and density work; it is not silently covered by query-family intervals. The final report must name which fit stages were replicated.

## Rare directions can be absent from the evaluation

Under an illustrative iid sampling model, a region of population mass p has expected counts `n_train*p` and `n_query*p`, and probability `(1−p)^n_query` of no query. For one million training rows and 4,096 queries:

| Region mass | Expected training rows | Expected queries | Probability of zero queries |
| ---: | ---: | ---: | ---: |
| 0.1% | 1,000 | 4.096 | 1.66% |
| 0.01% | 100 | 0.410 | 66.39% |
| 0.001% | 10 | 0.041 | 95.99% |

These are elementary sampling calculations, not measured corpus frequencies. Uniform sampling without replacement from a finite population has a hypergeometric count law; family restrictions and cohort selection further alter the design. A neural model may share information across such regions, so a small local count is not by itself an impossibility proof. Conversely, a good aggregate over the available query panel is not evidence of uniform fidelity in regions the panel scarcely represents.

Use existing, prospectively defined cohorts where they have adequate support. Report unsupported cohorts as unmeasured. Do not invent new labels or sample protected records to fill the table. If a future application needs a rare-region guarantee, its query design and support requirement need their own authorized study.

## Required learning-record language

For each screen, state the exact fit, support, reference population, eligible views and query-family scope. Report the useful effect and interval beside the exposure and cost. Distinguish “negative within this recipe,” “inconclusive at this precision,” “underexposed,” “resource limited,” and “unmeasured cohort.” Record a second fit or a denser reference population as a new evidence axis, not a bigger effective query sample.

This protects explorations from premature rejection while preserving the equally important possibility of a clear, scoped negative result.
