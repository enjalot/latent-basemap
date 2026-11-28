# Loss scale and contraction diagnosis

H42 is explicitly motivated by the exposed H41 development outcome: training-pair error fell sharply while coordinate error and unseen source quality worsened in both datasets. It adds no retrospective quality gate and changes no trained function.

**Question.** Does the fixed0.01 coefficient favor reducing confidence through contraction over retaining H25's geometry? Can simple uniform contraction account for the candidate's coordinate error? Uniform positive scaling inside a fixed parent cannot change Euclidean neighbor ordering, so contraction alone cannot explain the source-quality loss.

**Registered readouts.** For all737,856 existing training labels, compute the best constant center per parent, its normalized MSE, and its universal pair BCE of log2. Reuse H25/candidate full-bank MSE, BCE and pair-order fractions; retain the teacher-probability entropy lower bound. Report the coefficient at which that constant control ties H25, per parent and equal mean over parents. These use the full-bank float64 public-coordinate diagnostic, not an exact replay of the float32 optimized minibatch loss.

From the completed1M reference profiles, compare parent RMS radii and collisions for H25, candidate and teacher. Apply the candidate/H25 radius ratio uniformly to the H25 function around the training-teacher centroid. This analytic positive-scale control preserves within-parent neighbor ranks; only its retained-query coordinates and MSE are computed. Compare its query MSE with the actual candidate under conditional family intervals. This control is matched to an exposed candidate outcome for diagnosis, not confirmation, a new placement proposal or a physically reprojected float32 map.

**Validity and roles.** Qualify constant BCE, entropy, coefficient crossover and tied-order invariance on exact synthetic uniform-scale fixtures before obtaining these new diagnostic outputs. Reuse existing training labels, pair banks, profiles and the same1024 exposed query families. No new data, source relationships, graph, query draw, confirmation or reserve.

**Resources and stopping.** Three CPU-only stages:90s qualification and180s per dataset,2 threads each,4/8GiB RAM and0.001/0.003GiB stage storage. Full0.425CPU-core-hour bound and0.015GiB including metadata. No GPU, fitting, coefficient change or automatic retry. Any subsequent scaled-loss treatment requires a new experiment identity and full resource forecast.

**Interpretation.** A constant-control advantage demonstrates an incentive in this loss, not the optimizer's unique path or proof that the entire loss family fails. Candidate/BCE/order/spread results may distinguish loss scale from failure to reduce the registered objective. Conditioning on fixed fits and exposed families limits inference.
