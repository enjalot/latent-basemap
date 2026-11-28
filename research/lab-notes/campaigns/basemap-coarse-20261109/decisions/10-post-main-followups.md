# Post-P2 decision — routing, practical control and targeted diagnostics

November 08, 2026, 10:52 PM EST. Written after the complete P2 and D1 evidence, before any R1/E1/D2/A1 numerical outcome. Independent P2/D1 claims review and exact R1 registration review are pending. This decision becomes executable only after their root adoption and local round commits; it does not bypass those gates.

No P1/P2 common recipe meets the fixed strict practical-win criterion. The registered selector retains S8_MSE_PB, utility0.689665, over all seven other recipes. Longer optimization lowers full-training coordinate error in all eight source/size/loss comparisons but raises development reconstruction error in seven. Large MONET MSE is the exception, with a development ratio0.899 [0.841,0.960]. The full coarse comparisons retain local capacity gains and recall/tail tradeoffs; they do not establish a universal training-length or capacity plateau.

The next round comprises four separately registered studies. Their recipes are fixed together before any of this round's outcomes; early R1/E1/D2 outcomes will not alter the admitted A1 probes.

| Study and exact work | Reason for this work now |
| --- | --- |
| R1: one ROUTED_S8_MSE_PB fit in OpenAlex and one in MONET, each32768updates, width1016 shared body and frozen C2 router | Answer the requested hard-versus-boundary-blend-versus-global comparison using the winning common recipe. Match whole package size within1%; evaluate hard and blend with the same fitted weights. This changes routing/allocation rather than extending a poor unchanged fit. |
| E1: export EXISTING_W1024_D3 in both sources, unchanged weights, no fit | M1 already identifies a strong existing compact global map. Measure its actual request package and latency in the common serving path, retaining inherited4M exposure. Export/projection time is not credited as useful fitting. |
| D2: offline query/source-pair diagnostic for both sources and both reference tiers, covering all16 P1/P2 models and the fixed teacher | Test whether the ranking surrogate improves on unseen pairs when the named coarse metrics worsen, or whether its unseen loss also worsens. The result can guide a loss/coverage follow-up but cannot uniquely identify causality. Graph construction is not fitting or request-time lookup. |
| A1: RES8_MSE_PB and RES34_MSE_PB, each32768updates in both sources | Test a different body from the strong global map's function family, at matched package bytes and updates. These four new-body probes measure cost and whether architecture is a promising next axis. They do not automatically admit longer residual fits. |

A1's conditional trigger is satisfied by the completed scientific results: no common P1/P2 strict practical win, and a large compression gap remains. Activation still requires completed claims review, commits and root adoption. The existing14.2MB control is outside the frozen eight-recipe R1 selection pool. No source-specific recipe selection is introduced.

The current snapshot is 2.714155 GPU-stage hours, 2.614497 full fit-stage hours and 5.621633 CPU-core hours. P2 itself measured2.393381GPU-stage and2.355513fit-stage hours, versus2.849045forecast fit-stage hours with margin. There were zero numerical failures. The one clipped large-MONET-RANK update is a recorded optimizer event under the registered norm cap, not a harness failure.

| Study | Maximum new GPU-stage hours | Forecast fit-stage hours |
| --- | ---: | ---: |
| routing | 0.251111 | 0.050904 |
| existing | 0.133333 | 0.000000 |
| relations | 0.100000 | 0.000000 |
| architecture-probes | 0.638056 | 0.237456 |

The combined maximum admission is1.122500hours, putting paid work plus all new maxima at3.836655hours. That leaves3.663345hours beneath the7.5hour planning ceiling, with the8hour hard guard unchanged. Reserve at least0.5hour of that headroom for later projection/serving and failures; forecast adaptive fitting from measured new-body/loss costs. Reserve2additional CPU-core hours for this round's scores and diagnostics; current CPU headroom is34.378hours. Free space is326.01GiB on/data and397.51GiB on/data2.

Stopping at this point would be premature: neither the matched-body comparison nor the requested routing study has run, and the tested ranking loss has not been evaluated on unseen mid-scale pairs. After this round, choose the most informative next fit from its complete evidence and measured costs. Possible later warm starts or changed losses remain unadmitted and require a written reason and exact reviewed registration. Target5–7useful fitting-stage hours remains active; no unchanged weak fit is repeated to satisfy it.

All work remains under the same metered systemd service, nice19, single-thread libraries and at most8cores. Preserve both sources,2M direct support,2M/4M references, all panels/six budgets and model/head/coordinate artifacts. Sealed rows255000+, confirmation sets and predecessor reserves remain closed. Local own-file commits follow the round; no push.
