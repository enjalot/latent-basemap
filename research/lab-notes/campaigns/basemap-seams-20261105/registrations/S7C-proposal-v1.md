# S7C proposal: does the cross objective prefer a different common scale?

**Proposed only; not registered, admitted or queued.** This is a bounded diagnostic of four frozen parent maps. It is not a new fit, an optimizer replay or a coefficient-selection experiment. A different agent will review the scientific proposal; the manager retains resource adoption.

S7B found a mean same-state base-objective cost from the cross policy at every parent and endpoint. That leaves a concrete question: does the cross term favor contraction against the base objective's scale preference, or is its local cost better associated with nonuniform/optimizer effects? Merely finding positive attraction derivatives and negative repulsion derivatives would add no information—their signs follow algebraically.

Use the **same 64 training packs and 64 independently drawn evaluation packs from S7B**, unchanged, on the two OpenAlex and two MONET wide-1281 parents at16,384updates. The OWN/CROSS endpoints are excluded. No new draws, graph relationships, query quality or protected data are needed. Existing pack/model/frame/feature identities are bound in the [JSON proposal](S7C-proposal-v1.json).

Each parent produces its native FP32 outputs once per pack, retaining the original full36,864ordered occurrences and effective source-input arithmetic. That gives512forward pack cells in total. All scales reuse those outputs. Owner radii remain frozen.

Let \(d\) be a normalized squared pair distance computed in FP64 from captured native FP32 outputs and the fixed owner radius. For \(s>0\), use \(q=s^2d\), \(\epsilon=10^{-6}\), and the original positive weight \(w\):

\[
A(s)=E[w\log(1+q_++\epsilon)],\qquad
R(s)=E\sum_{k=1}^{5}[\log(1+q_k+\epsilon)-\log(q_k+\epsilon)].
\]

For \(t=\log s\):

\[
\frac{dA}{dt}=E\frac{2wq_+}{1+q_++\epsilon},\qquad
\frac{dR}{dt}=E\sum_{k=1}^{5}\frac{-2q_k}{(q_k+\epsilon)(1+q_k+\epsilon)}.
\]

Report attraction, repulsion and their **net** derivative separately, together with the original mixtures \(0.8B+0.2O\) and \(0.8B+0.2C\). The same negative endpoints/radii in O and C make their repulsion identical; the mixture contrast therefore reduces to0.2times the attraction contrast. This is a control identity, not evidence of a discovered mechanism.

Freeze the five finite scales **{1/2,3/4,1,4/3,2}** for all cells. Report losses/derivatives and changes from1 at every scale; do not select a deployment scale, search outside this grid, or reweight components. Retain all64draws and all16owner records. Equal-owner averages match the existing event law; they are not uniform averages over2Mrows or graph edges. Report original positive weights and distance summaries so that the OWN/CROSS weight-and-distance bundle remains visible.

The primary descriptive contrast is the same-pack **CROSS_MIX-minus-OWN_MIX net log-scale derivative at1**. Also report the BASE and mixture derivatives themselves: whether BASE favors expansion while CROSS_MIX favors contraction is more informative than a difference alone. Summaries are means, medians and empirical p05/p95 across the64packs, with all zeros/undefined values and no confidence or advancement gate. Native FP32 scale1 losses and FP64 diagnostic losses are both retained and compared to S7B's saved parent values; the mathematical derivative is not described as a derivative of rounded native serving.

An opposed scale preference would support a concrete tension in this objective at these states. It would not show that scale caused S7's trajectory or rank losses. A common positive similarity preserves exact-real ranks; these calculations do not replay native reference coordinates/searches. The output-space direction also need not be reachable by a single parameter or followed by AdamW. If net preferences do not oppose despite the S7B local cost, nonuniform interactions, optimizer history and sampling transfer remain important alternatives.

**No actual-step replays are included.** Exact finite training-pack loss changes could distinguish curvature from sampling transfer in S7B, but that is a separate question. It is not needed to measure this fixed-output scale response and is not silently added to the budget.

The complete S7B probe/summary/figure receipts cost96.028363GPU-stage and96.961659CPU seconds. The new proposal has fewer forward pack evaluations and no parameter backwards or optimizer steps, but this is not a measured S7C forecast. A conservative derived planning allowance is252.056727GPU-stage seconds (twice the measured basis plus60) and313.923318CPU seconds (twice the CPU basis plus120). The hard proposal ceilings are:

| Work | Complete bound |
| --- | ---: |
| Two serial GPU workers | each270work+30closure;600GPU-stage/600CPU total |
| Two source summaries | each60work+30closure;180CPU total |
| Optional combined figure/publication |60work+30closure;90CPU |
| Actual preparation, review and closeout | up to330CPU; no fixed/prepaid charge |
| **All-in ceiling** | **600GPU-stage/1200CPU seconds** |

Reuse the existing packs/caches; cap new retained evidence at128MiB and scratch at1GiB, with the inherited30GiBhost/29GiBdevice envelope per serial GPU worker. The figures are optional, while the complete scalar roster/readable summary is mandatory.

S7C has lower priority than **F5's entire measured complete-path reserve**, all other unfinished original consumers and campaign closeout. The unchanged11GPUh/60CPUh ceilings and13:06:06new-GPU-admission,14:21:06numerical-stop,15:06:06final-report UTC deadlines still apply. If the complete proposal cannot fit after those commitments, leave it unadmitted. This file creates no reservation or authority to shrink F5 or alter its card.

The author's actual metadata/publication CPU is charged once in [S7C-proposal-v1 accounting](/data2/latent-basemap-research/seams-20261105/accounting/S7C-proposal-v1.json). Model/tool overhead is unmetered. No numerical diagnostic has been run.
