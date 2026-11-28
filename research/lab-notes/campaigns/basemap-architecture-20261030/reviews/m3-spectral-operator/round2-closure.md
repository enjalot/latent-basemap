# M3 round2 revision closure

Independent closure, October 30, 2026. Reviewed revision SHA256: `5baba986c1962c3475626e225794d556124ef60cb4a0d9539f26157db344dd96`; scientific recipe SHA256: `5a78760d14606bf5607fb3ea6292ba5a7aa4b586951f503a0f6654adf91fd795`. The [closure manifest](round2-closure-manifest.json) binds the response, revision manifest, prior review and independent [verification receipt](round2-closure-checks.json).

**Disposition: R2-1, R2-2 and R2-3 are closed as design objections. Test the revised minimal form after future implementation and resource admission.** I found no new mathematical or comparison defect requiring another design revision. This closure does not qualify the runtime, admit a GPU run, verify corpus-array availability, or establish useful geometry. The original review remains unchanged.

| ID | Closure | Actual repair verified |
|---|---|---|
| R2-1 | Closed | Static logits now use `3*tanh(c_e)`, covering every attainable constant dynamic graph. The comparison is explicitly between conditional computation and a broader constant-graph training package; different parameter sensitivities and initialization remain disclosed. |
| R2-2 | Closed as a scientific specification | An immutable recipe binds registration, source/role/graph metadata, all 68 constructor fields, explicit model/numerical overrides, initialization, sampler, objective, optimizer, fixed LR horizon and full continuation state. Runtime implementation remains unqualified. |
| R2-3 | Closed | Both O6–M256 and O6–A2 receive the same prospective quality rule, harm interpretation and source-specific follow-up rule. The underspecified cost/non-inferiority decision route is withdrawn; costs remain descriptive. |

## R2-1: the repaired static family contains the required constants

For every dynamic edge, `ell_e=2*tanh(b_e)+a_i*a_j` lies strictly between −3 and 3. Therefore

```
c_e = atanh(ell_e/3)
3*tanh(c_e) = ell_e.
```

The equality applies edge by edge to any constant graph produced by the dynamic branch. The earlier witness, `ell=2.7861231693707356`, is represented by `c=1.6489087406368927`; the repaired static gate is the same 0.9448252574136365. This is an exact range-containment argument, not merely a sampled numerical result. The bound `g<1` needed for the original Hessian, contraction, range and finite-backward analysis remains intact.

The revision retains forcing, direct q, raw-input bypass, six radial steps and decoder. It explicitly reports 4,228,947 trainable versus 4,229,971 resident static-arm parameters: the 1,024 keys are frozen, have no gradients/moments/decay, and the detached masked path is distinguished from precomputed static inference. It acknowledges that broader static logits, weight-decay geometry, derivative scale and initially unequal gate functions prevent a reparameterization-free causal claim. That is the appropriate narrowed interpretation. No additional control fit is needed to resolve the original range objection.

## R2-2: recipe, implementation boundary and one update clock

I independently verified the frozen revision/response/recipe hashes, the researcher's preservation list, and 20 JSON/source-code bindings. These include the historical registration, seven runtime source snapshots, the two source/role manifests, historical fit metadata, graph/fuzzy metadata and graph manifests. The selected role entries and directed-edge counts match their bound JSON metadata. The normalized training-input digests and edge-array bindings also match the metadata from which they were copied. **No referenced source array, graph array or checkpoint was opened or newly hashed.** Their actual availability and bytes remain an admission check.

The recipe binds all 68 constructor argument names present in the hashed trainer and supplies the scientifically consequential values rather than relying on its defaults. The operational specification fixes:

- Fresh named-tensor seed-42 initialization, with common tensor identities and no inherited basemap checkpoint.
- The existing A1M source roles/graphs, canonical normalization and FP16 boundary roundtrip, 3D output, and unchanged source-truth definition.
- A nominal 16,384-pair batch with 1,638 uniform-without-replacement positives and 14,746 rank-window negatives, explicit short-tail behavior, window 250,000, successful-update rank refresh every 29,813 steps, deterministic refresh ordering and retained endpoint multiplicity.
- The specified Euclidean UMAP kernel, binary positive targets, negative BCE soft cap, fixed base negative weight and detached fog weighting; unrelated optional objectives are disabled.
- Explicit AdamW/clipping/scaler settings, trunk-only FP16 autocast, FP32 post-trunk computation and a full 8 GiB GPU peak constraint.

I checked the bound positive-batch/negative-offset implementation, the rank-clock registration and the kernel's zero-distance guard against these statements. The post-trunk precision, endpoint reuse, refresh batching/ties and named initialization are explicit new common choices. They are not asserted to reproduce a historical native fit byte for byte.

The schedule is now unambiguous:

```
lr(u) = 0.001 * (1 + cos(pi*u/650874)) / 2,
u = completed successful positive-LR updates.
```

The nominal screen stops at 100,000 while the horizon remains 650,874. A common cost-reduced stop changes only the checkpoint location. The next learning rate at u=100,000 is approximately 0.0009428787244413726; at u=323,102 it is approximately 0.0005056350872437402. Evaluating the same function of the global u proves that splitting at any permitted stop does not stretch or restart the LR schedule.

The resumed O6 arm restores weights, optimizer, scaler, scheduler counter, positive permutation/cursor, sampler RNG, rank arrays and refresh ordinal, other RNG states and exposure counters. The static arm starts at u=0 on that same long schedule. Failed attempts consume recorded events/work but not the successful-update clock, and a completed boundary refresh is not repeated. These rules repair the design ambiguity; actual uninterrupted-versus-resumed numerical identity remains untested.

The JSON expressly requires a custom-model adapter and does not claim that the unchanged runner accepts this architecture identifier or all overrides. In particular, prefix checkpointing must coexist correctly with the bound full-horizon accounting. This is an acknowledged implementation boundary, not a newly concealed recipe dependency. Framework/kernel identities, deterministic reduction behavior and production forward/backward/resume parity still need qualification before quality inspection.

The reduced-prefix exposure and complete-stage admission audit is separate coordinator work. This closure verifies that a reduced prefix cannot silently change the scientific clock; it does not certify that every affordable prefix is scientifically informative.

## A2 and R2-3: comparator and decision scope

A2 is fully specified as two untied pre-LayerNorm blocks: population variance, epsilon 1e-5, separate biased Q/K/V/output projections, two heads of width eight, scale `1/sqrt(8)`, symmetric `log(g)` bias with self-bias zero, all-slot stable row-softmax, 16→64→16 SiLU feed-forward layers and two residual additions. It has no dropout, mask, positional embedding, extra final normalization or across-record attention. Post-trunk FP32 computation and named initialization are common policy. The additional parameter count remains 6,560. This is explicitly an adaptation rather than a claim to reproduce the source paper's post-LayerNorm block.

The prospective utility interpretation now applies independently in each source. Each of O6–M256 and O6–A2 must have an estimated B15 gain at least +0.5 pp with a positive lower paired-family 95% bound for the specified quality trigger. For each contrast, the broader/tail conditions use B250/B2000 lower bounds above −1 pp and zero-B15 upper bound below +1 pp. The revision labels these as pointwise exploratory intervals conditional on the frozen fits/populations, not simultaneous, seed or support uncertainty. Complete profiles remain visible.

Only a source meeting both comparator profiles can activate its conditional-versus-static follow-up when conditioning is the named unresolved question. A one-source branch has two fit/projection tasks and at most two additional GPU-stage hours/six CPU-core hours; the two-source maximum remains four tasks and four additional GPU-stage hours/twelve CPU-core hours. Mixed-source findings do not permit pooling or winner substitution. The unspecified cheaper-at-equivalent-quality route is deferred, so no post-result choice of a favorable cost endpoint or B15 non-inferiority margin activates this branch.

These are the card's prospective research interpretations, not new portfolio-wide gates. Narrow intervals or a positive result are not prerequisites for preserving an informative negative or unresolved finding. A2/M256 remain short-horizon comparators if the conditional follow-up proceeds, so it cannot establish superiority over equally continued strong controls.

## What remains open, without reopening the design review

The operator formulas and source-valid failure construction are unchanged; the original independent derivation/checks continue to apply. Stable diffusion still gives no source-fidelity guarantee, and 32 internal slots still provide only one global F view.

Complete runtime cost is unmeasured under the now explicit mixed-precision, endpoint-reuse, refresh and deterministic policies. The revised memory discussion correctly distinguishes its 20K-endpoint example from the possible 32,768 unique endpoints of a full pair batch. Compiler/custom-backward work, input/graph residency, all six fits, full declared scoring and continuation work must fit their prospective envelopes. A shorter prefix increases remaining O6 continuation work and requires a fresh forecast within the same cap. None of those future measurements is replaced by this closure or the scalar checks.

The repaired initial O6/A2/M256 × two-source screen remains the preferred M3 option for an inference-architecture question. R1 remains a distinct reviewed graph-supervision alternative. Their budgets are alternatives inside the existing M3 envelope and aggregate 48 GPU-stage hours; this closure reserves no device or additional work.

Verification used standard-library scalar algebra, JSON/source inspection and metadata hashing with one worker, nice 19, accelerator invisibility, one-thread environment variables and a 384 MiB address-space limit. No GPU/MPS, corpus/model load, source-neighbor rebuild, protected outcome, queue/controller change, or child agent was used. Prior reviews and shared-root audits were preserved.
