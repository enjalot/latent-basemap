# S7D: finite-step effects and transfer between fixed training packs

**Scoped verdict: passed prospective scientific and source review.** The [proposal](../registrations/S7D-proposal-v1.json) adds useful evidence beyond gradient cosines and S7C common-scale responses. No material scientific objection remains. This review does not establish numerical success or allocate resources.

The complete comparison remains two sources × two dimensions × three saved states × 64 packs × three policies: **768 matched pack/state cells and 2,304 disposable AdamW steps**. It uses the same frozen S7B train/evaluation packs, checkpoint weights and optimizer states. There are no new packs, trajectories, quality profiles, step scales or coefficient choices. Each forward preserves the original 36,864 ordered endpoint occurrences. The new measurement is the finite loss on the training pack after each actual step.

## What the diagnostic distinguishes

For each component and policy, let `ell = grad L_train · delta`, `t = L_train(after) − L_train(before)`, and `f = L_fresh(after) − L_fresh(before)`. Then

`f = ell + (t − ell) + (f − t)`.

The source also forms **CROSS−OWN within each draw** before summarizing these quantities. That is the appropriate paired comparison. Its quantiles are not differences of marginal quantiles, and the three component quantiles need not add.

A negative first-order prediction with a positive finite training change demonstrates a reversal relative to that prediction in the actual native computation. The remainder includes finite-step nonlinearity and FP32 effects; it is neither a Hessian estimate nor unique evidence against the optimizer. A training improvement followed by fresh-pack deterioration establishes a sign difference between these two fixed samples. Both are draws from the same training law, may share identities by chance, and are not held-out development populations.

The central comparison is informative even if neither policy increases BASE absolutely: CROSS can produce a smaller improvement than OWN. Preserve absolute changes, paired costs, all components and sign frequencies. If the paired cost is already present on the training pack, transfer to a fresh pack alone is insufficient to explain it. If the pack-transfer term contributes most of the fresh difference, that describes this local comparison; it does not identify mediation of S7's full training or retrieval losses. Mixed patterns across packs and states should remain visible.

## Recipe and narrow source check

The loss, dot-product and norm functions match S7B after a harmless local function rename. Feature rounding, fixed owner radii, ordered occurrences, native AdamW settings, policy weights and clipping remain unchanged. All twelve checkpoint bindings and both sources' feature/frame bindings match the earlier registration. The saved S7B result, pack and progress bindings join exactly. This review read metadata and code, not the checkpoint or pack binaries.

The worker requires exact S7B training-before, fresh-before/fresh-after, gradient-dot-update, update-norm and preclip witnesses, and restores native parameters and optimizer state between branches. These are prospective validity checks, not completed findings or proof of every intermediate tensor's bit identity.

One narrow source issue was repaired before execution: the original resume path checked only a registration shared by both datasets. The revised path also requires the selected dataset, frozen packs and prior-result binding before reusing records. Reversing only this line reproduces the original source hash. The repair is recorded in [implementation proposal v2](S7D-implementation-proposal-v2.json); final worker SHA256 is `acb4255c1451f465ffb63004f20cb0a4b004ea1d62ca9e28153d1c271b6a9238`. No extra numerical experiment or control matrix is needed to close this source finding.

## Limits and investment judgment

This is an adaptive, descriptive diagnostic of fixed states. It cannot independently attribute effects to clipping, momentum, preconditioning, weight decay, optimizer history or precision. Across-state comparisons also change the model weights. Near-zero FP32 changes need their numerical scale disclosed. The algebraic decomposition is not itself a discovery; the new finite losses, their magnitudes and their matched differences are the evidence.

Equal contributions from sixteen owners do not estimate a uniform sample over all training rows. The registered 64-pack summaries and sign counts carry no confidence intervals or new advancement rule. No outcome establishes convergence, capacity limits, seam utility, retrieval improvement or promotion.

There are eight rather than five forwards per cell, with the same three gradient evaluations and three native steps. This supports the bounded work proposal, but is not an elapsed-time guarantee. The **600 GPU-stage / 1,200 all-in CPU-second upper bounds** remain manager-owned resource limits; F5 completeness reservations, the original deadline and total campaign ceilings stay intact. No automatic fit or tuning search follows.

Actual incremental reviewer CPU, including metadata publication and any failed checks, is charged once in [the accounting record](/data2/latent-basemap-research/seams-20261105/accounting/S7D-proposal-review-v1.json). Prior S7B/S7C work is excluded. Model/tool overhead and the final accounting-write tail remain unmetered.
