# S7D: the CROSS base-cost tradeoff is already present on training packs

CROSS improves BASE on its own training pack in every measured step. Nevertheless, it improves training BASE less than OWN in **750 of 768** matched comparisons, and its mean relative cost is positive in all twelve source/dimension/state cells. The fresh-pack comparison also has twelve positive mean relative costs. Sampling transfer alone therefore cannot explain this local tradeoff.

The new finite training losses resolve an uncertainty left by [S7B](S7B-learning.md). They do not identify why the full [S7 trajectories](S7-learning.md) lost retrieval quality, and they do not select a learning rate, scale or coefficient.

## What changed and what was measured

The [registered S7D diagnostic](../registrations/S7D-v1.json) reused the complete S7B roster: OpenAlex and MONET; 2D and 3D; the frozen parent plus OWN and CROSS endpoints; the same 64 training/evaluation pack pairs. Every policy began from the same native model and AdamW state within a cell. The policies were BASE, 80% BASE + 20% OWN_ADDED, and 80% BASE + 20% CROSS_ADDED, with the original clip limit.

That is **768 pack/state cells and 2,304 disposable restored steps**. The added measurement was all three component losses on the *same training pack after the step*. Before losses, fresh-after losses, gradient-dot-update, update-norm and preclip witnesses agree exactly with S7B. There are no new packs, trained trajectories, ranks or query-quality outcomes.

For a component, write ell = grad L_train · delta, t = L_train(after) − L_train(before), and f = L_fresh(after) − L_fresh(before). The recorded identity is:

**f = ell + (t − ell) + (f − t).**

The finite-training remainder includes nonlinearity and native FP32 effects. The pack-transfer difference compares two draws from the same training law, not held-out datasets. The identity itself is bookkeeping; the new finite loss changes supply the evidence.

## Does the actual CROSS step reverse absolute BASE descent?

No such reversal occurs at the measured endpoints. All 768 CROSS first-order BASE predictions and all 768 actual training BASE changes are negative. The same is true for BASE-only and OWN policies. The finite-training remainder is positive in every BASE observation, so the first-order calculation overstates the improvement, but it never changes the absolute BASE sign here.

Fresh BASE rises in **536/768 CROSS steps**, versus **297/768 OWN** and **129/768 BASE-only** steps. In every policy and pack, fresh BASE improves less than training BASE. This difference is not unique to CROSS.

The table shows CROSS absolute changes. Values are **loss units × 10⁻³**, not percentage points. PARENT, OWN and CROSS name the saved state; the measured policy in every row is CROSS_MIX.

| Source | Dimension | Saved state | Mean training BASE change | Mean fresh BASE change | Fresh rises |
|---|---:|---|---:|---:|---:|
| OpenAlex | 2 | PARENT | -7.1856 | +0.5794 | 50/64 |
| OpenAlex | 2 | OWN | -8.2346 | -0.0938 | 27/64 |
| OpenAlex | 2 | CROSS | -8.4434 | -0.3488 | 21/64 |
| OpenAlex | 3 | PARENT | -4.4788 | +0.2571 | 59/64 |
| OpenAlex | 3 | OWN | -5.1094 | +0.7372 | 64/64 |
| OpenAlex | 3 | CROSS | -6.3629 | -0.3407 | 5/64 |
| MONET | 2 | PARENT | -3.5447 | +0.7848 | 62/64 |
| MONET | 2 | OWN | -3.4608 | +1.8629 | 64/64 |
| MONET | 2 | CROSS | -6.1466 | +0.1233 | 39/64 |
| MONET | 3 | PARENT | -3.2875 | +0.2948 | 50/64 |
| MONET | 3 | OWN | -1.6881 | +2.4970 | 64/64 |
| MONET | 3 | CROSS | -4.4786 | -0.0122 | 31/64 |

These 768 observations reuse packs across states and dimensions. They are roster counts, not 768 independent trained models or an estimated unseen-data failure rate. Training and fresh packs may share identities by chance.

## Is the relative CROSS cost only a fresh-pack effect?

No. The mean CROSS-minus-OWN BASE change is positive on both training and fresh packs in **all twelve cells**. Positive training contrasts occur in 750/768 draws, and positive fresh contrasts in 752/768. A positive contrast means CROSS achieves less BASE improvement than OWN; it does not require either policy to increase BASE absolutely.

Each entry below is **mean [empirical p05, p95]**, again in loss units × 10⁻³. These are distributions across the 64 paired packs, **not confidence intervals**. The sign count makes exceptions explicit.

| Source | Dimension | Saved state | Training CROSS−OWN | Positive | Fresh CROSS−OWN | Positive |
|---|---:|---|---:|---:|---:|---:|
| OpenAlex | 2 | PARENT | +0.7627 [+0.0951, +1.7257] | 64/64 | +0.1413 [-0.1069, +0.4213] | 52/64 |
| OpenAlex | 2 | OWN | +0.5497 [+0.0900, +1.0896] | 63/64 | +0.4311 [+0.0516, +0.8705] | 64/64 |
| OpenAlex | 2 | CROSS | +1.4459 [+0.1908, +2.8889] | 64/64 | +0.5928 [+0.1888, +1.1119] | 63/64 |
| OpenAlex | 3 | PARENT | +0.2384 [+0.1028, +0.3884] | 63/64 | +0.2332 [+0.0476, +0.4394] | 63/64 |
| OpenAlex | 3 | OWN | +0.7537 [+0.5664, +0.9263] | 64/64 | +0.7639 [+0.5074, +1.0044] | 64/64 |
| OpenAlex | 3 | CROSS | +1.0195 [+0.6859, +1.7644] | 64/64 | +0.8411 [+0.6304, +1.1285] | 64/64 |
| MONET | 2 | PARENT | +1.7716 [+1.2632, +2.4613] | 64/64 | +0.4553 [+0.1734, +0.7836] | 64/64 |
| MONET | 2 | OWN | +2.3094 [+1.9049, +2.8371] | 64/64 | +1.8057 [+1.3253, +2.3765] | 64/64 |
| MONET | 2 | CROSS | +0.3204 [-0.6105, +0.7443] | 48/64 | +0.5418 [+0.2661, +0.8117] | 64/64 |
| MONET | 3 | PARENT | +0.5967 [+0.3427, +0.8548] | 64/64 | +0.3958 [+0.1167, +0.7358] | 62/64 |
| MONET | 3 | OWN | +2.3738 [+2.0409, +2.7701] | 64/64 | +2.3875 [+1.9392, +2.9397] | 64/64 |
| MONET | 3 | CROSS | +0.7977 [+0.6455, +0.9545] | 64/64 | +0.7984 [+0.6119, +0.9907] | 64/64 |

Fresh transfer *reduces* the mean relative cost in eight cells and increases it in four. Thus a universal story in which fresh-pack transfer creates or amplifies the relative cost is also unsupported.

This is a cost of the particular native policy alternative, not proof that the objectives are irreconcilable: CROSS still reduces training BASE and usually reduces its added loss at the same time.

## Can the finite step reverse the relative first-order ranking?

Yes, at the mean level in two MONET cells, with very different pack behavior:

- **2D, CROSS state:** relative first-order mean **−0.0865 × 10⁻³**, but finite training cost **+0.3204 × 10⁻³**; relative finite remainder **+0.4069 × 10⁻³**. The first-order *median is already positive* (**+0.5318 × 10⁻³**). Only **2/64** packs change from a negative relative linear prediction to a positive finite cost; 16/64 still favor CROSS on finite training BASE. A mean reversal is not a typical-pack reversal.
- **3D, PARENT state:** relative first-order mean **−0.0309 × 10⁻³**, finite training cost **+0.5967 × 10⁻³**, and relative remainder **+0.6276 × 10⁻³**. Here **42/64** packs show that relative sign reversal.

These are reversals of **CROSS versus OWN**, not reversals from absolute BASE descent to ascent. They show why gradient cosines or a first-order dot product cannot replace the actual native-step comparison. They do not isolate curvature, optimizer history, preconditioning or numerical precision.

Current-step clipping is not necessary for the relative BASE cost: all three policies are unclipped in OpenAlex 3D PARENT/OWN and MONET 3D OWN/CROSS, yet both training and fresh mean costs remain positive. This is not a causal estimate of changing the clipping limit.

## What do the other components say?

CROSS beats OWN on the CROSS_ADDED component in **all 768 training and all 768 fresh paired comparisons**. Absolute improvement is less uniform. For example, at OpenAlex 3D/CROSS, the CROSS policy's fresh CROSS_ADDED mean rises by **+0.7999 × 10⁻³**, while still beating OWN by **−8.2324 × 10⁻³**. Relative advantage is not absolute improvement.

The full component roster is retained. Here, “improves” means a strictly negative absolute component change:

| Step policy | Evaluated component | Training improves | Training ties | Fresh improves |
|---|---|---:|---:|---:|
| BASE | BASE | 768/768 | 0 | 639/768 |
| BASE | OWN_ADDED | 282/768 | 0 | 290/768 |
| BASE | CROSS_ADDED | 162/768 | 0 | 162/768 |
| OWN_MIX | BASE | 768/768 | 0 | 471/768 |
| OWN_MIX | OWN_ADDED | 760/768 | 0 | 589/768 |
| OWN_MIX | CROSS_ADDED | 449/768 | 1 | 379/768 |
| CROSS_MIX | BASE | 768/768 | 0 | 232/768 |
| CROSS_MIX | OWN_ADDED | 755/768 | 0 | 637/768 |
| CROSS_MIX | CROSS_ADDED | 755/768 | 0 | 660/768 |

No values are undefined in these recorded component/metric summaries. The absence of absolute BASE reversal must not be generalized to the added components: some do reverse or worsen. Nor is there a fixed zero-sum partition—CROSS can help both added components. The OWN/CROSS comparison retains the changed relationship, weight and distance bundle; it is not a pure ownership-bit intervention.

## What is learned, and what remains open?

The narrow explanation is stronger now: **the relative BASE cost exists before moving to the fresh pack**. The extra evaluation pack changes its magnitude and sometimes its absolute sign, but does not create the tradeoff from nothing. Finite response matters for relative policy ranking in specific cells. This is evidence about the actual local objective/optimizer combination at fixed states.

It is not a causal mediation analysis of S7's long-run contraction, distortion or retrieval losses. Parameters and optimizer histories differ between saved states; neither is independently manipulated. One native endpoint also says nothing about the entire path between endpoints or eventual convergence. The question was chosen after S7/S7B/S7C, so these fixed observations are not independent confirmation.

[S7C](S7C-learning.md) tested common coordinate scaling, which preserves exact-real ranks. S7D tests nonuniform parameter updates. Combining them does not identify a scalar scale cause for rank loss. The persistent unseen-placement problem still requires application evidence: overview usefulness, local/global ordering, density behavior and continuity cannot be inferred from these training losses.

No automatic learning-rate, scale or coefficient recommendation follows. The next investment decision should use the already running genuine learned-scale comparison and its registered utility/overview tradeoffs. Further scalar optimizer diagnostics alone will not resolve the representational and objective alternatives.

## Evidence, certainty and cost

The [analysis record](../reviews/S7D-outcomes-analysis-v1.json) binds both complete probes, all raw per-pack JSON, summaries, receipts and exact source snapshots. It preserves all three components, all five decomposition metrics, sign counts, medians and empirical p05/p95. The raw audit independently reconstructed **720 univariate summary blocks**; the largest mean difference from summation order was 2.08 × 10⁻¹⁷. The identity residual was at most 8.67 × 10⁻¹⁹ per policy. These numerical consistency checks establish validity within the stated scope, not scientific utility.

The two probes and two summaries cost **114.044849 occupied GPU-stage seconds and 116.696554 CPU seconds**, already charged by their job receipts. Preparation, review, figure production and manager publication are separate. This learning record is authored from independently inspected saved evidence; **manager adoption of its interpretation is separate**.


## Separate manager adoption

The manager independently reconstructed the displayed absolute and paired tables, full-component sign totals, relative-reversal exceptions and unclipped-cell claims from raw before/after losses, and visually inspected both figures. The [adoption record](../reviews/S7D-manager-claims-review-v1.json) preserves the scope.

**Validity:** all registered cells completed, with native S7B witnesses retained. **Mechanism:** the local relative BASE cost exists on the training packs; fresh-pack transfer changes its size and is necessary for the observed absolute BASE sign changes. **Utility:** no new unseen-query or retrieval outcome was measured. **Promotion:** none follows from these local loss measurements.

![Absolute training and fresh-pack response](../figures/s7d-training-versus-fresh.png)

![Relative BASE cost](../figures/s7d-relative-base-cost.png)
