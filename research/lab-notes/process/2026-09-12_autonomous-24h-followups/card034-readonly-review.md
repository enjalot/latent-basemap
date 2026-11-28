# Card034 queued-implementation read-only audit (SB/card034-code @ a22b159)

**Reviewer:** basemap-runner (read-only). No GPU run, no edits to that worktree / OC scorers / releases, no
card launched or scored. Only tiny isolated CPU math checks (below) were run. Audited engine, trainer, device
canary, preflight, resume + completion validator against `card034-grouped-relative-objective.md` and the
readiness. Focus: concrete correctness/accounting issues NOT covered by the current CPU canaries.

## Confirmations (structurally correct)
- **Real 9:1 exposure.** Every successful step contributes P positives + 9·P noise, so BOTH attempted and
  successful exposure are exactly 9:1 in RATIO by construction. The honest attempted-vs-successful difference
  is in COUNTS after AMP skips (root records both `attempted_probes` and `exposure_probes`; the validator
  requires `noise_per_pos==9` in both, with ID digests). No dedup reduces noise; a noise draw equal to the
  positive tail j is retained as noise per protocol.
- **Successful positive-LR dose.** `success` increments only when `scaler.get_scale() >= prev` — reliable,
  because an AMP-overflow skip strictly multiplies the scale by the <1 backoff (get_scale() < prev), while a
  real step keeps or grows it. LR is constant .001 with `warmup_steps=0` ⇒ every non-skipped step is
  positive-LR. Loop halts at `success == DOSE`; no off-by-one ⇒ exactly 60,000 successful updates.
- **AMP/scalar resume.** `restore()` deep-validates BEFORE any load, then restores model/opt/scaler/scalar/
  sampler/RNG; a missing/nonfinite scalar is rejected; `_consec_bad` IS restored from `consecutive_bad` (so
  the bounded-failure counter survives a resume — no evasion across resume boundaries). Wrong seed/coeff/
  objective identity drift each reject before restore (canary: 3 rejects × 3 arms).
- **Completion.** `strict_validate_arm` loads the actual endpoint + snapshots + all step/epoch ckpts, deep-
  validates Adam moments↔parameter shapes/step counter, scaler/RNG/sampler, endpoint==60K snapshot, and both
  9:1 probe sets; no manifest-only completion.

## Findings not covered by current canaries

### F1 — the bounded-failure raise (`MAX_CONSEC_BAD=300`) is UNTESTED (coverage gap)
`engine._bad()` raises after 300 consecutive nonfinite/AMP-skipped steps — the card's "canary failure
controls" concern — but no canary/selftest injects persistent nonfinite to verify the raise fires at the
threshold, nor that a coherent checkpoint is preserved when it does. The only related guard is the preflight's
separate `assert nonfinite_skips < 300`. Low blast radius (simple mechanism; the cost cap + deadline also
bound total time), but it is a genuine untested control. **Recommend** a tiny CPU/device test: monkeypatch the
loss/forward to nonfinite and assert `RuntimeError` at the threshold with the last checkpoint intact.

### F2 — the 16779.5× InfoNCE coefficient is effectively INERT on the trajectory under AdamW (verified)
Tiny CPU checks: a representative grouped_infonce loss ≈ 1.40; ×coeff ≈ 2.35e4. And an AdamW update with
gradient `g` vs `coeff·g` gives ratio **1.000015** — i.e., the constant coefficient cancels in `m/√v` (only
the `eps` term and the pre-warm transient survive). Consequences:
- **Reassuring for the science:** grouped_infonce's parameter trajectory is essentially independent of the
  coefficient's value under Adam, so the InfoNCE-vs-{UMAP,NCE} comparison is driven by the objective FORM, and
  a calibration error would not change conclusions. This is consistent with root's disclosure ("matches
  initial model-gradient scale, NOT later gradients; not tuned against quality") — but worth stating plainly:
  the calibrated coefficient does not materially shape the result beyond the first steps.
- **Device-runtime watch (F3).**

### F3 — grouped_infonce cost admission hinges on capturing the initial AMP-scale backoff
Because ×coeff makes the loss ~2.4e4, the AMP-scaled backward is ~1.5e9 ≫ fp16 max (65504), so the GradScaler
must back its scale down over the first several steps → a burst of initial AMP skips for grouped_infonce (a
few, self-correcting; bounded by F1's 300). This raises grouped_infonce's early attempted:successful ratio.
The preflight measures EACH arm over fresh 1K+3K windows starting at step 0, so the initial-skip transient IS
inside the measured window and the slowest-arm admission is conservative — **the accounting is sound**, but
confirm on-device that grouped_infonce reaches 60K without excessive steady-state skipping (the measured
per_step already reflects it; if steady-state skips are non-trivial the preflight will inflate per_arm and the
7200s/1800s gate will catch it — no dose truncation path exists, correct).

### F4 — wrong-DATA resume rejection not specifically exercised (minor)
The canary rejects wrong seed/coeff/objective (identity drift). It does not add a case for a substrate/graph
hash mismatch. The identity binds `substrate_sha256`/`graph_sha256`, so a data-hash drift rejects via the same
guard — same code path, so low risk — but a dedicated case would make the "wrong data rejects before restore"
claim directly tested rather than inferred.

### F5 — bitwise GPU resume determinism is a device property (not CPU-verifiable)
Mid-epoch and epoch-boundary bitwise resume equality depends on deterministic fp16 matmul + faithful scaler
restore on the device. For this small residual-bottleneck MLP (matmuls only, no cuDNN conv) that is typically
bitwise-stable, and the device canary is the correct gate; noted only because the CPU selftests cannot cover
it and the release rests on the device canary actually passing.

## Verdict
Implementation is careful and the requested invariants (9:1 exposure, successful-dose counting, AMP/scalar
resume, identity-based rejection, deep completion validation, fail-closed cost admission with no dose
truncation) are correct as written. No blocking correctness defect found. Before release I would (1) add a
bounded-failure test (F1), (2) record in the result that the InfoNCE coefficient is Adam-inert beyond
initialization (F2, verified), and (3) confirm on-device that grouped_infonce's AMP-skip transient (F3) leaves
it inside the per-arm cap. F4/F5 are optional hardening / device-gate notes. These are engineering-review
findings on the queued code, not research results; the device resume/exposure/cost gates still run under root.

---

## Corrections (2026-09-12, from root feedback; original audit preserved above)

Root reviewed this report; three of my findings were over-stated. Corrected:

- **F1/F4 now covered.** Root added queued device controls plus a CPU fault-path test (PASS, 8 checks) that
  exercise the bounded-failure raise and the wrong-data/identity rejection. My F1 "untested" gap and F4 note
  are resolved; no further action.

- **F2 — RETRACT the "coefficient is Adam-inert / trajectory-independent" claim.** My CPU check was a single
  clipping-free AdamW comparison; one step (or a clip-free trajectory) does NOT establish multiplier-invariant
  TRAINING with `clip_grad_norm=1`, the `eps` term, AMP, and skipped exposure all present. Grad-norm clipping
  is not scale-invariant — a coefficient-scaled gradient whose pre-clip norm exceeds 1 is capped, so the
  coefficient changes which steps clip and the effective update. Root's actual CPU AdamW+clip1 counterexample
  (`card034-prelaunch-hardening-cpu.json`) gives an endpoint **L2 difference 0.03280 over 40 steps** between
  coefficient scalings. That is a toy counterexample, not a Card034 result — but it refutes my inference. So
  the calibrated coefficient CAN materially affect the trajectory under the real recipe; it is not inert, and
  my "reassuring: comparison independent of coefficient" statement is withdrawn. (Root's disclosure that the
  coefficient matches init gradient scale, not later gradients, stands; its later effect is nonzero, not null.)

- **F3 — WITHDRAW the gradient-overflow inference.** `loss × AMP_scale > 65504` does NOT by itself establish
  fp16 gradient overflow: the loss magnitude is not the gradient magnitude, and backward gradients can be
  small under a large loss. I conflated the two. Whether grouped_infonce induces AMP-scale backoff / skips is
  a hypothesis to confirm from ACTUAL device observations (the preflight's measured per-arm rate), not
  something established by the loss-magnitude arithmetic. The cost-admission accounting point (per-arm rate
  measured from step 0 is conservative) stands independently of any overflow claim.

- **F5 — call the architecture only what the source verifies.** I characterized the model as a
  "residual-bottleneck MLP (matmuls only, no cuDNN conv), typically bitwise-stable." I did not verify the op
  composition from the MLP source; that "matmuls only / no conv / bitwise-stable" assertion is withdrawn. It
  is the configured `residual_bottleneck` architecture; bitwise resume equality is a device property to be
  established by the device canary, with no claim from me about which kernels it uses.

Net: no blocking correctness defect was found; F1/F4 are resolved by root's added controls; F2/F3/F5 are
corrected as above. Read-only throughout — no runtime, scorer, or release edits. Root is restoring the
hardened release.

### Root clarification — 2026-09-12T19:26:59.201422+00:00
The coefficient can affect a clipped/mixed-precision Adam trajectory. Its actual effect in Card034 remains unmeasured; the phrase "its later effect is nonzero" in the reviewer addendum should not be read as an observed Card034 result. Even a successful outcome would support this calibrated recipe, not isolate loss form independently of coefficient and optimizer interactions.
