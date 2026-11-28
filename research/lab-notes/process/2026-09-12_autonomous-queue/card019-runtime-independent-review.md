# Card019 read-only admission review

The final activation intervention, original PCA contract, and matched optimizer setup are consistent with the design. `final_activation` is a fixed enum with slope 0.01 in the LeakyReLU branch; its identity survives model save/load and resumable checkpoint config. Original checkpoints default to ReLU. The stateless activation preserves parameter names/shapes and the CPU canary verifies initialization parity. LR is explicitly reset to 1e-4 after loading the old checkpoint. Both arms start from the same original parameter dictionary, with fresh optimizers and equal successful-update dose.

Training inputs correctly begin from original raw fp16 full-D rows, cast to fp32, apply the original mean/components, normalize after PCA, and then store fp16. This avoids applying PCA to the differently normalized Card013 training substrate. The original graph and row order are retained. The frozen pile has zero overlap with these update rows, but 7/88 pile rows occurred in original 12M pretraining; the pile is not wholly unseen in that stronger sense.

The GPU canary code uses a genuine step-120 checkpoint during a 240-step run and checks resumed/uninterrupted final state equality. Its wrong-activation negative bypasses the generic admission identity intentionally, so it specifically tests the activation guard. This review read the code; it did not execute GPU work.

The external launcher holds both GPU locks and sets MemoryMax=48G. Before release, parent was asked to harden the final validator in three concrete places:

- Bind the actual recorded `warm_parameter_sha` to the original model's parameter-order bytes and require equality between both arms. Comparing only the declared named-state hash does not independently confirm the applied warm start.
- Check each resumable step checkpoint's model tensors are finite, have the same state hash as its corresponding inference snapshot, and are fresh relative to admission. The reviewed validator checks checkpoint metadata but not its model payload.
- Enforce the recorded `peak_allocated_gib < 30` resource limit. This is allocation in the process, not total device occupancy, so the GPU canary/preflight remains needed.

No blocker was found in the mechanism or input contract. These validator issues were reported to parent for its runtime edits. The CPU scorer and its immutable gates are complete separately in `card019-pile-metrics/completion.json`; all 25 metric canaries pass, including the original expected B15 = 0.16653605015673986.

This targeted test does not establish a general band cause or global prevalence. Replacing the dead final activation guarantees a nonzero negative-side derivative at that activation, not useful neighborhood recovery: tie-aware retrieval and the independent broader quality guards remain the outcomes.
