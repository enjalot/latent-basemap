# Card040 readiness — 2026-09-12 16:29 UTC

Root owns runtime, launch, scoring and audit; runner must not duplicate or edit.

Conditional release under the existing24h authority; no040GPU work yet. Isolated runtime4339ea4 is committed and pushed. Both20K FP32 readouts share131,266-parameter initialization, original300K rows/targets and inactive/active sampling stream. Only preactivation can promote; postactivation is the matched control. The original backbone remains frozen. No core edits.

CPU input identity/exclusion checks8/8; actual frozen-feature/zero-initializer and independent paired-CI/gate controls182/182. Both actual teacher paths, full-bank normalization, gradients, real64-update mid-step model/Adam/RNG twins, corruption negatives and unchanged frozen weights must pass onGPU before training. Measured optimizer/checkpoint preflight must fit both unchanged20K doses plus evaluation within1800s; each fit capped600s. All attempts charged to the one rolling ledger. Both GPU leases and hard window end apply; VRAM<30GiB/RSS<12GiB.

Consistent strictFP32/TF32-off256-row inference produces all five comparison coordinates; benchmark100K resident inputs includes output copy, one warm and five alternating passes. CPU scorer and independent auditor are frozen separately, with complete-reference tie-distance spots and all panel continuity/movement/paired-CI/gates. Original exposed engineering panel only; no fresh outcome or public promotion implied.

Queue:033→029retry→032retry→035→037conditional→034→038→040. CPU scoring follows each completed experiment independently. Failed scientific gates do not prevent the next independent card.
