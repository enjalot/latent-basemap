# Card040 execution repair before any training

Original bank stage stopped after 2.82065s because the frozen legacy ParametricUMAP loader ignored the continuation checkpoint's saved final_activation. It constructed ReLU for a checkpoint explicitly declaring leaky_relu_slope_0p01. The existing assertion caught this before bank outputs or training. Total first-attempt occupancy2.82594s remains charged.

New detached card040-retry-code preserves the original worktree used by other diagnostics. Its helper asserts the saved activation metadata and explicitly restores LeakyReLU(.01), with every weight tensor unchanged. Teacher remains ReLU; the separate fixed inference slope.0001 and mixturealpha.01 remain unchanged. The repair restores the already registered teacher target, not a new scientific setting. Compare actual CPU forwards against Card019's own activation-aware runtime before release. Original release/scorer/canary/execution/log/ledger preserved. Existing1800s card and600s arm caps remain binding, first attempt included.

Retry follows active049, before051;051's ready timer was paused during CPU repair to prevent a launch race. No active049 files or GPU jobs changed. Root owns the retry and scoring.
