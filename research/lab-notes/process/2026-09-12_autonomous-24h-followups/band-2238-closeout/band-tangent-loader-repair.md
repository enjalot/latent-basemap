# Pending band tangent loader correction — 2026-09-12 22:36 UTC

No fullcloud tangent outcomes have been produced. The frozen Card040 legacy loader omits saved final_activation. Its use for the repaired blend would have loaded the Card019 leaky checkpoint as ReLU. Restore only the declared module (leaky slope 0.01), assert supported metadata, and verify every saved weight remains identical. The original frozen worktree remains unchanged.

A separate process importing the original Card019 activation-aware runtime generated outputs on 256 existing training rows and FP64 derivatives on eight. The corrected tangent loader matches teacher, leaky and blend outputs bitwise; repaired blend FP64 coordinates and full Jacobians also match bitwise. The uncorrected legacy loader fails the output comparison. All 98 tangent canary checks pass.

The completed Card032 full-corpus outputs used the original Card019 loader, as bound in its selection/runtime manifest; they are unaffected. No reference, query, checkpoint, metric, tolerance or research gate changed. Original tangent sources and releases are preserved under gsv:/data/latent-basemap/sandbox/overseer-codex/band-tangent-loader-preserved/. This is an execution repair before outcomes, not evidence for a model benefit.
