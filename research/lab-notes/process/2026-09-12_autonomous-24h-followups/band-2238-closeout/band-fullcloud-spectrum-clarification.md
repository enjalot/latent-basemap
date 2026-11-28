# Pre-output clarification of the encoder spectral reference

The original prose loosely called the encoder comparison a leading-d variance fraction. The implemented concentration reference is instead lambda1/(lambda1+...+lambda_d), the leading-axis fraction within the encoder's leading d-dimensional linear subspace. These are different quantities.

Keep the original concentration_excess formula and all three declared paired contrasts unchanged: map largest-eigenvalue/trace minus that leading-subspace concentration. It remains a descriptive comparison, not an isometry target or a fraction of distortion caused by the network. Also report the originally described retained-variance fraction, (lambda1+...+lambda_d)/total_trace, separately, with independent SVD verification. Neither is an intrinsic-dimension estimate.

This clarification and extra descriptive field precede fullcloud outcomes;035 projection is still pending. Original source and releases are preserved. Query selection, neighborhoods, models, original metrics/contrasts/bootstrap and CPU/resource caps stay unchanged. Zero encoder variance leaves both ratios undefined with coverage counts. No quality gate is added or relaxed.
