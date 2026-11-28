# Band investigation: population checks and one exact model failure

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/`.

The fixed uniform2048-query panel gives nearly identical B250 for6M and12M PCA2D heads (.77829/.77894). Their3D twins gain1.37/1.57percentage points atB250 and3.74/4.79points atB15. This is a more representative contrast than the earlier selected band panel; training support and recipes differ, so headsize alone is not isolated.

The fixed200K-row six-head survey finds a modest change in typical2D elongation from6M to12M, without uniformly better extreme tails. Sampled-reference probe support is unstable across five independent200K draws. The original detector is unsuitable as a direct band prevalence estimate. Encoder graph cuts often isolate tiny groups; raw cut counts do not establish semantic indecision.

A separate88-row exact-coordinate pile in the12M PCA2D head has a concrete cause: all final2048 hidden ReLU units are inactive. Distinct raw/PCA/affine states collapse at that activation to the output bias. CPUFP32,FP64 and batch controls reproduce it; all88 input Jacobians are exactlyzero. Seven rows belong to the12M training draw. This local failure does not establish the training cause or irreversible network death.

The fixed gym connector differs: all96 core/flank rows retain active neurons and rank-two derivatives. Dead activations therefore do not explain that visible band. A targeted activation repair pilot is being prepared separately from the broader support/topology investigation.

- [Six-head survey](survey-six-v1/report.md)
- [Uniform quality and reference-coverage panel](uniform-panel-v1/report.md)
- [Exact pile mechanism and gym control](pile-audit-v1/report.md)

Reports retain sampling qualifications, independent audits and artifact manifests. Full numerical arrays remain at the GSV asset path. No new GPU time was used for these audits.
