# F5: the intended teacher frame was not implemented

The frame concern is confirmed. H29 was fitted from **already displayed fine coordinates to already displayed parent coordinates**. Executed F5 applied H29 directly to raw fine insertion coordinates, called that output native-parent coordinates, and applied the parent display transform again. This is a material implementation failure of the registered scientific comparison. It does not reject sharing or hierarchy.

The inherited source is explicit: `hierarchical_frames.py` lines169–180 constructs the two displayed training layouts; line200 fits H29 between them; line210 saves only that transform. The executed F5 target-producer snapshots contain the incorrect chain at `multiscale.py` lines107–108. The intended row-vector composition is

[
T_{64\to16}=C_{16}^{-1}\circ H_{29}\circ F_{64}.
]

Here F is the old fine display transform and C is the old parent display transform. The saved H29 artifact alone is not T.

A small saved-coordinate witness covered the first two native alignment rows in each of64 children,128 rows per source. Current-versus-intended displayed-coordinate distances averaged **0.294 OpenAlex /0.102 MONET root RMS**, with maxima1.259/0.343. These are source-domain witnesses, not new retrieval outcomes or population estimates. The full affine composition matched sequential FP64 native coordinates within2.84e−14 and their common display within4.45e−15.

Two details matter in the repair. The old fine and parent display matrices include reflections; the faithful composite can therefore have determinant−1 even though H29 itself is proper. Forcing a proper composite would change the inherited transformation. Also, H29 originally consumed FP32-rounded old fine displays. Removing that intermediate rounding changed this witness by as much as4.55e−7; algebraic equivalence is not old-byte equivalence.

The preferred prospective arithmetic is raw fine insertion FP32 → old fine display in FP64 → FP32 → H29 in FP64 → inverse parent display in FP64 → native-parent label FP32. Both levels then use the common parent display in FP64 with a final FP32 cast. This preserves the inherited H29 input domain and old fine-display rounding while explicitly adding the parent-label/final-display rounding. This review has not executed a repair implementation.

The impact extends to **all five student arms and both levels**. The target builder pools coarse and fine labels to calculate each parent's common mean and RMS. Correcting the fine frame changes those normalized targets and loss scaling; existing student fits cannot generally be fixed by relabeling their display outputs. Preserve the complete sharing comparison under a new corrected identity, with the same events, horizons, controls, roles and consumers.

All old artifacts and paid costs remain. Their scalar quality records describe the functions that actually ran, but the provisional fine-teacher conclusions do not establish the utility of the intended aligned fine teacher. Coarse-teacher profiles can be reused only after exact corrected-coordinate/role identity is established. Corrected fine profiles should be rerun; exact-real within-child rank invariance is not a claim of FP32 rank parity. Rounded old outputs should not be inverted and called exact native targets.

No GPU, fit, placement inference, rank computation or protected data was used here. Only source/metadata and the authorized small saved-transform/native-coordinate witness were inspected. The companion JSON retains exact source bindings, selected witness identities and arithmetic. One accounting record includes the previously uncharged0.326830698CPU seconds of provisional F5 inspection plus this investigation and publication; it excludes producer job costs and discloses unmetered overhead.

**Disposition:** intended F5 conclusions remain unresolved until the complete repair. The architecture question remains scientifically open.
