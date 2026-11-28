# P2 first-round execution clarifications after closure

Read [round1-closure.md](../../reviews/p2-anchor-attention/round1-closure.md) at 2026-10-30 04:24 UTC. R1–R6 are closed at design level. This note preserves all frozen artifacts and binds the listed minor execution conditions; it adds no fit or allocation.

- The two-fit, 0.70-hour chart slot is **OpenAlex only**: one A/full-chart and one B/full-chart fit, 65,536 committed updates each. MONET charts are unrun in this card.
- Continuation forecasts use actual retained prefix lengths and separate per-arm rates. If both OpenAlex prefixes stop at 81,920, continuing both to 650,874 plus two MONET 163,840 prefixes requires **1,465,588** remaining updates, or **150.78 updates/s** over 2.70 hours before the allowance. The 133.92 figure applies only to two completed 163,840 OpenAlex prefixes.
- After unequal termination, paired quality uses the **last common retained and qualified checkpoint**, not an arbitrary common event counter whose model states were not saved. Preserve both planned checkpoints. No unbudgeted deterministic reconstruction is implied.
- Event hashes bind endpoint IDs, labels, effective weights and, for charts, **requested chart IDs**. The frozen chart-mass distribution is the one induced by weighted eligible-edge selection followed by uniform selection among that edge's shared charts. Hash that distribution, source ordering and sampler implementation.
- The cost pilot's 0.15-hour sub-envelope is a hard charged stop, including slice probes, compilation/qualification, loader work, event hashing, transaction snapshots, state checks and failed attempts. If it cannot finish, admission is resource-limited. Predictive admission requires `1.20 * measured-time forecast <= remaining card allowance`; the 80% memory threshold uses available memory measured and timestamped at admission. All scientific-path overhead is timed, with FP32/no-TF32 and the registered accumulation/replay policy.

No GPU, corpus, checkpoint, graph or queue work was performed for this clarification.
