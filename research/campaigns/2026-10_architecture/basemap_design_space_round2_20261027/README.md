# Basemap Design Space — round 2 execution

This is the owner-authorized continuation of the original Basemap Design Space campaign. The original November 3 deadline and aggregate 60 GPU-stage-hour, 1,200 CPU-core-hour and 35 GiB ceilings remain binding. Phase 1 costs remain charged separately. No replication or confirmation phase is admitted.

Stable entry: `/home/enjalot/code/latent-labs/research/campaigns/basemap-design-space/README.md`.
Artifacts: `/data2/latent-basemap-research/basemap-design-space-20261027/round2/`.

`basemap-design-space-round2.service` runs the durable dependency queue. Numerical jobs must have an immutable registration, specification, source bindings, declared outputs and a bounded CPU/RAM/GPU/disk reservation. The scheduler checks original deadline, aggregate spending, combined retained footprint, both data free-space floors, other GPU owners and the legacy/OFD leases before launch. CPU jobs proceed independently of unrelated GPU work.

Inspect without changing state:

```sh
systemctl --user status basemap-design-space-round2.service
cat /data2/latent-basemap-research/basemap-design-space-20261027/round2/status.json
```

`jobs/ID/receipt.json` is the terminal accounting record. `state.json` holds process identities and active reservations; `fits/*/latest.pt` retains numeric restart state. A missing receipt with dead process identities requires explicit recovery review; it is not automatically considered complete. The controller refuses to reopen after `reports/round2-closeout-v1.json` exists.

Each changed hypothesis or repair receives a new identity. Do not edit registered Python sources or JSON contracts. Add a new module/registration and preserve the original failed or superseded receipt. No numerical run may be launched outside the campaign scheduler.

The four independent directions are teacher/global placement (`teacher_targets_v2`, `students`, `stitch_proxy`), propagation target construction and fitting (`propagation_targets`, `propagation_extension`, `students`, `propagation_feasibility`), hard-anchored arrivals (`growth_prepare`, `growth_prepare_v2`, `growth_cached`, `growth`), and actual compressed serving (`serving`, `serving_probe`, `serving_latency`). Shared source roles and truth are constructed by `substrate`, `panels` and `relations`.

`synthesis_v2` preserves original gate decisions, reports both development reference populations, and labels the larger-family sensitivity intervals separately. `teacher_truth_scope` verifies that local and global teacher B15 share complete source truth; this later audit supersedes the conservative pre-audit truth warning in synthesis. `publication_v2` creates figures with plotted data and per-question/per-dataset result pages after all required experiments complete. `evidence_audit` is admitted at closeout after explicit operational dispositions exist.

The existing predecessor fresh numerical outcomes and sealed reserve must remain unopened. Existing source graphs and embeddings are allowed; new collection and GraphMAE/new relationships remain excluded. Historical construction costs are recorded separately and must not be treated as free or added twice to an overlapping lifetime total.

## Completed round

Closed2026-10-27T20:36:33Z after all registered experiments and admitted diagnostics. The own systemd service is stopped/disabled and protected by the immutable closeout guard. Do not reuse these experiment IDs for changed hypotheses. [Scientific entry](/home/enjalot/code/latent-labs/research/campaigns/basemap-design-space/round2/README.md) and [verified closure](/data2/latent-basemap-research/basemap-design-space-20261027/round2/reports/round2-closeout-v1.json) contain the final dispositions, artifact identities and resource totals.
