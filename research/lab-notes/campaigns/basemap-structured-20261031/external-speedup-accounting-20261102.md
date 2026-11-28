# Accounting for the P3 and M3 speedup contributions

The other agent’s speedups were adopted and qualified inside the campaign. Their original sandbox costs have a separate accounting limitation: the saved benchmarks measure inner loops, while the notes estimate about **20 minutes for P3** and **25 minutes for M3** of shared GPU time. They do not include complete process CPU or GPU-stage receipts.

The [P3 owner note](owner-p3-speedup-20261101.md) and [M3 owner note](owner-m3-speedup-20261102.md) remain the sources for those estimates. The [evidence record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/external-speedup-cost-evidence-v1.json) binds the inspected notes, benchmark source, JSON results and logs. Adding recorded timing windows cannot recover an exact bill: some summaries describe stages or repeat the same measurements, while setup, failed work and complete process lifetimes are not metered there.

The existing forecasts retain **1,500 seconds for P3 and 1,800 seconds for M3**, for both GPU and CPU, as separate allowances. These are not newly spent hours, measured totals, or proven upper bounds. They are not released by this inspection. Campaign task receipts remain charged once, including failures; the reported overlap does not justify subtracting time from those receipts or creating another measured charge.

This resolves how the uncertainty is presented, while exact sandbox accounting remains unresolved. The final resource account must show measured campaign work, historical conservative charges, these external estimates and holds, and unknown inherited costs separately. It must also state that the owner benchmarks ran with shared GPU occupancy; the campaign’s later qualified production timings are the basis for admitted fits.

No experiment, endpoint, resource ceiling or scientific conclusion changed. The complete campaign resource audit is still pending.
