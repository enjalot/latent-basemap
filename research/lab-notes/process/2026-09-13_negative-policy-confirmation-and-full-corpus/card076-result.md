# Card076: 4M transfer misses radius retention

4M neighborhood benefit transfers but original-parent radius retention fails.

Uniform-minus-ranked R_NX AUC +0.01320089, paired 95% CI [0.010818986476157255, 0.01568977349580059]. Overall gate False; failed checks ['vs_original_radius_loss_le01']. Independent numerical audit 1467 checks PASS. All original thresholds remain unchanged; no public replacement.

Radius Spearman: {'original': 0.642296984320277, 'ranked': 0.6282930372036248, 'uniform': 0.6273517685588625}. Equal-source B250: {'original': 0.7575648730491498, 'ranked': 0.7740907290938738, 'uniform': 0.77525809457256}. Guards are point margins, not confidence-bounded noninferiority. Policy includes sampling support, base-negative scaling, and RNG differences; no isolated mechanism claim.

Uniform radius minus original is -0.01494522, beyond the 0.01 loss margin. Ranked continuation already loses 0.01400395; this does not isolate the cause. Exclusive GPU occupancy 827.4303 seconds, below 2400-second cap.
