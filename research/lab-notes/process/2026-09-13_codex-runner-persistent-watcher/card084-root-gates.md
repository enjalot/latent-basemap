# Card084 frozen quality rules before calibration/training

Two prespecified60K original023 continuations: quadratic and pseudo_huber, both using081uniform's both-on recipe. Single-seed development on the existing250K reference/10800 queries/1800 panel. No new metric bundle or query choice.

For EACH treatment, AUC gain>=.005 versus081uniform AND paired97.5% interval lower>0 (two-comparison Bonferroni safeguard; 2000 within-source paired panel bootstrap samples,seed84084). All point guards versus BOTH081uniform and original023: AUC loss<=.005; B250/B2000 equal9 loss<=.005, each source<=.01; sparse deciles8-10 pooled<=.005 and each<=.01; T15/C15 loss<=.005; local-radius Spearman loss<=.01; disjoint-pair CPD loss<=.01. Point guards are not confidence-bounded noninferiority.

Also report paired H-minus-Q AUC95%CI, B250/B2000/radius/continuity contrasts and fixed encoder-neighbor cloud geometry. These do not replace the primary criterion. No snapshot selection; 20/40/60K snapshots may support descriptive dynamics only. A positive candidate still needs separate fresh-query confirmation before any promotion. No public default replacement.
