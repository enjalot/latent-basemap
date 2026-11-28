# EVoC tree export and frozen-graph replay

**Machine:** GSV  
**Time:** September 17, 2026, late evening EDT.  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/e0-external-graph-replay-code/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/e0-tree-diagnostic-code/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/e0-tree-export-code/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/e0-external-graph-tree-code/`.

The first 512×32 native fit stopped at the existing membership-containment guard, before external-graph replay. Its original tree dictionary attached three 128-point children entirely outside their stated parents. A diagnostic refit retained the actual labels, strengths, embedding, MST and tree. All raw layer groups were nested; the error was in the convenience dictionary.

In the pinned EVoC source, `_build_cluster_tree` splits by `bincount(upper_labels + 1)`, which includes the noise bin, then enumerates only `unique(upper_labels)`. If noise is absent, the array of groups includes an empty leading bin while the enumerated labels omit it. The parent lookup shifts. An independent eight-point fixture reproduced two wrong attachments from the extracted source body. Gaps in label IDs need explicit handling for the same reason.

A separate exporter uses observed labels and actual memberships. It attaches each group to the nearest containing upper group, preserves noise/residual points, exports source-to-canonical node IDs, rejects crossing memberships and checks disjoint sibling sets and exact count conservation. It changes no fitted labels or strengths and leaves pinned upstream files untouched. Eight controls cover no-noise, gapped labels, all-noise, one cluster, fine noise assigned at a coarser level, skipping a noise layer, crossing partitions and partial-noise crossings. An independent Python-set oracle checked the captured native fit (58 root checks).

The isolated replay successor ran four complete fits: original neighbor construction versus frozen-native-graph replay on ordinary and duplicate-row fixtures, each 512 rows, 32 dimensions, 16 epochs, seed 98601 and two CPU threads. Both arms use the previously qualified owning CSR-offset64 layout and FP64 MST endpoint storage; tiny local neighbor IDs remain within the native range. The adapter preserves original raw input and actual post-neighbor RandomState. All saved embeddings, MSTs, layers, strengths, neighbors, duplicates, original tree dictionaries, corrected exports and observed RNG captures agree exactly. Root review passed 173 checks, including independent saved-array comparisons and membership/residual audits.

CPU stage wall accounting: failed original check **59.956887 s**, diagnostic capture **57.435448 s**, successful four-fit replay **57.946672 s**. All attempts were reaped and charged; no GPU job was launched for these CPU correctness checks. These are stage wall seconds with compilation, not performance comparisons or consumed CPU-time measurements.

Earlier native/hybrid 100K EVoC fits already exist in the September 16 phase5–7 records. Do not regenerate their GPU graphs or repeat those scientific arms simply because this replay adapter is new. Next inspect their saved memberships with the corrected exporter and exact historical identities. This follow-up does not retroactively provide full E0 qualification, quantized/nonreproducible-path coverage, large-global-ID correctness or semantic confirmation.

Published as site commit `38029fbf1e7f057a05537fac79f43054e1fded6f`: [comparison](http://gsv.local:5194/baseline-comparison.html#evoc-tree-export-followup), [article](http://gsv.local:5194/explorations-baselines-and-combinations), [receipts](http://gsv.local:5194/baseline-comparison-data/evoc-tree-export-replay.json). Browser paragraph checks and served artifact hashes pass.


## Historical 100K follow-up

The three saved development arms (native k15, hybrid k15 and hybrid k30) contain 16 layers, all with noise present and contiguous labels. Reconstructing the pinned native dictionary from those exact labels agrees with the independently checked canonical parent mapping for all 2,498 groups. All 2,501 nodes, including three roots, conserve memberships and residual counts. The audit passed 22,506 independent membership checks plus 2,604 root receipt/count checks, taking 1.556227 CPU stage seconds. No fitted labels, strengths, group counts or previously published metric values changed; no fit or neighbor scan was repeated.

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/e0-historical-tree-audit-code/root-terminal-review.json`; http://gsv.local:5194/baseline-comparison-data/evoc-historical-tree-audit.json.

The next proposed GPU comparison changes the teacher from centroid partitions to the frozen native EVoC hierarchy: flat terminal-node classification versus parent-conditional assignment with explicit structural STOP targets for root/internal residuals. This needs route-schema controls, complete inherited training settings and measured release admission. It is an exposed transductive fidelity experiment, not semantic or novelty confirmation. No new GPU allocation has been made. Design: `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/evoc-assignment-next/proposal.json`.
