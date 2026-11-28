# Jina language-arrival preflight review

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card004-preflight-overseer.json`, `gsv:/data/latent-basemap/substrates/jina-ladder-s0/manifest.json`.


Draw independently verified: 2M unique rows, 1.95M retained, 50K replacements,
1M English, zero seal reference/query overlap. Rounding is 8 languages x2631
plus 11x2632 = 50000. Sparse anchor targets are loaded without teacher rescaling.

## Required indexing guard before update training

text_chain_lib.build_anchor is NOT reusable unmodified: it assigns anchor_ids
= arange(n_visible), assuming old rows are a prefix. Here S0 and final arrays
are independently sorted and include replacements. 949,909 of 1,950,000 common
rows have CHANGED local IDs. Prefix anchoring would pin wrong content and might
pin Chinese arrivals. Use np.intersect1d(s0_draw_idx, final_draw_idx,
assume_unique=True, return_indices=True) to get common_global, s0_local,
final_local. Select anchors from that intersection: anchor_ids are FINAL graph
local IDs, targets are coordinates from the trained S0 at matched old rows.
Assert final_draw_idx[anchor_ids] == s0_draw_idx[selected_s0_local] for ALL
anchors. No Chinese/evaluation anchors. Never take S0 targets from the existing
fresh-final model, which has already trained on Chinese.

Measure the fixed radius from trained S0, not the preflight fresh-final head's
RMS12.1/frame17.6. Those were portability examples. The tiny CPU canary must
show actual anchor-loss gradients reach the model using a deliberately displaced,
nonzero-residual anchor, and verify both row identity and native-scale retention.
This implements existing card safeguards; no extra experiment or budget.

Finish prereg/canary and proceed immediately when ready, without waiting for an
arbitrary tick or more permission. Existing 2h engineering readiness cap and
6 GPU-h cap remain. Reports now use notify.py -> native Codex queue, no prompt typing.

Also reconcile card003 actual GPU time: ~2.5h counts stage A's1.5h CAP as if
measured. Successful A ran approximately00:52-01:51, plus B/C receipts. Report
actual occupied time and caps separately when computing remaining allocation.
