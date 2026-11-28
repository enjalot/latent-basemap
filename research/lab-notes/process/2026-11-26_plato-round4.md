# 2026-11-26 — Plato round 4 (layout-sharing level across encoders, text the captioner did not write, top-three room lists, synthesis of rounds 1–4)

**Machine:** GSV
**Plan:** `guides/plan-plato-round4-20261126.md` | **Report:** `research/campaigns/plato-20261126/r4-report.md`
**Assets:** `gsv:/data2/latent-basemap-research/plato-20261126-r4/` (`frozen-settings.json` + `settings-archive/` + `settings-changes.jsonl`, `ledger.jsonl`, `resources.json`, `l1/`, `q1/`, `q2/`, `logs/`); code `gsv:~/code/latent-basemap/experiments/plato_20261126/r4_*.py`, tests `tests/test_r4_core.py`

## Run facts

- Settings built by `r4_freeze.py` from round 3's final freeze `a0c03446…` → `80ec9fd5…` (diff in `logs/freeze_initial.log`); not amended. Every result JSON carries the hash; `r4_tables.py` verifies each before rendering; the cross-round table calls rounds 1–3's own generators.
- Own lease (round 3's fail-closed logic) on `coordination/gpu-plato-r4-20261126.json` and the round-4 ledger; rounds 1–3 writers patched at runtime to round 4's write guard (refuses rounds 1–3, ruler-20261109, local-surgery, hunt-lab, monet, /data/embeddings, /data/chunks).
- Units (`systemd-run --user`, MemoryMax 60–100G, CPUQuota 1200%, RuntimeMaxSec ≥ 3x forecast, OMP_NUM_THREADS=1): `r4-l1` 47 min (4.7 core-h), `r4-q1` < 1 min (three attempts; two join-bug crashes), `r4-q2` 9 min. GPU about 0.9 stage-h of 5.0; peak in-process VRAM 11.7 GiB; folder 0.5 GiB; wall about 1.2 h at report time. No kernel alerts.
- Reproductions: L1 keep-fine equals round 3's transfer on all five pairs (B15 and rooms kept to 3 decimals); natives/native-aligned equal round 3's; Q2's re-docked V1 vectors equal V1's saved ones (max 2.4e-4); Q2's top vote at 150 rooms (66.45%) matches V1's translate-retrieve (66.50%, majority of 15).
- Incidents: a 10-second cuML probe ran on the GPU before the lease code existed (booked as a correction row); a read-only helper agent used for the Q1 disk sweep wrote temp files to /tmp and /dev/shm (deleted; not used for any table).

## Findings

See `topics/basemap.md` (2026-11-26, round 4) and the generated pages. In one line: the only encoder-upgrade path with a passing rule in four rounds is fine-centroid transfer for text encoders; vision swaps fail at every level; caption search on the image map is useful but under every line it was given; no human text exists on this machine to test it with.
