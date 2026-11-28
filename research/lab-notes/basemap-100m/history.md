# Basemap 100M round history

Narrative record of issued rounds and dispositions. The **live** ledger is
Roundwatch (`http://gsv.local:8710`); this file is the human-readable backstory
an operating agent does *not* need to read to run the next round. Consult it
only when reconstructing why an old round exists.

## Issued rounds

| round | disposition | authority |
| --- | --- | --- |
| 0001 | first seal attempt; result retained, execution superseded by 0005 | `planner-no-training` |
| 0002 | never executed; scope absorbed by 0005 | `planner-gpu` |
| 0003 | never executed; prompt-transfer design reissued as 0007 | `owner-gpu` |
| 0004 | never executed; sparse-growth design reissued as 0008 | `owner-gpu` |
| 0005 | gate-bound inputs, ID-aligned renders, evaluator/embed performance | `planner-gpu` |
| 0006 | aligned 30M MiniLM single-5090 scale rung (design) | `owner-gpu` |
| 0007 | clean prompt effect plus recipe-transfer ranking | `owner-gpu` |
| 0008 | literal matched 2M→4M sparse growth | `owner-gpu` |
| 0009 | qualify canonical Jina re-embed as a four-unit filler tranche | `owner-gpu` |
| 0010 | qualify the aligned 30M MiniLM input pack; superseded by 0012 | `planner-no-training` |
| 0011 | inventory 23 Jina corpora, prepare filler manifests | `planner-no-training` |
| 0012 | content-bind the 30M input pack; superseded by 0013 | `planner-no-training` |
| 0013 | authenticate the transform, release `capability:30m-input-pack-v1` | `planner-no-training` |
| 0014 | thin launch seal + seed-42 30M map; failed pre-CUDA on a git ref | `owner-gpu` |
| 0015 | service-bound successor; owner removed the bound service, gate 3 invalid at 0 GPU h | `owner-gpu` |
| 0016 | exclusive-GPU successor; failed pre-CUDA on a ref-spelling preflight | `owner-gpu` |
| 0017 | minimal successor; unchanged 30M rung under standing autonomous admission | `autonomous-gpu` |

**2026-07-18 protocol reset (v2 slim):** round 0017's first attempt died
pre-CUDA in the controller's own launch-capability handshake — the fifth
consecutive governance-layer kill of the same experiment. The owner retired
the v1 gate/capability/dispatch machinery (see `README.md` v2); 0017 retries
in-round via the slim runner (`workshop/bin/roundrun`) with science unchanged.

## Lessons that shaped the protocol

- **Rounds 0006 and 0014–0017 are all the same experiment** — the seed-42 30M
  MiniLM rung — relaunched after pre-CUDA admission failures (git-ref spelling,
  service binding, preflight). None reached the GPU. This is why ref checks are
  now SHA-reachability facts (tolerant of `refs/heads` vs `refs/remotes/origin`)
  and why a pre-CUDA failure is a **retry in the same round**, not a successor.
  See "Failure classes" in the README.
- **Rounds 0001–0004** predate the Roundwatch authority schema; their front
  matter was migrated once (2026-07-16) to the authority booleans and review
  lists before any result or gate. That one-time migration is not licence to
  rewrite issued contracts.
- **Round 0001** review found declared input content was baselined by the
  controller *after* the gate-bound manifest was prepared, and renders recorded
  coordinate-ID hashes without enforcing alignment. Rounds 0005–0009 are the
  additive replacements; the old files remain immutable.
- **Round 0015** carries a dated append-only cardinality reset (133 → 139
  registered inputs) — a bookkeeping correction, not a treatment or GPU retry.

## Bootstrap disposition

The 2026-07-16 overnight chain predates this protocol; its owner review is in
the roadmap's newest block and the newest basemap topic-log entry. Do not
retrofit a fictional result. Rounds 0001–0004 began the protocol from reviewed
`latent-basemap` base `d7a19f7`.
