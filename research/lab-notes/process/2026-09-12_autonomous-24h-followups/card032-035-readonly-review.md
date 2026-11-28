# Cards 032 / 035 queued full-103.8M projection + CPU scoring — read-only pre-033 review

**Reviewer:** basemap-runner (read-only). No GPU, no large data scans (only source + small JSONs + /proc/
meminfo read), no edits to source/scorers/releases, no job changes, no execution/promotion. Reviewed:
`card032_exact.py`, `card032-reference-density.md`, `card032-source-identity-addendum.md`,
`card035_projection.py`, `run_card035_gpu.py`, `card035-full-corpus-scale-heads.md`, `card035-readiness.md`,
`card035-release-template.json`, and the coordinate/projection canary JSONs. Focus: reference-count/self
exclusion, coordinate/input identity, bounded memory, and CPU 032/035 concurrent memory with 034 training.

## Verdict: NO BLOCKING issue found. Four caveats to confirm before/at launch.

## Confirmations (with evidence)
- **Self-exclusion / reference count (correct).** References are built as a permutation of ALL row IDs
  *excluding the 900 queries* (reference-density.md: "complete reference excludes these 900 queries; no
  self-match"); nested tiers 250K/1M/4M/16M/**103,815,850** = 103,816,750 − 900 (arithmetically consistent).
  `card032_exact.score` docstring/contract: "references sorted by global ID and **exclude all query IDs**";
  it asserts `t.max()<n` and per-row unique truth. Exclusion is done upstream at reference construction, so
  every nested tier excludes every query — no self-match anywhere. Per-tier 15-NN encoder truth is recomputed
  per tier (targets change with reference size) — correct.
- **Coordinate/input identity (correct + gated).** `run_card035_gpu.predict` casts raw fp16→fp32, asserts
  finite + nonzero norm, then `F.normalize` (L2); `allow_tf32=False`, `matmul_precision='highest'` (strict
  FP32/TF32-off). Device-fidelity canary compares GPU-fp32 vs CPU-**fp64** coords componentwise
  (`err ≤ abs_tol + rel_tol·|y64|`, condition-aware tolerance from selection.json — NOT a reused 2D absolute
  threshold), input-norm gap ≤ tol, wrong-row control, hook/unhook **bit-identity**, and the all-inactive →
  `proj_out.bias` identity. Raw stream is verified **bit-identical to Card032**: each chunk's
  `sha256(buf) == card032 progress.raw_sha[(lo,hi)]`. Model files sha-checked against the frozen set; resume
  identity = `sha(selection):sha(release)` with `admission-identity mismatch` rejected (canary
  `wrong_identity_rejected: true`). Coordinate-audit canaries PASS (1423/1604 checks; both reject a
  hash-consistent falsified recall).
- **Bounded memory (verified in the launcher).** `run_card035_gpu` streams CHUNK=32768 (~100 MB fp16 raw),
  `madvise(MADV_DONTNEED)` on the raw mmap after copy AND on every output memmap after each chunk; outputs are
  disk-backed `open_memmap` (not RAM-resident); `resources()` asserts `vram<30GiB and rss<32GiB` **every
  chunk**. The final activation histogram scans counts in 1M-row blocks. `card032_exact.score` explicitly
  avoids a full N×D temporary, builds one KDTree per tier (plan: "one head/reference tier at a time"), and the
  boundary-tie fallback allocates one `all_d` (N·8 B) per tie-query in 250K blocks and frees it.

## Caveats to confirm (none blocking)
- **C1 — concurrent host RSS is safe on this host, but caps don't jointly enforce it.** Host MemTotal =
  123.5 GiB (129,431,200 kB; 93 GiB currently available). 034 GPU-training host RSS ≤48 GiB; a 032/035 **CPU
  scorer** ("keep CPU scoring outside the GPU lease") can overlap it — joint *cap* worst case 48+32 = 80 GiB
  < 123.5 GiB (actual scorer peak is a full-tier KDTree ≈ 5–8 GiB, so realistically ~56 GiB). Not blocking;
  note that the 48+32 caps are set per-card and only fit because the host is 123.5 GiB — recommend a stated
  joint-RSS ceiling if the host ever shrinks. (035 GPU projection and 034 GPU training are serialized by the
  GPU lease, so they never overlap on VRAM.)
- **C2 — 035 raw-chunk boundary keys must exist in 032's history, or the run KeyErrors mid-stream.** The main
  loop asserts `raw_expected[(lo,hi)] == sha256(buf)` with `raw_expected` = Card032 progress history. The RAW
  split (pool-20m rows 0..19,344,847; complement 19,344,847..103,816,750) produces a SHORT boundary chunk
  `(19,333,120, 19,344,847)`; if Card032 chunked contiguously across the file split rather than per-segment,
  that key is absent → `KeyError` (fail-closed, but only after burning GPU up to the boundary). The device
  canary uses `reference-250000-ids[:1024]` and the preflight samples {0, CHUNK, LOW+1e6, LOW+2e7, HIGH−2·
  CHUNK, HIGH−CHUNK} — none exercises the LOW-boundary short chunk. **Recommend** a cheap pre-launch assert
  that every 035 `(lo,hi)` key ∈ Card032 history keys (esp. the segment boundary) so a chunking mismatch is
  caught at admission, not mid-run.
- **C3 — 1800 s cap is tight for the 4-head case; cost is self-gated but cache-cold-sensitive.** If Card033's
  BOTH 4M/800K arms are strict-valid, the head set is 4 models over 103.8M rows. The preflight estimate is
  `max(observed chunk_s)·ceil(rows/CHUNK)·1.2 + 120` vs `min(1800−spent, window, wall)` with ADMISSION_STOP on
  a miss (no corpus/head trim — correct). The preflight itself notes "cache coldness uncontrolled"; a run that
  hits colder pages than the 6 sampled chunks could exceed the estimate. The per-chunk `resources()` +
  content-hash resume mean an overrun is recoverable, but confirm the 4-head estimate clears with margin.
- **C4 — full-tier large-B CPU scoring is slow (not a memory risk).** At the full tier `B=ceil(.001·N)≈103,816`
  ⇒ `card032_exact` sets KDTree `search=103,817`, i.e., ~0.1% of a 103.8M-point tree per query × 900 queries.
  Memory is bounded (`ix` batch ≈ 9×103,817 i8), but wall time is large; it runs outside the GPU cap, so
  confirm the CPU scoring completes before the 01:52:44Z deadline.

## Notes
- Source identity is fingerprinted (size/mtime/device/inode + manifest hashes), checked before AND after
  (`sources()` twice), and every processed chunk re-hashed against Card032 — strong provenance; a source or
  audit mismatch quarantines derived scores (035 stream may run while the 032 encoder/source audit runs, but a
  failure blocks public interpretation). Preserves prior 018/023/031/033 verdicts; the maps are internal
  comparison artifacts, not a public-default change. These are engineering-review findings on queued code;
  the actual device fidelity/resume/cost gates still run under root. I did not run, launch, score, or edit
  anything.

---

## Corrections & source facts (2026-09-12, from root; original review preserved above)

- **C2 — RESOLVED (source fact).** Root confirms Card032 and Card035 both stream
  `range(max(base,cursor), end, 32768)` PER SEGMENT, so the raw-chunk `(lo,hi)` boundary-key layout agrees
  (including the pool/complement split short chunk). Root is adding a cheap complete-history admission check
  before 035 GPU work, which is the pre-launch key-subset assert I recommended. No mid-run KeyError risk once
  that admission check is in place.

- **C1 — CORRECTION: I under-counted the concurrency. Worst case is 48+32+32 = 112 GiB, not 80.** 035 CPU
  scoring waits only for the Card032 **encoder** audit — NOT the Card032 **coordinate** audit — so the 032
  coordinate audit AND the 035 scorer can BOTH overlap 034 training. Three heavy services concurrent:
  034 training (≤48 GiB) + 032 coordinate audit (≤32 GiB) + 035 scorer (≤32 GiB) = ≤112 GiB against a
  123.5 GiB host — only ~11 GiB headroom, which is tight, not the comfortable 80 GiB I reported. My original
  C1 wrongly assumed at most one CPU service overlaps 034. **Mitigation (root):** the 035 launcher will
  serialize the two heavy CPU services by waiting for "032-score inactive," so the concurrent worst case
  returns to 034 + one CPU service = ≤80 GiB. With that serialization in place C1 is safe; without it the
  112 GiB peak leaves little margin on this host and none on a smaller one. Recommend the serialization gate
  be a hard precondition (not advisory) and that a joint-RSS ceiling be stated.

- **Actual cache/cost measurements still required.** C3 (4-head 1800 s fit) and C4 (full-tier large-B CPU
  scoring time) rest on the real preflight/scoring measurements, not the code review; the "cache coldness
  uncontrolled" note in the preflight stands. No source was edited and no job was started by this review.
