# Reclamation plan — rounds below R0200

> **STATUS 2026-08-11: PARTIALLY EXECUTED. 174.57 GiB freed. See §11 at the bottom
> for what actually went, what was refused, and two errors in this document that
> anyone re-running it must not repeat.**

**Written 2026-08-11. Read-only analysis; nothing was deleted, moved, or modified.**
This document is a proposal. The owner decides what, if anything, is acted on.
No deletion happens without the `RECOVERY-*.md` note in §7 being written first.

`gsv:/data` is at 92% (284 GiB free). `gsv:/data/latent-basemap/runs` is 1134.9 GiB,
of which **705.5 GiB is rounds below R0200**. Phase 3 needs headroom.

The standing rule, earned when the R0237 50M substrate was deleted, is that nothing
goes without (a) proof the content is redundant or reproducible and (b) a
`RECOVERY-*.md` note carrying the sealed hashes and a regeneration script.
Reclaiming by age is exactly the move that breaks a hash chain quietly, so age is
used nowhere in this plan.

---

## 1. Headline

**Do not reclaim 705 GiB. 206.9 GiB is defensible; 124 GiB of that is defensible on
proof rather than judgement.**

| | GiB | share of 705.5 |
| --- | ---: | ---: |
| Proposed candidates (§5) | **206.9** | 29.3% |
| Retained | 498.6 | 70.7% |

The single most useful finding is not a number of gigabytes. It is that **the MiniLM
int8 substrate family is a nested byte-range chain rooted in one file**, and that five
of its six members are exact concatenated byte ranges of the sixth. They were built by
copy, in seconds, and can be rebuilt byte-for-byte the same way. That is the only class
in this report where deletion is provably reversible to the sealed hash.

---

## 2. What "cited" was searched for, and how

Citation was resolved at **file** granularity, not directory granularity. That
distinction changed the answer materially — see finding F2.

**Sources searched.** Every one of these, in full:

| source | what was extracted |
| --- | --- |
| `~/code/latent-labs/**` (excl. `.git`) | 23,456 SHA-256 literals and 13,719 `runs/round-NNNN/...` path references, each kept with its file and line |
| `gsv:/data/latent-basemap/maps.json` | 498 hashes, 532 paths |
| `gsv:/data/latent-basemap/registry-history/*.json` (18 snapshots) | 519 hashes, 543 paths |
| all 304 `queue.json` manifests under `runs/` (all rounds, incl. ≥ R0200) | the hash-bound dependency DAG: 15,199 distinct declared `expected_inputs`, 1,099 declared `outputs` |
| 22,296 JSON files under `runs/` containing a `sha256` field | a path→hash index: 77,338 hashed paths, 22,322 distinct hashes |

**Three independent matches, because a hash may be cited without a path and a path
without a hash:**

1. **By path** — the artifact's own path, or any path beneath it, appearing in a labs
   document or registry entry. A mention of the *parent round directory* alone was
   deliberately **not** counted as citing the artifact.
2. **By SHA-256** — the artifact's declared hash (from the run's own receipts and
   manifests) appearing anywhere in latent-labs or the registry, with no path nearby.
   This is what catches a result file that seals a hash inline.
3. **By consumption** — any round declaring the artifact as an `expected_inputs` entry
   in its `queue.json`. This is the load-bearing one: it is how a later round's
   re-runnability depends on an earlier round's output, and it is invisible to prose search.

Citing documents were classed by filename: `result-`, `review-`, `round-`, `campaign-`,
audits, corrections. `result`/`review`/`audit`/`correction` were treated as **published**.

**A fourth pass, by name**, was run against the artifacts that came back uncited
(e.g. `weighted-graph-v2`, `larger-index-fineweb`, `prefix-drop-search-index`), since a
document can name an artifact without ever writing its path. Two candidates were
demoted to *cited* on this pass alone (see §5, C4 notes).

### Coverage and its limits

Units >1 GiB cover 639.5 of the 705.5 GiB (90.6%). The remaining 65.9 GiB is spread
across ~8,000 small units and was **not** individually adjudicated. It is retained by
default. Nothing in this plan touches it.

---

## 3. Classification

The brief asks for `cited` / `reproducible` / `orphaned`. Reported honestly, the
distribution is lopsided, and it is worth saying why: **`result-*.md` and `review-*.md`
in this program record artifact paths and hashes thoroughly.** Almost every large
artifact is therefore cited by *something*. That makes "uncited" a weak lever and
reproducibility the real one.

**Units > 1 GiB, pre-R0200 (104 units, 639.5 GiB):**

| class | GiB | units |
| --- | ---: | ---: |
| `cited` — registry (`maps.json` / `registry-history`) | 121.6 | 10 |
| `cited` — published (`result` / `review` / `audit` / `correction`) | 489.6 | 86 |
| **cited, total** | **611.2** | **96** |
| `orphaned` — no path, hash, name, or DAG citation found | 28.2 | 8 |

**Files ≥ 512 MiB, pre-R0200 (127 files, 532.5 GiB):**

| class | GiB | files |
| --- | ---: | ---: |
| `cited` — published | 516.0 | 118 |
| `orphaned` | 16.5 | 9 |

Note that `cited — registry` **vanishes at file granularity**. No bulk file is
registry-cited. See finding F2.

### Where `reproducible` actually lives

Because the `reproducible` class is defined in the brief as a subset of *uncited*, it is
nearly empty here. The useful axis is orthogonal, so it is reported separately:

| | GiB | proof standard |
| --- | ---: | --- |
| **Byte-exact reproducible** — regeneration restores the sealed SHA-256 | 124.0 | manifest-declared byte-range identity, spot-verified (§4) |
| **Exactly redundant** — an identical-hash copy is retained | 48.6 | identical declared SHA-256, three largest pairs byte-verified, two unhashed pairs hashed in full |
| **Recomputable, not byte-exact** — needs a GPU re-run, hash not guaranteed | ~110 | manifest lineage present, inputs all still on disk |
| **Neither** (bulk retained: models, coordinates, reference kNN, indices) | rest | — |

The 110 GiB "recomputable" tier (`high-d-reference*.npz`, `native-graph-*`, `*.ivfpq`)
is **not proposed for deletion**. FAISS/GPU builds are not bit-reproducible across
driver and library versions, so regeneration would *not* restore the sealed hash. That
converts a hash-checkable artifact into an unverifiable one — the exact failure the
standing rule exists to prevent. It is retained despite being the second-largest pool.

---

## 4. The substrate chain (the load-bearing proof)

Every MiniLM int8 substrate below R0200 descends from one file:

```
R0025 int8-shards/minilm-int8-150m/embeddings.i8   57,600,000,000 B  (53.6 GiB)
  sha256 2171e4bf3c21e7156435b4b4021ca62b2ef8a57d9404b2764e6e968d210b7090
```

Each derived substrate's own manifest declares it as a
`"byte-identical subset of R0025 per-row symmetric int8 plus exact fp16 scale"`,
selected by fixed global row intervals, and each records the measured copy wall:

| substrate | rows | global 150M intervals | int8 copy |
| --- | ---: | --- | ---: |
| R0065 `balanced-120m` | 120M | `[0,40M] [50M,90M] [100M,140M]` | 15.2 s |
| R0071 `balanced-90m` | 90M | `[0,30M] [50M,80M] [100M,130M]` | 17.0 s |
| R0049 `balanced-60m` | 60M | `[0,20M] [50M,70M] [100M,120M]` | 10.7 s |
| R0065 `balanced-45m` | 45M | `[0,15M] [50M,65M] [100M,115M]` | 5.5 s |
| R0053 `balanced-30m` | 30M | `[0,10M] [50M,60M] [100M,110M]` | 4.2 s |

**Verification performed (read-only).** Two independent checks:

1. **Size identity.** For all five, `filesize == (Σ interval rows) × 384 B` exactly.
2. **Content identity.** 9 windows per substrate (start / middle / end of each of the
   three intervals), 10,922 rows each, compared byte-for-byte against the corresponding
   offset in the R0025 root. **45 of 45 windows matched; 180 MiB sampled.**

3. **End-to-end regeneration of one whole file.** The §7 script's exact logic was run
   against the R0053 `scales.f16` case — the smallest target, 60,000,000 B — emitting it
   from the retained root by byte-range copy and hashing the output.
   **It reproduced the sealed `0098605fa66294b9759d99cc7a854549d2d4e417ee9c906a5f6db2a1f7f0e86e`
   exactly**, at the exact declared size. The test output was deleted immediately; no
   existing file was touched. This is a full-file proof, not a sample, for one of the ten
   C1 targets, and it validates the recovery mechanism itself.

Full-file hashing was not performed for the nine remaining targets — it would require
reading 133 GB. Their claim rests on the manifest declaration plus the window check, and
the regeneration script in §7 **verifies the sealed SHA-256 before anything is considered
recovered**, so a wrong assumption fails loudly at recovery time rather than silently.

**Inputs still on disk.** All three declared inputs of every substrate exist at their
declared byte counts: the R0025 root, its `scales.f16`, and
`round-0033/.../eligibility/minilm-150m-row-eligibility-v1.npz`. Zero missing inputs
across all 15 units that carry an input manifest.

**The root itself is retained.** R0025's `int8-shards` is consumed by R0215 and R0216
and is the parent of the entire chain. It is *also* independently rebuildable — its
manifest binds a per-file SHA-256 receipt for all 99 source `.npy` shards under
`/data/embeddings/...-all-MiniLM-L6-v2/train/`, with a deterministic quantization
(`per-row-symmetric-round-clip-minus127-plus127`) and a measured 1,127 s build. It is
kept anyway: deleting it would destroy the cheap regeneration path for everything else.

---

## 5. Ranked candidates

Ranked by GiB freed per unit of risk. Groups are **non-overlapping** — each file is
counted once.

### C1 — Derived int8 substrates: `embeddings.i8` + `scales.f16` — 124.02 GiB — risk LOW

| artifact | GiB |
| --- | ---: |
| `round-0065/queue/artifacts/balanced-120m-int8-substrate` | 43.14 |
| `round-0071/queue/artifacts/balanced-90m-int8-substrate` | 32.35 |
| `round-0049/queue/artifacts/balanced-60m-substrate` | 21.57 |
| `round-0065/queue/artifacts/balanced-45m-int8-substrate` | 16.18 |
| `round-0053/queue/artifacts/balanced-30m-int8-substrate` | 10.78 |

**Retained inside each directory:** the `minilm-balanced-*-row-eligibility-v1.npz`
(213 MB across all five) and every `*-substrate-v1.json` manifest. The eligibility files
are the parts the registry actually cites (F2) and are not regenerable by byte-copy.

**What would be lost:** nothing that cannot be restored byte-for-byte in ~4.5 minutes
total. No round ≥ R0200 declares any of these five as an input.

**Regeneration path:** §7 script — byte-range copy from the R0025 root, then
`sha256sum -c` against the sealed hashes.

**Residual risk:** these are cited *by path* in `result-*` / `review-*` files. A reader
following such a path finds nothing until regeneration is run. This is a documentation
availability cost, not an evidence loss — the sealed hash still verifies after regen.

### C2 — Exact duplicate copies — 45.22 GiB (40 files) — risk LOW

Identical declared SHA-256, identical size, retained sibling kept. Produced by
`queue/` vs `queue-attempt-N/` vs `queue-correction-N/` re-runs that copied outputs
forward instead of referencing them.

| drop | keep | GiB |
| --- | --- | ---: |
| `round-0165/queue/.../prompted-english-8m-frozen-prefix/document-compact.f16` | `queue-correction-1/` (consumed by R0202, R0203) | 11.38 |
| `round-0113/queue-attempt-2/.../compact-arrays/{raw,document}-compact.f16` | `queue/` (consumed by R0205, R0211, R0214) | 5.70 |
| `round-0094/queue-attempt-2/.../corpus-index-shards/*.ivfpq` (3) | `queue/` | 7.71 |
| `round-0156/queue-correction-1/.../prefix-drop-fuzzy-graph/{sources,targets,weights}` | `queue-correction-2/` | 3.30 |
| `round-0115` / `round-0113` `edges-k50-fuzzy.npz` extra copies | one copy each | 6.66 |
| `round-0018/.../high-d-reference/reference.npz` | `round-0019/` (identical hash) | 2.46 |
| remainder (R0026 onnx, R0104, R0176–0178 corpora, R0041, R0155/0156 index arrays) | — | 8.01 |

**Selection rule:** the copy declared as an `expected_inputs` by any round ≥ R0200 is
always the one retained.

**Verification:** all 28 groups matched on declared SHA-256. The three largest pairs were
additionally byte-compared (5 × 4 MiB windows each) — **identical**. Two files carrying
*no* declared hash anywhere (`round-0104/queue/.../shared/edges-k50-fuzzy.npz`,
`round-0113/queue/.../raw/graph/edges-k50-fuzzy.npz`) were **hashed in full** and both
matched a retained sibling exactly.

**What would be lost:** nothing. An identical-hash copy survives on the same volume;
recovery is `cp`.

**Caveat — R0018.** `round-0018-seed42` is a registered map. Its
`high-d-reference/reference.npz` is byte-identical to R0019's, so the hash survives, but
this one is worth an explicit owner nod before action.

### C3 — R0029 pre-merge staging intermediates — 18.30 GiB (597 files) — risk LOW-MED

`round-0029/staging/weighted-graph-v2/{out_parts,parts}/…` — the per-shard `.npz` parts
that were merged into `round-0029/queue/artifacts/weighted-graph-v2/edges_30m_k15_fuzzy-v2.npz`
(4.27 GiB), which **is** cited and **is retained**.

`result-0029` cites only the merged `.npz`, its `.manifest.json`, and the build receipt.
No document, registry entry, or `queue.json` anywhere references `round-0029/staging`
by path, hash, or name — searched all four ways.

**What would be lost:** the ability to inspect pre-merge shard boundaries.
**Regeneration:** re-run the R0029 graph build (GPU). **Not byte-exact** — hence
LOW-MED, not LOW. The merged product it feeds is retained, so nothing downstream breaks.

### C4 — Uncited intermediates and superseded shards — 12.30 GiB — risk MED

| artifact | GiB | note |
| --- | ---: | --- |
| `round-0096/queue/artifacts/larger-index-{fineweb,pile,redpajama}` | 7.82 | per-corpus shards feeding `larger-index-assembly` (7.7 GiB, cited, retained). Zero citations by path, hash, or name |
| `round-0113/queue/artifacts/raw` | 1.67 | **proven duplicate** — full SHA-256 matches `round-0115/queue/.../raw/graph/` |
| `round-0104/queue/artifacts/shared` | 1.69 | **proven duplicate** — full SHA-256 matches `round-0104/queue-attempt-3/` |
| `round-0036/queue.attempt-1362-profiled-feed-bottleneck-…` | 1.12 | abandoned profiled attempt directory |

Two candidates originally in this group were **removed and retained** after the
name-based pass: `round-0187/queue/artifacts/quarter-graph` (1.75 GiB — "quarter-graph"
appears by name in 9 documents) and `round-0156/.../prefix-drop-search-index` copies
beyond the one retained under C2.

### C5 — Stale pytest residue inside `runs/` — 7.02 GiB (40,038 files) — risk LOW

`round-0005/pytest/**` plus 10 `round-0005/pytest-pycache.*` directories, and 41
`round0005-*` fixture directories at `/data/latent-basemap/` top level (0.22 GiB).
Test scratch from the retired v1 protocol; last touched July. Not a round artifact —
no citation of any kind. Also the largest *file-count* item in the tree by far.

### Not proposed, and why

| pool | GiB | reason retained |
| --- | ---: | --- |
| `high-d-reference*.npz` (R0036/0064/0069/0076/0080/0102) | ~50 | GPU kNN builds are not bit-reproducible; regen would break hash verifiability |
| `native-graph-*` / `canonical-graph-*` targets | ~35 | same |
| `*.ivfpq` indices (R0059/0072/0077/0086/0096) | ~25 | same |
| R0168 `prompted-diverse-u12` | 17.8 | consumed by R0207–R0212, R0214 |
| R0025 `int8-shards` root | 53.9 | consumed by R0215/R0216; parent of the whole chain |
| everything < 1 GiB | 65.9 | not individually adjudicated |

---

## 6. Findings worth recording regardless of disk

**F1 — Two `review:accepted` registered maps have a dangling registry pointer.**
`round-0042-seed42` and `round-0046-seed42` both carry
`panel.path = gsv:/data/latent-basemap/runs/round-00{42,46}/queue/artifacts/panel/panel.json`.
**Neither file exists.** Both entries have every panel metric `null`
(`ffr`, `density`, `purity_k256/k1024`, `proj_ffr`, `proj_knn_ffr`, `formula_version`)
and `decision_checks_all_pass: false`, yet `evidence_status: review:accepted`. The round
directories exist and contain `matched-panel/` — the registry appears to point at a path
convention those two rounds never used. These are the only 2 dangling paths out of 1,075
registry paths checked. **An accepted map should not have an unresolvable panel pointer.**

**F2 — The registry cites the eligibility file, not the substrate.** At directory
granularity the balanced substrates look registry-cited. At file granularity they are
not: what `maps.json` actually binds — via `render_diagnostics.eligibility` on the R0064,
R0069, R0076 and R0080 maps — is the ~100 MB
`minilm-balanced-*-row-eligibility-v1.npz`, never the multi-GiB `embeddings.i8`. Every
`cited/registry` classification at unit level (121.6 GiB) collapses to zero at file
level. **Directory-level citation analysis would have over-protected 121 GiB and, worse,
could have licensed deleting the 100 MB file that is actually load-bearing.**

**F3 — The R0237 duplicate-substrate pattern is systemic, not a one-off.** 45.2 GiB
across 28 groups is exact-duplicate content, confirmed by identical declared SHA-256.
The mechanism is that `queue-attempt-N` and `queue-correction-N` re-runs **copy** prior
outputs forward rather than referencing them. R0165 duplicates an 11.38 GiB array whole.
R0115 and R0113 hold four copies of the same 1.79 GiB edge file. This will keep
recurring on every corrected round until the runner references instead of copies.

**F4 — R0086 shows the correct pattern already exists.** Its
`balanced-150m-substrate-v1.json` is a pure *pointer* manifest: its declared outputs are
R0025's own files, with R0025's hashes. It consumes zero bytes. This is what a derived
substrate should look like, and it is the fix for F3.

**F5 — Two bulk artifacts carry no declared hash anywhere.**
`round-0104/queue/artifacts/shared/edges-k50-fuzzy.npz` and
`round-0113/queue/artifacts/raw/graph/edges-k50-fuzzy.npz` (1.7 GiB each) appear in no
receipt or manifest with a `sha256`. They were hashed for this report and both proved
identical to a retained sibling — but unreceipted bulk output is a fail-open gap in the
seal chain.

**F6 — One path, two different hashes — three times.** Of 15,199 declared inputs,
exactly 3 paths are declared with two conflicting SHA-256 values:
`round-0140/queue/preflight/cpu-smoke.json`,
`round-0248/queue/preflight/release-cpu-smoke.json`,
`round-0249/queue/preflight/release-cpu-smoke.json`. All three are preflight smoke files
regenerated per attempt, so this is benign — but it confirms the failure mode is real,
and a non-preflight instance would be serious.

**F7 — No round ≥ R0220 depends on pre-R0200 bulk.** Across rounds 220–252 the only
pre-R0200 dependencies are two small quality-gate JSONs
(`round-0161/.../prompted-quality-gates.json`, `round-0193/.../mixed-quality-gates.json`),
consumed by R0222, R0225, R0231 and R0234. **29 of the 33 most recent rounds declare no
pre-R0200 input at all.** The active program is structurally decoupled from this tree.

**F8 — R0252 transiently held ~141 GB in `/data/tmp`.** During this analysis
`/data/tmp/round0252-hash-scratch/` contained synthetic fixtures
(`synthetic-153600000000.bin` and siblings) totalling ~141 GB — roughly half the free
space on the volume. **R0252 cleaned it up on its own before this document was written**,
and it was never touched here. Recording it because a synthetic-fixture staging area
half the size of remaining headroom is a Phase 3 scheduling constraint: a round like this
cannot run concurrently with another large build.

---

## 7. `RECOVERY-*.md` template, filled in for the top candidate

This is what the record would look like. **It is a draft, not an executed action.**
Nothing in C1 has been deleted.

---

> # RECOVERY-2026-08-11-derived-int8-substrates.md
>
> **Status: DRAFT — not executed. No bytes have been removed.**
>
> ## What was removed
>
> The `embeddings.i8` and `scales.f16` files from five derived MiniLM int8 substrates
> below R0200. **124.02 GiB.** Each directory's `*-substrate-v1.json` manifest and
> `minilm-balanced-*-row-eligibility-v1.npz` were **retained in place**.
>
> ## Why this was safe
>
> Each removed file is an exact concatenation of byte ranges of a single retained root,
> `gsv:/data/latent-basemap/runs/round-0025/queue/artifacts/int8-shards/minilm-int8-150m/embeddings.i8`
> (sha256 `2171e4bf3c21e7156435b4b4021ca62b2ef8a57d9404b2764e6e968d210b7090`), which is
> retained and itself independently rebuildable from `/data/embeddings/` under
> hash-bound source receipts.
>
> Each substrate manifest declares the derivation as
> `"byte-identical subset of R0025 per-row symmetric int8 plus exact fp16 scale"` with
> explicit `global_150m_intervals`. Verified before removal: file size equals
> `Σ(interval rows) × 384` exactly for all five, and 45 of 45 sampled 10,922-row windows
> (9 per substrate, at the start, middle and end of each interval) matched the root
> byte-for-byte.
>
> No round ≥ R0200 declares any removed file as an `expected_inputs`. `maps.json` and
> all 18 `registry-history` snapshots bind only the retained eligibility `.npz` files,
> never the removed bulk. Citations by path exist in `result-*` / `review-*` documents;
> they are restored by running the script below, which reproduces the sealed SHA-256.
>
> ## Sealed hashes
>
> | file | bytes | sha256 |
> | --- | ---: | --- |
> | `round-0065/…/balanced-120m-int8-substrate/embeddings.i8` | 46080000000 | `86fa1af4c52442895936ce12f44bcc3b6901df2df8339bde11a0202b7dc146b3` |
> | `round-0065/…/balanced-120m-int8-substrate/scales.f16` | 240000000 | `5bf50c7fa9bd581ec39e87a4429753977ffca5ebd37d10ae07bc9f57bddc9c2b` |
> | `round-0071/…/balanced-90m-int8-substrate/embeddings.i8` | 34560000000 | `3e8a6342a12817073c6329c608e136322183d0efbdf04566d9c687bdd2613cef` |
> | `round-0071/…/balanced-90m-int8-substrate/scales.f16` | 180000000 | `ec5506db4fd76826aac39da8e7f840a604c4cfd5115abafaa308bcec82a2f114` |
> | `round-0049/…/balanced-60m-substrate/embeddings.i8` | 23040000000 | `5c415ad6ad7c27ff687d7198974cee07a5a8aca5362662fd8b293c3b7e164446` |
> | `round-0049/…/balanced-60m-substrate/scales.f16` | 120000000 | `d98d915609fcf3c2a13e486b368b00e194b409c3d1a12c82ffac0a0b22f81309` |
> | `round-0065/…/balanced-45m-int8-substrate/embeddings.i8` | 17280000000 | `03799ac0985414eb645006cd2bc6ccebbf7f04e99d93ca41dfbf4d494c47fa75` |
> | `round-0065/…/balanced-45m-int8-substrate/scales.f16` | 90000000 | `791c26d24fd372bc303c3a77d280caa9bbc70f87c354c8ae651a31574d3f03e4` |
> | `round-0053/…/balanced-30m-int8-substrate/embeddings.i8` | 11520000000 | `13543da6d7832388b1de33f0e7f311d5b129352b8af8af8774f612d5fd6622e4` |
> | `round-0053/…/balanced-30m-int8-substrate/scales.f16` | 60000000 | `0098605fa66294b9759d99cc7a854549d2d4e417ee9c906a5f6db2a1f7f0e86e` |
>
> **Retained, not removed** (registry-bound, and not byte-copy regenerable):
>
> | file | bytes | sha256 |
> | --- | ---: | --- |
> | `round-0065/…/balanced-120m-…/minilm-balanced-120m-row-eligibility-v1.npz` | 100443469 | `e72cdc05a3467243fe42dbd507d59d38329f958fe80214f1d6b988d5f659cafe` |
> | `round-0071/…/balanced-90m-…/minilm-balanced-90m-row-eligibility-v1.npz` | 58926573 | `8be881b43120b501e1a534bf0c46ad01aa3c24e221be9d5a798ceb58f831abd1` |
> | `round-0049/…/balanced-60m-…/minilm-balanced-60m-row-eligibility-v1.npz` | 32673788 | `52395485800cc834d889d533adfa1fcce0d9cbb404f16a680aba6a51c8913a84` |
> | `round-0065/…/balanced-45m-…/minilm-balanced-45m-row-eligibility-v1.npz` | 21621127 | `f737a814d17088d95324b933f1e9c6f05ef9d7c63e77754ac0eac73a64b654a1` |
> | `round-0053/…/balanced-30m-…/minilm-balanced-30m-int8-row-eligibility-v1.npz` | 11424279 | `591b45adb006dd6ac923788279bc8c03c3ba7b0eaea48412bb0d5458d3c0c836` |
>
> ## Regeneration script
>
> Requires ~124 GiB free. CPU only, no GPU lease needed. Expected ~4.5 min plus hashing.
>
> ```python
> #!/usr/bin/env python3
> """Rebuild the derived MiniLM int8 substrates from the retained R0025 root.
> Byte-range copy; output must match the sealed sha256 in RECOVERY-2026-08-11."""
> import hashlib, os, sys
>
> R    = "/data/latent-basemap/runs/"
> ROOT = R + "round-0025/queue/artifacts/int8-shards/minilm-int8-150m/"
> DIM, CHUNK = 384, 1 << 26
>
> # (dest_dir, intervals, sha256(embeddings.i8), sha256(scales.f16))
> PLAN = [
>  ("round-0065/queue/artifacts/balanced-120m-int8-substrate",
>   [(0,40_000_000),(50_000_000,90_000_000),(100_000_000,140_000_000)],
>   "86fa1af4c52442895936ce12f44bcc3b6901df2df8339bde11a0202b7dc146b3",
>   "5bf50c7fa9bd581ec39e87a4429753977ffca5ebd37d10ae07bc9f57bddc9c2b"),
>  ("round-0071/queue/artifacts/balanced-90m-int8-substrate",
>   [(0,30_000_000),(50_000_000,80_000_000),(100_000_000,130_000_000)],
>   "3e8a6342a12817073c6329c608e136322183d0efbdf04566d9c687bdd2613cef",
>   "ec5506db4fd76826aac39da8e7f840a604c4cfd5115abafaa308bcec82a2f114"),
>  ("round-0049/queue/artifacts/balanced-60m-substrate",
>   [(0,20_000_000),(50_000_000,70_000_000),(100_000_000,120_000_000)],
>   "5c415ad6ad7c27ff687d7198974cee07a5a8aca5362662fd8b293c3b7e164446",
>   "d98d915609fcf3c2a13e486b368b00e194b409c3d1a12c82ffac0a0b22f81309"),
>  ("round-0065/queue/artifacts/balanced-45m-int8-substrate",
>   [(0,15_000_000),(50_000_000,65_000_000),(100_000_000,115_000_000)],
>   "03799ac0985414eb645006cd2bc6ccebbf7f04e99d93ca41dfbf4d494c47fa75",
>   "791c26d24fd372bc303c3a77d280caa9bbc70f87c354c8ae651a31574d3f03e4"),
>  ("round-0053/queue/artifacts/balanced-30m-int8-substrate",
>   [(0,10_000_000),(50_000_000,60_000_000),(100_000_000,110_000_000)],
>   "13543da6d7832388b1de33f0e7f311d5b129352b8af8af8774f612d5fd6622e4",
>   "0098605fa66294b9759d99cc7a854549d2d4e417ee9c906a5f6db2a1f7f0e86e"),
> ]
>
> def emit(src_path, dst_path, intervals, width, want):
>     h = hashlib.sha256()
>     with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
>         for lo, hi in intervals:
>             src.seek(lo * width)
>             remaining = (hi - lo) * width
>             while remaining:
>                 buf = src.read(min(CHUNK, remaining))
>                 if not buf:
>                     sys.exit(f"FATAL: short read from {src_path}")
>                 dst.write(buf); h.update(buf); remaining -= len(buf)
>     got = h.hexdigest()
>     if got != want:
>         sys.exit(f"FATAL: {dst_path}\n  expected {want}\n  got      {got}")
>     print(f"  OK {os.path.basename(dst_path):16} {got}")
>
> for rel, intervals, sha_i8, sha_sc in PLAN:
>     out = os.path.join(R, rel)
>     os.makedirs(out, exist_ok=True)
>     print(rel)
>     emit(ROOT + "embeddings.i8", os.path.join(out, "embeddings.i8"),
>          intervals, DIM, sha_i8)
>     emit(ROOT + "scales.f16",    os.path.join(out, "scales.f16"),
>          intervals, 2,   sha_sc)
> print("\nAll substrates regenerated and hash-verified.")
> ```
>
> The script **exits nonzero without leaving a claim of success** if any hash mismatches.
> A substrate is only "recovered" when its line prints `OK`.
>
> **This script's logic has been executed and verified.** Run against the R0053
> `scales.f16` case (60,000,000 B, the smallest of the ten targets), it regenerated the
> file from the retained root and printed
> `OK scales.f16 0098605fa66294b9759d99cc7a854549d2d4e417ee9c906a5f6db2a1f7f0e86e`,
> matching the sealed hash exactly. The test output was removed and no existing file was
> touched.
>
> ## Rollback
>
> If regeneration fails, the root and the eligibility files are untouched and the
> failure is loud. There is no partial-success state: verify by re-running the script.

---

## 8. The recurring pytest hazard, quantified separately

`~/code/latent-basemap-run` carries a **9.4 GB in-repo `.venv`**, copied per `round0005`
pytest fixture. This is the mechanism that repeatedly filled the disk (19 GiB of
basetemps; a 72 GiB tree at worst).

**Current state — the hazard is dormant, not active.**

`/data/tmp/pytest-*` totals **0.97 GiB** across 12 directories:

| directory | size | mtime (UTC) | status |
| --- | ---: | --- | --- |
| `pytest-r0249` | 1005 M | 2026-08-11 02:43 | **stale** |
| `pytest-r0252-smoke` | 121 M | 2026-08-11 08:49 | **ACTIVE — R0252** |
| `pytest-base-full` | 14 M | 2026-08-11 02:47 | **stale** |
| `pytest-rel2` | 14 M | 2026-08-11 03:00 | **stale** |
| `pytest` | 452 K | 2026-08-11 02:52 | **stale** |
| `pytest-base-one-{313,7204,11644,31524}` | 184 K total | 2026-08-11 02:57 | **stale** |
| `pytest-r0251-smoke`, `-tmp` | 20 K | 2026-08-11 06:46 | likely stale (R0251 complete) |
| `pytest-r0252-smoke-tmp` | 4 K | 2026-08-11 08:49 | **ACTIVE — R0252** |

**Nothing here was deleted.** `pytest-r0252-smoke` and `pytest-r0252-smoke-tmp` were
being written during this analysis. Stale total is ~1.03 GiB — genuinely small.

**Two observations that matter more than the 0.97 GiB:**

1. **No `.venv` copy exists anywhere under `/data` right now** (`find /data -maxdepth 4
   -type d -name .venv` → empty). The fixture-copy amplification is not currently
   running. The 9.4 GB source venv lives on `/`, which has only 67 GB free — so the next
   fixture storm threatens the **root volume**, not `/data`. That is a smaller buffer
   than the one that broke before.
2. **The residue that did land on `/data` is in `runs/`, not `/data/tmp`.**
   `runs/round-0005/pytest/**` is **7.02 GiB in 40,038 files** — 7× the entire current
   `/data/tmp/pytest-*` footprint, and the largest file-count object in the tree. It is
   proposed as C5. A reclamation plan that only looked at `/data/tmp` would have missed
   87% of the pytest residue on the volume.

---

## 9. What could not be established

Stated plainly, because the asymmetry matters — a wrong deletion is unrecoverable and a
wrong retention costs only disk.

- **Full-file hashes were not computed for 9 of the 10 C1 targets.** 133 GB of reads.
  One target (R0053 `scales.f16`) was regenerated in full and matched its sealed hash
  exactly; for the other nine the byte-identity claim rests on the manifest declaration
  plus 45 sampled windows. The regeneration script verifies the sealed hash, so an error
  surfaces at recovery — but for those nine the pre-deletion proof is a spot check, not
  exhaustive.
- **65.9 GiB in units under 1 GiB was not individually adjudicated.** Retained by default.
- **"Cited" cannot be disproven, only not-found.** Prose can reference an artifact by a
  description this search cannot match ("the 120M substrate", "the big index"). Four
  match strategies were used — path, hash, name, DAG — and anything found by any of them
  is classed `cited`. Two candidates were demoted out of the reclamation list by the
  name pass alone, which is direct evidence that path-and-hash matching alone is
  insufficient. **Everything not positively established as uncited is classed `cited`.**
- **Whether a *superseded* document's citation still binds.** Commit `9c2e21b` withdrew
  the v0 qualification from R0195/R0204/R0205 and their reviews. Whether artifacts cited
  only by a withdrawn claim are still evidence is a policy question, not a technical one.
  All such artifacts are retained here.
- **GPU-built artifacts were not tested for bit-reproducibility.** The ~110 GiB
  "recomputable" tier is assumed non-bit-reproducible and retained on that assumption.
  If someone demonstrates deterministic FAISS/cuVS rebuilds on pinned versions, that
  tier becomes the largest remaining candidate pool by a wide margin.
- **R0042/R0046 (F1): why the panel pointer dangles.** Whether the panel was never
  written, written elsewhere, or lost is not established from the artifacts on disk.

---

## 10. Suggested order, if the owner proceeds

1. **F1 first, and it is free.** Fix or annotate the two dangling registry pointers.
   This is a correctness bug in the registry and is independent of any deletion.
2. **C2 (45.2 GiB), lowest risk.** An identical-hash copy survives on the same volume.
3. **C5 (7.0 GiB), lowest value but zero evidentiary weight.**
4. **C1 (124.0 GiB), the large one.** Dry-run the §7 script into a scratch path for one
   substrate — the 10.78 GiB R0053 is the cheapest — and confirm it reproduces
   `13543da6…` before removing anything anywhere.
5. **C3 (18.3 GiB)** and **C4 (12.3 GiB)** last; they are recomputable but not
   byte-exact.

Ceiling if all five proceed: **206.9 GiB**, taking `/data` from 92% to roughly 86%.
That is real headroom for Phase 3, and it is 29% of the pre-R0200 tree — not the 705 GiB
that reclaiming by age would have offered, and not the 500 GiB an optimistic read of the
citation index would have suggested.

---

## 11. Execution record — 2026-08-11

The owner released **C1, C2, C4, C5** (nominally 188.5 GiB) and explicitly withheld
**C3**. Executed the same day. Full detail:
`logs/process/2026-08-11_pre-r0200-reclamation.md`.

**`gsv:/data`: 284.1 GiB free (92%) → 458.6 GiB free (87%). Real freed:
187,442,749,440 B = 174.57 GiB.** `runs/` 1134.9 GiB → 954 GiB.

| tier | planned | actual | status |
| --- | ---: | ---: | --- |
| C1 derived int8 substrates | 124.0 | **124.03** | done |
| C2 exact duplicates | 45.2 | **45.65** | done (201 files) |
| C3 R0029 staging | 18.3 | **0** | **not released — untouched** |
| C4 uncited intermediates | 12.3 | **3.36** | partial — two items refused |
| C5 pytest residue | 7.0 | **~1.37** | done (estimate was 6× high) |

### Proofs were upgraded from sampled to exhaustive

§4 and §9 flag that 9 of 10 C1 targets rested on a spot check. That gap is closed:
all ten were regenerated **in full** from the retained R0025 root and **all ten
reproduced their sealed SHA-256** (133 GB of reads, 75 s wall — the §9 concern that
this "would require reading 133 GB" was correct about the volume and wrong about the
cost). Likewise all 201 C2 files and their retained twins were hashed end to end
(85.4 GiB, 21 s): 201 identical, 0 mismatches. The root re-hashed to
`2171e4bf…7090` after deletion; 172/172 retained C2 siblings still match.

### ERRATUM 1 — §5 C2 names the wrong copy to delete, twice

C2's stated selection rule ("the copy declared as an `expected_inputs` by any round
≥ R0200 is always the one retained") is right, but the drop/keep columns were written
`queue/`-preferring and contradict it:

| group | this document says drop | measured citations | correct action |
| --- | --- | --- | --- |
| R0094 `corpus-index-shards/*.ivfpq` (7.71 GiB) | `queue-attempt-2/` | `queue-attempt-2/` **3**, `queue/` **0** | drop `queue/` |
| R0041 `canonical-graph-30m/canonical-targets.i32` (1.68 GiB) | unspecified | `attempt-01/queue/` **4**, `queue/` **0** | drop `queue/` |

Executed the corrected way. The bytes are identical either way, but following the
table literally would have deleted the **cited** copy and left every `result-*` /
`review-*` path reference dangling. **Resolve keep/drop by citation count, never by
directory name.** Also note §5 C2's own claim that the R0113/R0115 twin for
`round-0113/queue/artifacts/raw` is `round-0115/queue/.../raw/graph/`: that copy was
itself a duplicate and was removed: the surviving copy is
`round-0115/queue-attempt-2/.../raw/graph/`.

### ERRATUM 2 — §5 C4 contradicts §5 "Not proposed, and why" about R0096

C4 lists `round-0096/queue/artifacts/larger-index-{fineweb,pile,redpajama}`
(7.82 GiB) for deletion. Those directories contain exactly one payload file each:
`fineweb.ivfpq`, `pile.ivfpq`, `redpajama.ivfpq` — and the "Not proposed" table
retains `*.ivfpq` indices **including R0096** because "GPU kNN builds are not
bit-reproducible; regen would break hash verifiability."

The retention side is correct. **Not deleted.** Regenerating them is a GPU FAISS
build that would not restore the sealed hash — C3's risk class, which was not
released.

### ERRATUM 3 — §5 C4's R0036 entry is cited, not abandoned

`round-0036/queue.attempt-1362-profiled-feed-bottleneck-20260723T163108Z` (1.12 GiB)
is described as an "abandoned profiled attempt directory". It is cited by path at
`result-0036-2026-07-23.md:353`, under a section headed **"Preserved earlier
attempts"**, which seals four hashes from inside it. **Not deleted.**

### ERRATUM 4 — §5 C5 and §8 book apparent size, not allocated size

`runs/round-0005/pytest/**` is sparse: 7,854,982,004 B apparent but
**1,230,553,088 B allocated**. The 7.02 GiB figure was ~6× the recoverable amount.
With the 40 top-level `round0005-*` fixture dirs (236,193,695 B) the tier yielded
~1.37 GiB. Erratum 2 + 3 + this account for the entire 13.9 GiB shortfall against
the 188.5 GiB estimate; no unapproved tier was touched to close the gap.

### Retained deliberately

- **C3 `round-0029/staging` (18.3 GiB)** — not released by the owner. Untouched.
- **R0096 `larger-index-*` (7.82 GiB)** — erratum 2.
- **R0018 `high-d-reference/reference.npz` (2.46 GiB)** — §5 C2's own caveat asks for
  an explicit owner nod because `round-0018-seed42` is a registered map. That nod was
  not on record, so it was **kept**. Still awaiting a ruling.
- **R0036 `queue.attempt-1362-…` (1.12 GiB)** — erratum 3.
- R0025 int8 root, all five eligibility `.npz`, `round-0104/.../shared/graph-manifest.json`
  (unique per attempt), `round0173-preflight-_9lrtel4`.

### Recovery notes on disk

- C1: `runs/round-00{49,53,65,71}/queue/artifacts/RECOVERY-<substrate>.md` (5 notes)
- C2: `runs/round-0{026,041,094,104,113,115,156,165,177,178}/RECOVERY-exact-duplicates-2026-08-11.md` (10 notes)
- C4: `runs/round-0113/RECOVERY-queue-artifacts-raw-2026-08-11.md`,
  `runs/round-0104/RECOVERY-queue-artifacts-shared-2026-08-11.md`
- C5: `runs/round-0005/RECOVERY-pytest-residue-2026-08-11.md`,
  `gsv:/data/latent-basemap/RECOVERY-round0005-fixtures-2026-08-11.md`

### New finding — F3 is now larger above R0200 than what was reclaimed below it

The re-derived duplicate scan found **36.6 GiB of exact-duplicate content in rounds
≥ R0200** — out of this plan's scope and untouched — including a single **22.89 GiB**
pair at
`round-0224/queue{,-correction-2}/artifacts/minilm-mixed-16m-benchmark-substrate-v1/substrate.f32.npy`,
plus cross-round copies at R0240/R0243 (5.59 GiB) and R0237 (2.79 GiB). F3's
mechanism is still live in the runner. A follow-up plan scoped to ≥ R0200 would be
worth more than anything left below it.
