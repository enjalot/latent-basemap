# 2026-08-11 — Executing the pre-R0200 reclamation plan

**Machine:** GSV
**Plan:** `basemap-100m/RECLAMATION-PLAN-pre-r0200.md` (written at `56b4add`)
**Scope approved by owner:** tiers C1, C2, C4, C5 — nominally 188.5 GiB.
**Tier C3 (R0029 pre-merge staging, 18.3 GiB) was explicitly NOT released and was
not touched.** `gsv:/data/latent-basemap/runs/round-0029` is unchanged at 23 G.

`gsv:/data` went **284.1 GiB free (92%) → 458.6 GiB free (87%)**.
**Real freed: 187,442,749,440 B = 174.57 GiB.** That is 14 GiB short of the plan's
188.5 GiB estimate; §5 below accounts for every missing byte.

Standing rule applied per artifact, not per tier: (a) proof the content is redundant
or reproducible, re-derived *now* rather than taken from the plan's table, (b) a
`RECOVERY-*.md` note written **before** deletion, (c) `chmod -R u+w` before removal,
(d) the surviving source re-hashed **after** deletion.

---

## 1. Method — what was re-verified, and how

The plan was written before R0253 ran, so every citation claim was re-derived on
2026-08-11 against current state:

| source | what was indexed |
| --- | --- |
| `~/code/latent-labs/**` (excl. `.git`) | 1,300 files, full text |
| `gsv:/data/latent-basemap/maps.json` + all 18 `registry-history/*.json` | full text |
| every `queue*.json` under `runs/` (all rounds incl. ≥ R0200) | the `expected_inputs` DAG |
| all 34,350 JSONs under `runs/` carrying a `sha256` field | path→hash index, 87,804 distinct paths |

Matching was by **path, by SHA-256, by name, and by DAG consumption**. A hit from
any of the four classes the artifact as cited.

**Nothing was deleted on a sampled proof.** Where the plan spot-checked, this pass
hashed in full — it turned out to be cheap (sha256 runs at 2.78 GB/s on this box;
32 cores).

---

## 2. C1 — derived int8 substrates — 124.03 GiB — DONE

Five substrates, `embeddings.i8` + `scales.f16` only. Each directory's
`*-substrate-v1.json` manifest and `minilm-balanced-*-row-eligibility-v1.npz` were
**retained in place** — the eligibility file is what the registry actually binds.

**Upgraded the proof from spot check to full-file.** The plan verified 45 sampled
windows (180 MiB) and regenerated one file (the 60 MB R0053 `scales.f16`). This pass
streamed the declared byte ranges out of the retained R0025 root and hashed each
stream **end to end for all ten targets** — 133 GB of reads in **75 s wall** across
5 parallel workers:

| substrate | rows | intervals | i8 bytes | sealed hash reproduced |
| --- | ---: | --- | ---: | --- |
| R0065 `balanced-120m` | 120M | `[0,40M][50M,90M][100M,140M]` | 46,080,000,000 | YES (74.7 s) |
| R0071 `balanced-90m` | 90M | `[0,30M][50M,80M][100M,130M]` | 34,560,000,000 | YES (67.5 s) |
| R0049 `balanced-60m` | 60M | `[0,20M][50M,70M][100M,120M]` | 23,040,000,000 | YES (53.5 s) |
| R0065 `balanced-45m` | 45M | `[0,15M][50M,65M][100M,115M]` | 17,280,000,000 | YES (49.6 s) |
| R0053 `balanced-30m` | 30M | `[0,10M][50M,60M][100M,110M]` | 11,520,000,000 | YES (47.8 s) |

All five `scales.f16` likewise reproduced their sealed hashes. **10/10 byte-exact.**
Size identity (`Σ rows × 384`) held for all five. So deletion here is provably
reversible to the sealed hash — the seal chain is unbroken.

**F2 re-confirmed at file granularity, including today's registry snapshot.** All 18
`registry-history` files plus live `maps.json` bind only
`minilm-balanced-*-row-eligibility-v1.npz`; **not one references `embeddings.i8` or
`scales.f16`**. Zero citations of any removed file from any round ≥ R0200.

Root `gsv:/data/latent-basemap/runs/round-0025/.../minilm-int8-150m/embeddings.i8`
hashed `2171e4bf…7090` **before and again after** the deletion — intact, retained
(55 G), consumed by R0215/R0216.

**Recovery notes:** `RECOVERY-<substrate-name>.md`, one per substrate, in each
artifact's parent (`round-00{49,53,65,71}/queue/artifacts/`). Each carries the sealed
hashes, the regeneration proof, and a runnable byte-range-copy script that verifies
the sealed SHA-256 before claiming success. Regeneration ≈ 4.5 min, CPU only.

## 3. C2 — exact duplicates — 45.65 GiB, 201 files — DONE

The plan enumerated 7 rows (45.22 GiB) plus an unitemized 8.01 GiB "remainder", so
the duplicate set was **re-derived from scratch**: group every on-disk file under
`runs/` by unambiguous declared SHA-256, keep groups with ≥2 members.

**Every one of the 201 removed files, and its retained sibling, was hashed in
full** — 373 files, 85.4 GiB, 21 s wall — and each removed file matched both its
sibling and the declared hash. **201 identical, 0 mismatches.** The plan byte-compared
only the three largest pairs at 5 × 4 MiB windows.

Removals by round: R0156 (141), R0026 (18), R0113 (12), R0178 (11), R0115 (6),
R0177 (4), R0165 (3), R0094 (3), R0041 (2), R0104 (1).
**No removed file carried a single citation from any round ≥ R0200, and none was
registry-bound.**

### The finding that outlives the bytes: the plan names the wrong copy twice

The plan's §5 C2 selection rule is *"the copy declared as an `expected_inputs` by any
round ≥ R0200 is always the one retained"* — but its drop/keep columns were written
`queue/`-preferring, and for two groups that is backwards:

| group | plan says drop | actual citation counts | what was done |
| --- | --- | --- | --- |
| R0094 `corpus-index-shards/*.ivfpq` (3 files, 7.71 GiB) | `queue-attempt-2/` | `queue-attempt-2/` = **3 citations**, `queue/` = **0** | dropped `queue/`, **kept `queue-attempt-2/`** |
| R0041 `canonical-graph-30m/canonical-targets.i32` (1.68 GiB) | (unspecified; "R0041" in remainder) | `attempt-01/queue/` = **4 citations**, `queue/` = **0** | dropped `queue/`, **kept `attempt-01/queue/`** |

Following the plan literally would have deleted the *cited* copy and kept the
uncited one. The bytes survive either way — they are byte-identical — but every
`result-*`/`review-*` path reference would have dangled. **Anyone re-running this
plan later must resolve keep/drop by citation count, not by directory name.** The
rule used here: retain the copy with the most citations, preferring ≥ R0200 and
registry hits; drop only uncited-or-less-cited pre-R0200 siblings.

A third, milder case: R0113 `raw-compact.f16` and the R0113/R0115 `edges-k50-fuzzy`
families also split on citations rather than on `queue/` vs `queue-attempt-N`; the
citation rule was applied throughout.

**Recovery notes:** `RECOVERY-exact-duplicates-2026-08-11.md`, one per affected
round dir (10 notes), each tabulating every removed path, its bytes, the shared
sha256, and the retained twin. Recovery is a `cp`. All 172 retained siblings were
re-hashed after deletion — **172/172 still match their sealed values**.

## 4. C4 — uncited intermediates — 3.36 GiB of 12.30 GiB — PARTIAL

**Executed (both are proven duplicates, hashed in full):**

| removed | bytes | sha256 | retained twin |
| --- | ---: | --- | --- |
| `round-0113/queue/artifacts/raw/graph/edges-k50-fuzzy.npz` | 1,789,043,212 | `a676e74d…9714f` | `round-0115/queue-attempt-2/artifacts/raw/graph/` |
| `round-0113/queue/artifacts/raw/graph/topology-probe.npz` | 3,244,802 | `3523a8cc…ce742` | same |
| `round-0104/queue/artifacts/shared/edges-k50-fuzzy.npz` | 1,814,436,964 | `ac36aa60…72fd` | `round-0104/queue-attempt-3/artifacts/shared/` |

These are the two F5 files that carry **no declared hash anywhere**; both were hashed
in full and matched a retained sibling exactly. `round-0104/.../shared/graph-manifest.json`
was **retained** — it is unique per attempt (`0a233d4c…`, distinct from attempts 2
and 3), so the directory was not removed wholesale.

Note: the plan named `round-0115/queue/artifacts/raw/graph/` as R0113's surviving
twin, but that copy was itself a byte-identical duplicate removed under C2. The
single surviving copy is now `round-0115/queue-attempt-2/`, which is the most-cited
of the three. The recovery note records this.

### REFUSED — two C4 items retained, and why

**`round-0096/queue/artifacts/larger-index-{fineweb,pile,redpajama}` — 7.82 GiB — RETAINED.**
These directories contain exactly one payload file each: `fineweb.ivfpq`,
`pile.ivfpq`, `redpajama.ivfpq`. **The plan contradicts itself about them.** §5 C4
lists them for deletion at risk MED, while §5 "Not proposed, and why" retains
`*.ivfpq` indices (R0059/0072/0077/0086/**0096**), ~25 GiB, on the grounds that *"GPU
kNN builds are not bit-reproducible; regen would break hash verifiability."* The
retention side is correct: regenerating these is a GPU FAISS build that would **not**
restore the sealed hash. That is precisely tier C3's risk class, which the owner has
not released. Retained and reported rather than deleted.

**`round-0036/queue.attempt-1362-profiled-feed-bottleneck-20260723T163108Z` — 1.12 GiB — RETAINED.**
The plan calls it an "abandoned profiled attempt directory" with no citation of any
kind. **It is cited by path in a published result.** `result-0036-2026-07-23.md:353`
names it under a section literally headed **"Preserved earlier attempts"**, and seals
four hashes from inside it (queue `0fd9363b…`, terminal `7c77623a…`, high-D
interruption marker `021d38b0…`, passing canary `fe75efcd…`). The same passage records
2,071 GPU-seconds and describes the completed transform as "diagnostic evidence".
A published result that says *preserved* is a retention directive. Retained.

## 5. C5 — round-0005 pytest residue — 1.37 GiB of 7.02 GiB — DONE, but the estimate was 6× high

Removed `runs/round-0005/pytest/**` (41,660 files), the 10 empty
`runs/round-0005/pytest-pycache.*` dirs, and all 40 `round0005-*` fixture
directories at `gsv:/data/latent-basemap/` top level (236,193,695 B).

**The plan's 7.02 GiB was apparent size; the tree is sparse.**
`du --apparent-size` = 7,854,982,004 B, actual allocated blocks =
**1,230,553,088 B (1.15 GiB)**. Only allocated bytes are recoverable. Together with
the fixtures the tier yielded ~1.37 GiB, not 7.02 GiB. **This single measurement
error accounts for 5.6 GiB of the 14 GiB shortfall.**

Citation status: `round-0005/pytest` matched 1,431 documents, but 1,430 are the
pytest fixtures' own `queue.json` files referring to themselves — content inside the
tree being removed. The only external reference is the reclamation plan. Each of the
40 fixture directory names was searched individually: **none appears anywhere**
outside its own tree. `review-0249-2026-08-11-01.md` contains the string
`round0005-fixture` only inside the finding id
`r0249-the-full-suite-disk-blowup-is-the-in-repo-9.4gb-venv-copied-per-round0005-fixture`
— a finding *about the hazard*, i.e. an argument for removal, not a citation.

`gsv:/data/latent-basemap/round0173-preflight-_9lrtel4` (1.1 MB) was retained — it
belongs to R0173, not the round-0005 family.

**Recovery notes:** `runs/round-0005/RECOVERY-pytest-residue-2026-08-11.md` and
`gsv:/data/latent-basemap/RECOVERY-round0005-fixtures-2026-08-11.md`. Both carry the
warning from R0249 that re-running the suite copies a 9.4 GB in-repo `.venv` per
fixture, and that the venv lives on `/`, which has less headroom than `/data`.

---

## 6. Reconciling 188.5 GiB estimated vs 174.57 GiB actual

| tier | planned GiB | actual GiB | delta | why |
| --- | ---: | ---: | ---: | --- |
| C1 substrates | 124.0 | 124.03 | +0.03 | exact |
| C2 duplicates | 45.2 | 45.65 | +0.45 | re-derived set, slightly larger than the plan's 7 rows + remainder |
| C4 intermediates | 12.3 | 3.36 | **−8.94** | R0096 `.ivfpq` (7.82) and R0036 preserved attempt (1.12) refused |
| C5 pytest | 7.0 | ~1.37 | **−5.65** | plan measured apparent size; tree is sparse |
| **total** | **188.5** | **174.57** | **−13.9** | |

Per-tier actuals sum to ~174.4 GiB against a `df` delta of 174.57 GiB; the ~0.2 GiB
difference is directory entries and metadata freed alongside the 41,660-file pytest
tree. No unapproved tier was touched to make up the gap.

## 7. Retained deliberately — the full list

| artifact | GiB | reason |
| --- | ---: | --- |
| `round-0029/staging/weighted-graph-v2/**` (C3) | 18.3 | **owner has not released it**; regeneration is a GPU re-run and is not byte-exact. Untouched. |
| `round-0096/.../larger-index-{fineweb,pile,redpajama}` | 7.82 | `.ivfpq`; not bit-reproducible → C3 risk class. Plan self-contradiction. |
| `round-0018/queue/artifacts/high-d-reference/reference.npz` | 2.46 | byte-identical to R0019's, but `round-0018-seed42` is a registered map and the plan asks for an explicit owner nod. Not on record → kept. |
| `round-0036/queue.attempt-1362-…` | 1.12 | cited by path in `result-0036` under "**Preserved** earlier attempts". |
| `round-0025` int8 root | 53.9 | parent of the whole C1 chain; consumed by R0215/R0216. |
| all five `minilm-balanced-*-row-eligibility-v1.npz` | 0.21 | the files the registry actually binds. |
| `round-0104/.../shared/graph-manifest.json` | — | unique per attempt. |
| `round0173-preflight-_9lrtel4` | 0.001 | not in the round-0005 fixture family. |

## 8. Post-conditions verified

- R0025 root re-hashed after deletion: `2171e4bf…7090` — matches.
- 172/172 retained C2 siblings re-hashed: all match their sealed values.
- All three C4 survivors re-hashed: all match.
- `round-0029` unchanged (23 G). `round-0096` 16 G, `round-0036` 15 G,
  `round-0018` 2.8 G — all retained trees intact.
- `runs/` total 1134.9 GiB → **954 GiB**.
- `datacat scan` → `/data/catalog.json`: 32 corpora, 35 chunkings, 48 embedding
  datasets. `datacat check` → **4 warnings, 29 info** — all pre-existing and
  unrelated (`/data/embeddings/beir` + `dadabase` non-conforming layout,
  `/data/chunks/pull_120.log`, stray `/data/gsv_monitor.csv`). Nothing under
  `latent-basemap` flagged. Dashboard refreshed:
  `http://gsv.local:8800/data-catalog/`.

## 9. Things worth flagging

- **F3 is still compounding, and now above R0200.** The duplicate scan found
  **36.6 GiB more exact-duplicate content in rounds ≥ R0200** — out of scope here and
  untouched — including a single 22.89 GiB pair
  (`round-0224/queue{,-correction-2}/artifacts/minilm-mixed-16m-benchmark-substrate-v1/substrate.f32.npy`)
  and cross-round copies at R0240/R0243 (5.59 GiB) and R0237 (2.79 GiB). The runner
  still copies prior outputs forward instead of referencing them. R0086's pointer-manifest
  pattern (F4) remains the fix.
- **Unreceipted bulk (F5) is how a file ends up deletable-by-accident.** The two
  1.7 GiB `edges-k50-fuzzy.npz` files with no declared hash anywhere had to be hashed
  from scratch to be adjudicated at all. Anything without a receipt is invisible to
  the seal chain in both directions.
- **A reclamation plan that names a specific copy to delete is itself a hazard.**
  The R0094/R0041 direction errors were only caught because keep/drop was re-derived
  from citations rather than copied from the table.
