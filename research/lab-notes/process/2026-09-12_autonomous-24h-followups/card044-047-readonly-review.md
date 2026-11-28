# Cards 044–047 — read-only numerical/claim/code review

**Reviewer:** basemap-runner (read-only). No edits/launches/scoring; 034/038/040 runtimes+scorers and active
033 untouched; no embeddings/downloads/GPU. Verified the four result files against their evidence
(card045-score.json, card047-score.json, card047-marker-canary.json), the card definitions, and the
prospective chunker at `card046-chunker-code` commit `6d7a18a` (`research/preserve_text_spans.py` + tests).

## Bottom line
The formatting probe (045) and marker prevalence (047) **do NOT support any stronger semantic/retrieval
claim, and none is made.** All four cards scope themselves to a **motivation for raw-text preservation**, and
each states plainly it does not prove retrieval improvement, quantify semantic damage, measure corpus
prevalence of a defect, establish a map promotion, or explain Card004's language-update losses. Numbers
reproduce; the chunker is sound. The findings are appropriately hedged; the notes below are confounds to keep
explicit and two small consistency fixes — not overclaims.

## Numbers verified (recomputed)
- 047 literal `[UNK]` 9,497/24,000 = 0.3957 ✓; Chinese heavy-spacing 1,119/1,200 = 0.9325 ✓; Chinese
  recorded-500 stratum 810/810 meet the marker ✓; under-500 stratum 309/390 = 0.7923 ✓. Wilson intervals
  present per stratum; balanced pool = equal-weight over 20 equal blocks (stated).
- 045 Chinese cos-to-stored after decode mean 0.81285 (CI [0.777,0.849]); after space-removal 0.98531; paired
  Chinese cosine gain +0.17246 [0.137,0.208]; Japanese +0.06946 [0.052,0.088]; Vietnamese ~unaffected. All
  match card045-score.json.
- 044/047 identity joins: 144/144 (044) and 100/100 (047) original joins match; adjacent-row controls differ.

## Confounds — correctly flagged; keep explicit
1. **Markers are measured on already-DECODED stored chunks, not raw documents.** 044 established the existing
   chunker decodes token IDs for long windows (inserts CJK spaces, emits `[UNK]`), and raw characters "cannot
   generally be recovered." Therefore 047's `[UNK]`/heavy-spacing prevalence **cannot separate markers present
   in the original text from markers introduced by the decoder.** 047 says exactly this ("do not identify
   which unknown markers were already present in original text"; "'under 500' must not be treated as proof of
   … unchanged raw text"). The title is accurately scoped to *stored chunks*. Recommend the queue summary keep
   that scoping — 39.57% `[UNK]` is not "39.57% of documents are corrupted."
2. **045's decode damage is SIMULATED on short chunks, not directly measured on the long chunks that were
   actually decoded.** Short stored chunks are raw (preserved); the probe applies a decode round-trip to them
   to estimate the effect on long windows whose raw text is lost. Plausible and card-flagged ("eligible short
   stored chunks, not recovered raw source documents or a representative sample"), but it is an inference, not
   a measurement of the deployed long-chunk embeddings.
3. **Cross-language marker rates are writing-system-dependent, not comparable quality scores.** Japanese
   heavy-spacing 0.58% is a threshold artifact (kana/kanji spacing), NOT evidence Japanese is unharmed — 045
   independently shows Japanese cosine does move (+0.069). 047 states this; the per-language table column must
   not be read as a quality ranking.
4. **Japanese map-movement is not established** (045): cosine improves but anchored-map movement CI crosses 0
   (−0.00473 [−0.081,0.079]) and the frozen head's Japanese mean movement slightly increases. Correctly
   summarized as "closer encoder vectors do not guarantee closer map coordinates." No map benefit is claimed.
5. **044's topical-link reading is qualitative** (one flood-relief example, B250/B2000 1.0→0.9333 under a
   Chinese-only relocation). Explicitly "not independently labeled semantic relevance or a prevalence
   estimate," and "does not establish that every lost encoder neighbor is useful." Appropriately weak.

## Chunker review — `research/preserve_text_spans.py` (commit 6d7a18a)
Correct and well-guarded; matches the card046 claims:
- **Never decodes token IDs** — slices ORIGINAL characters `text[offsets[start][0] : offsets[end-1][1]]`
  (fast-tokenizer offset mapping), so it structurally cannot reintroduce the 045 decode damage; documented
  that it "cannot recover characters lost by an earlier decoder."
- **Provenance complete**: document_sha256, char_start/end, source_token_start/end, source vs re-tokenized
  counts recorded separately, deterministic `chunk_id = sha256([source_id,document_id,source_hash,char_start,
  char_end])`, input_line source order, tokenizer_id/window params.
- **Fail-closed**: requires a fast tokenizer; rejects non-monotonic or `not (0<=start<end<=len)` offsets;
  type/range-checks window args; empty/whitespace-only text yields nothing.
- **Atomic publish**: writes a temp file, `os.fsync`, `os.link` to the destination, refuses if the output
  exists (FileExistsError) and unlinks the temp in `finally` — a competing writer or malformed input cannot
  expose a partial dataset. Verified by tests `failed_input_never_publishes_partial` +
  `publication_race_preserves_other_output`.
- **Tail correctness (checked by hand)**: the skipped tiny tail (`end-start < overlap_tokens`) is always
  already covered by the previous window's overlap, and `end == len(ids)` breaks after the terminal window ⇒
  no dropped characters. `enumerate(range(0,len(ids),stride))` with `stride = max-overlap` is standard.
- 8 tests cover: short-source exact, CJK/unknown-char survival, span identity+tail, bad-offset rejection,
  bad-window rejection, JSONL order/CLI/no-overwrite, failed-input cleanup, publication-race.
- **Minor, benign notes (not defects):** (a) tokens with a zero-width offset (start==end) would raise
  "invalid offset" — fail-closed, fine for the pinned mBERT but worth noting if the tokenizer changes;
  (b) short docs keep outer whitespace (char span 0..len) while long-window edges omit outer whitespace — an
  intended, documented asymmetry. `chunker.py` in the same dir is the OLD decode-based chunker (the 044/045
  bug source), not this deliverable — left unchanged, as intended.

## Consistency fixes to consider
- `card045-score.json` and `card047-score.json` both carry `status: "SCORED_AUDIT_PENDING"`, while the
  result.md files report the independent audits (374-check for 045, 74,227-check for 047) as PASSED. The
  machine-readable status lags the narrative — recommend reconciling so a downstream reader isn't misled about
  audit state.

## What none of these establish (state plainly)
Whether preserving raw characters actually **improves** retrieval/map quality. That needs a matched
raw-document re-embed + independent semantic/retrieval evaluation — which all four cards say is still
required. 044/045/047 are motivation and diagnosis; 046 is prospective implementation readiness. No promotion,
public-default change, or corpus/queue change is implied, and none is claimed.

---

## Corrections (2026-09-12, from root feedback; original preserved above)

Three claims above were too strong or misattributed. Corrected:

1. **Retract "short stored chunks are raw (preserved)."** The under-500-token stored rows are NOT proven raw
   or unchanged — a decoded tail window can also be short, and the 045 panel *selected naturally-formatted CJK
   inputs with explicit-marker exclusions*, not documented raw-source character spans. So 045's "stored text"
   baseline is itself of unverified provenance. This does not change 045's arithmetic, but it **weakens the
   inference further**: the probe applies a decode round-trip to stored short chunks whose own rawness is
   unestablished, so it is a diagnostic of tokenizer-round-trip sensitivity, not a measurement of damage
   relative to confirmed original text. (Confound #1/#2 above stand; the specific "short chunks are raw"
   wording is withdrawn.)
2. **Chunker attribution fix.** The original PRODUCTION multilingual chunker is
   `/home/enjalot/code/latent-data-modal/chunk_multilingual.py` — NOT the `chunker.py` in the new research
   directory. My line calling the research-dir `chunker.py` "the OLD decode-based bug source" is withdrawn;
   the production decode behavior lives in `chunk_multilingual.py`. The reviewed deliverable
   (`research/preserve_text_spans.py` @6d7a18a) is unaffected and my assessment of it stands.
3. **Qualify "no dropped characters."** The chunker preserves characters only WITHIN the stated selected
   character spans; outer whitespace and tokenless gaps (around/between token offsets) can be omitted, as
   documented. My tail analysis shows no *token-window* coverage gap, but that is not a guarantee that every
   document character appears in some chunk. "No data loss" should read "no loss within the selected spans."

**Status nit resolved:** root has written `card045-closeout.json` / `card047-closeout.json` recording the
audited status while preserving the immutable producer-score hashes, which addresses the "SCORED_AUDIT_PENDING"
consistency point above. No scores or runtimes were modified by this review.
