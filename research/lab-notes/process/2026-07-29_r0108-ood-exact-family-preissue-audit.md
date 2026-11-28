# R0108 held-out OOD exact-family pre-issue audit

Date: 2026-07-29 UTC

This audit ran before any R0107 model, R0108 transform, language score, or
atlas decision existed. It checks whether the already registered seed-108
held-out selector can leak identical stored embeddings across its 49,500-row
corpus and 500-row query sides.

## Method

For each of the nineteen in-mix FineWeb2 languages, reproduce the fixed
selection from rows after the R0087 training prefix. Reproduce the same
50,000-row split over the full held-out `pol_Latn` source. Candidate repeated
families are found by equality on 32 fixed dimensions, then every candidate
group is split by complete stored-row bytes. Identical rows necessarily match
the 32-position projection, so the candidate screen cannot miss an exact
family; complete-byte verification prevents projection collisions from
creating false families.

The implementation at
`c88641c1a49f67feac40b495effaffa7a6546222` repeats and seals this audit
inside R0108 before it computes high-D truth. A language cell fails closed if
any exact family crosses the corpus/query split. Dadabase, TREC-COVID, and
held-out FineWeb map cards report the same diagnostic without making it a new
quality gate.

The final R0108 science commit
`4b72dfbe9f0ad2ae39089384f08bfeb53f1b4294` also binds projection IDs to
embedding rows before scoring or publication: both ID arrays must be
one-dimensional, match their vector counts, be internally unique, and be
disjoint across corpus/query. The immutable TREC-COVID inputs satisfy this
guard (171,332 unique corpus IDs, 50 unique query IDs, zero overlap).

The current prepared branch head
`efd9bd3cb31994d73b9a18c4bbf3734134124f90` merges that unchanged OOD
science onto the current prepared R0107/R0106 ancestry. It also corrects the
separate core-geometry diagnostic to load R0106's positive fuzzy memberships
as a variable-width edge stream. Eliminated fp32-zero memberships are padded
only for array storage and are not misreported as the complete fixed-width
pre-fuzzy kNN topology. The same release replaces two false “production
convention” labels with the reviewed `embedding_prompt="raw"` /
`prompt_applied=false` stamp and forces registry artifacts to state that
`"Document: "` transfer is unresolved and production readiness is false.
These corrections do not change an OOD selector or numeric metric.

## Observed selector facts

- 20 panels, 1,000,000 selected rows total: 990,000 corpus rows and 10,000
  query rows.
- 17 nontrivial exact families containing 34 rows total.
- Every family has size two.
- Zero exact families cross a corpus/query split.
- Zero query rows have an exact corpus copy.
- `pol_Latn` has zero nontrivial exact families in its selected panel.
- Nonzero within-corpus family counts are: `arb_Arab` 1, `ces_Latn` 1,
  `hin_Deva` 6, `jpn_Jpan` 1, `kor_Hang` 4, `rus_Cyrl` 1, `spa_Latn` 1,
  `tha_Thai` 1, and `tur_Latn` 1.
- The complete twenty-panel audit took 2.707 seconds with CUDA hidden.

## Interpretation

The frozen OOD selector is not materially duplicate-skewed and has no exact
family leakage into its queries. Keeping the 17 size-two corpus-only families
is preferable to changing the registered sample: they affect 0.0034% of
selected rows and cannot create an exact-copy query hit. Runtime enforcement
still matters because row-disjoint receipts alone would not prove this fact
if a source or selector changed.

No KPI, threshold, model choice, or observed map outcome was changed by this
audit.
