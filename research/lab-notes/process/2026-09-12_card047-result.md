# Card047 — formatting markers are common in the stored multilingual chunks

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card047-format-markers/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/card047-score.json`.

A prospective fixed sample selected 1,200 rows uniformly without replacement from each of the 20 stored 750,000-row multilingual blocks, seed47047. IDs and the source-manifest hash were written before reading text. This covers 24,000 stored chunk rows, not raw documents or all FineWeb2. Only derived marker counts and hashes are public; sampled source text remains local.

The heavy-spacing marker requires at least 20 adjacent-or-ASCII-space-separated character pairs in the declared ranges U+3400–U+9FFF and U+3040–U+30FF, with at least 80% separated by spaces. It is a fixed descriptive detector, not a general Unicode parser, a corruption classifier or a language-comparable quality score. Literal `[UNK]` and a leading `##` are separately counted.

Chinese has 1,119/1,200 heavy-spacing markers: **93.25%**, Wilson95% interval **[91.69%,94.54%]**. All 810 sampled rows with recorded token count500 meet the marker. The shorter-recorded-window stratum is also 309/390 (79.23%), so “under500” must not be treated as proof of a short original document or unchanged raw text. Tail windows can also have been decoded.

Across the balanced sample, 9,497/24,000 chunks contain literal `[UNK]` (**39.57%**) and 5,769 begin with `##` (**24.04%**). Chinese unknown-marker occurrence is 60.58%; Vietnamese 57.75%; Japanese 33.33%. Japanese meets the particular heavy-spacing threshold in only 7/1,200 rows. That threshold depends on writing system and does not establish Japanese formatting is harmless; Card045 independently measured Japanese embedding sensitivity.

| Language block | Heavy CJK spacing | Literal `[UNK]` | Leading `##` |
| --- | ---: | ---: | ---: |
| ml-arb_Arab | 0.00% | 20.92% | 33.17% |
| ml-ces_Latn | 0.00% | 36.33% | 27.75% |
| ml-cmn_Hani | 93.25% | 60.58% | 1.08% |
| ml-deu_Latn | 0.00% | 29.58% | 16.33% |
| ml-ell_Grek | 0.00% | 33.83% | 39.50% |
| ml-fra_Latn | 0.00% | 45.42% | 11.08% |
| ml-hin_Deva | 0.00% | 29.08% | 26.58% |
| ml-ind_Latn | 0.00% | 39.58% | 21.58% |
| ml-ita_Latn | 0.00% | 52.67% | 13.75% |
| ml-jpn_Jpan | 0.58% | 33.33% | 22.17% |
| ml-kor_Hang | 0.67% | 62.75% | 36.42% |
| ml-nld_Latn | 0.00% | 31.92% | 14.08% |
| ml-pol_Latn | 0.00% | 39.75% | 29.67% |
| ml-por_Latn | 0.00% | 35.42% | 14.08% |
| ml-rus_Cyrl | 0.00% | 44.08% | 29.92% |
| ml-spa_Latn | 0.00% | 27.25% | 13.33% |
| ml-swe_Latn | 0.00% | 30.67% | 18.67% |
| ml-tha_Thai | 0.00% | 36.50% | 70.42% |
| ml-tur_Latn | 0.00% | 44.00% | 31.67% |
| ml-vie_Latn | 0.08% | 57.75% | 9.50% |
| equal_block_pool | 4.73% | 39.57% | 24.04% |

The recorded500-token stratum contains 14,859 sampled rows; none has a recorded count above500. Full-string and first3,000-character-prefix results, every language/token-count stratum and Wilson intervals are persisted. Prefix marker rates can differ when the original embedding job's character slice excludes later content. The balanced all-row pool also corresponds to equal weights for these equal-size blocks; conditional token-count strata have their own observed language mixture.

Independent74,227-check audit passes: all24,000 text hashes and full/prefix marker records were recomputed with a scalar character scanner, all proportions and intervals were rechecked, and five original parquet rows per language were reread. All100 original joins match; adjacent-row controls differ. Read/score elapsed29.96 s, audit27.82 s, CPU only. Fourteen counting/threshold canaries also pass, issued after the read without any rule change.

These rates strengthen the practical motivation for raw-text preservation. They do not identify which unknown markers were already present in original text, quantify semantic damage, prove a retrieval improvement, or explain the earlier map-update losses. Source-document provenance is unavailable in the stored chunks. Card046's offset-based utility is prospective; a matched raw-document experiment is still needed.
