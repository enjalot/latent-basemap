# Plan: the CLIP basemap (owner-directed 2026-08-16)

**Status: PLAN. Execution begins after the 100M MiniLM flagship completes and
the second 4TB drive lands in gsv.** Goal, in the owner's framing: a
compelling image-based demo (the visual face of the atlas) that is also
practical for the many corpora people have already embedded — accepting that
we can't serve every encoder, and weighting "best demo on a well-regarded
model" above raw coverage.

## 1. The model choice: age vs effectiveness

Embedding-model market share behaves like infrastructure, not like
benchmarks: the model that was *first and good enough* accumulates embedded
corpora, tutorials, and indexes, and every already-embedded corpus is a
switching cost. A basemap's practicality is proportional to the volume of
vectors that already live in its space — so age is not a defect here, it's
the moat. Effectiveness matters for the demo (retrieval quality = how
"right" the map feels when you teleport), and for how long the choice stays
defensible.

| candidate | dim | year | installed base | quality today | browser text encoder | verdict |
| --- | :-: | :-: | --- | --- | --- | --- |
| **OpenAI CLIP ViT-L/14** | 768 | 2021 | **largest by far** — the canonical "CLIP"; LAION-5B's public index + precomputed embeddings are this space; SD-era ecosystem gravity; countless research corpora | good, not SOTA; 77-token text cap; weak fine-grained/text-in-image | ~123M params → ~60 MB int8, transformers.js supports | **flagship** |
| OpenCLIP ViT-L/14 or H/14 (laion2b) | 768/1024 | 2022 | moderate — clip-retrieval users, some research | a notch above OpenAI L/14 | same order | incompatible space with OpenAI's; splits the installed base without beating SigLIP2 on quality — dominated |
| SigLIP 2 (so400m / base) | 768/1152 | 2025 | small but growing fast (the default inside modern VLMs) | **best available** | base is feasible | the *second* basemap, not the first — see below |
| MobileCLIP S1/S2 | 512 | 2024 | small | good for size; demo-optimal weights | tiny (~25 MB) | demo-only appeal; no corpus moat |

**Recommendation: OpenAI CLIP ViT-L/14 for the flagship.** The reasoning
against the obvious "newest is best" pull:

- *Practicality is maximized*: the largest pool of already-embedded vectors
  in the world in one space, including LAION-5B's public precomputed
  embeddings — which also means we can assemble a huge training substrate
  **without downloading or embedding the images ourselves** (§3).
- *Well-regarded is satisfied*: "CLIP" without qualification means this
  model; the demo headline "a world map for CLIP space" reads instantly.
- *The demo ceiling is set by data curation more than encoder quality* at
  our map granularity: layout quality comes from the kNN structure, and
  L/14's neighborhoods are solid; SigLIP2's edge (fine-grained, OCR-ish
  queries) shows up mostly in retrieval tails the map doesn't surface.
- *The program is encoder-agnostic*: input_dim is a constructor arg; once
  the image pipeline exists, a SigLIP2 basemap is an incremental release
  (new substrate + rerun), positioned for where new projects are going.
  Ship L/14 first (capture the installed base), SigLIP2 second (capture
  the future) — the tradeoff resolved by sequencing instead of choice.

## 2. The modality gap (the one genuinely new design problem)

CLIP image and text embeddings occupy two disjoint cones (the "modality
gap"). A head trained on image embeddings only would treat typed-text
queries as out-of-distribution input — teleport would land somewhere, but
on no calibrated geography. Options, to be settled by a 2M sandbox before
anything scales (same gating discipline as the MiniLM program):

- **A (baseline): image-only substrate**, text queries projected raw.
  Cheapest; risk = text lands in a systematic offset region.
- **B: gap-centering at query time** — subtract the modality-mean vectors
  (computed once from a paired sample) before projection; keeps the map
  image-pure, moves text into the image cone. Cheap, well-precedented.
- **C: mixed substrate** — train on images + a caption/prompt corpus so
  the map has both modalities natively (fneg and the kernel are
  indifferent). Risk: the gap becomes a *feature of the map* (a text
  continent), which may actually be a compelling demo ("the text shore").
- Sandbox arms A/B/C at 2M, judged on: where held-out captions of known
  images land vs their images (paired-landing distance), plus the standard
  instruments. Decision rule written before the runs, as usual.

## 3. Training data mix

Two layers with different jobs, mirroring "frame vs data":

**Layer 1 — the substrate (frame training; embeddings only, no images
needed).** Availability audit COMPLETE (2026-08-16, verified live —
authenticated 404 checks + range-request header parses; process log:
`logs/process/2026-08-16_laion-embeddings-availability.md`). The original
LAION embedding repos are deleted (authenticated 404, not gated) and
Re-LAION ships metadata only — but two legitimate sources in exactly our
space (OpenAI ViT-L/14, 768-d fp16) survive, both verified downloadable
today:

- **Primary: SISAP Indexing Challenge redistributions**
  (`Coda-Research-Group/SISAP_2023_Indexing_Challenge`, ungated HF) —
  `laion2B-en-clip768v2` at **100M (156.9 GB) / 30M (46.7 GB) / 10M**
  single-file fp16 h5, drawn from LAION's released ViT-L/14 embeddings;
  the 2024 repo adds public query + gold-standard kNN files (free
  benchmark truth for our graph-recall receipts). Limitation: vectors
  only, no URLs/captions — fine for frame training (Layer-1 rows are
  coordinates-only), but these rows carry a single "web" corpus tag.
- **Secondary/complement: DataComp medium pool**
  (`mlfoundations/datacomp_medium`, ungated, CC-BY-4.0 metadata) —
  `l14_img` fp16 768-d members inside per-shard npz, 128M rows; the npz
  members are STORED uncompressed, so a 50M slice ranges out at ~74 GB
  without pulling full shards. Rows pair with parquet captions/URLs
  (which SISAP lacks) — the caption-bearing companion for probes and the
  option-C text side. Provenance note: a 2025 study reported CSAM
  findings in CommonPool; stick to the medium pool with research-safe
  filtering practice and record the hygiene posture in the round docs.

Fallbacks (not needed): Re-LAION-2B-research-safe URLs + self-embed
(463 GB gated metadata + the full download/GPU cost); LAION-400M B/32
torrent (wrong space, unfiltered — rejected). The Re-LAION rebuilt faiss
index (768-d, header-verified) exists but is PQ-lossy — retrieval, not
substrate.

**Immediate consequence for sequencing: the SISAP-30M file (46.7 GB, one
ungated download) fits current /data with room to spare — the CLIP 2M
sandbox no longer waits for the new drive.**

**Layer 2 — the displayable demo corpora (we embed + thumbnail these; they
carry the visual demo).** License audit COMPLETE (2026-08-16, verified
against live terms pages; full report in the audit log). Organized in
display-safety tiers:

*Tier 1 — CC0/public-domain, zero attribution machinery (~4–5.7M images):*

| corpus | ~size | access | notes |
| --- | ---: | --- | --- |
| Smithsonian Open Access | 2.8–4.5M | S3 `smithsonian-open-access`, no-sign | CC0 both media + metadata; GitHub repo archived — use the bucket + api.si.edu |
| Rijksmuseum | ~0.75M | Data Services API + dumps (free key) | CC0/PDM; credit "Rijksmuseum Collection" if sourced via API (footer + tooltip) |
| The Met Open Access | ~0.4M | GitHub CSV + keyless API (≤80 rps) | CC0; `isPublicDomain:true` works only |
| Art Institute of Chicago | ~0.05M | nightly JSON dumps + IIIF | PD-flagged works; CORS-enabled IIIF (they affirmatively support in-browser display) |
| DiffusionDB prompts (text, if option C) | 1.8M unique | HF `metadata.parquet` | CC0 incl. prompts; needs a content/taste filter (NSFW-ish text, living-artist names) |

*Tier 2 — display OK with per-thumbnail credit tooltip (pushes past 20M):*

| corpus | ~size | notes |
| --- | ---: | --- |
| iNaturalist open data, CC0+CC-BY subset | tens of M (≈30% of bucket; exact from `photos.csv`) | public S3 with PRE-SIZED thumbs (100/240/500px — hotlinking the bucket is the designed usage, sidesteps rehosting questions); per-photo "© observer, license" credit |
| WIT / Wikimedia Commons, PD+CC-BY subset | ≤11.5M (subset after license join) | heaviest attribution engineering: WIT TSVs carry no license field — join per-image author+license via Commons API `extmetadata`; rehost own 128px thumbs (hotlinking discouraged); caption text is CC BY-SA if republished |

*Tier 3 — only while the demo is strictly non-commercial:*
ABO (0.4M product images, **CC BY-NC 4.0** — verified NC, not plain BY;
3 GB pre-sized small-image tar) and iNat's NC photos (~70% of the bucket).
Tier 3 hard-couples the demo to non-commercial status — include only with
that accepted, and design packs so Tier 3 can be dropped cleanly.

*DROPPED from display: Unsplash.* The Full-dataset terms prohibit
publishing any portion of the Licensed Data without written permission,
and the Unsplash License separately prohibits replica-service photo
compilations — a public thumbnail map fails both. (Training-only use
behind the scenes is permitted non-commercially if approved, but a
display-keyed corpus it cannot be. Ask for written permission later if
the photography region feels thin.)

Layer-2 total ~20–25M images we embed ourselves; substrate = Layer 1 +
Layer 2 (Layer 2 rows carry a displayable flag + tier + thumbnail
pointers; Layer 1 rows are coordinates-only, exactly like non-sidecar
points today). Attribution is a pack-format feature, not an afterthought:
the sidecar carries per-image {author, license, source URL} for Tier 2 so
the viewer tooltip renders credits mechanically. Target flagship
substrate: **50M rows** (a deliberate step below MiniLM's 100M — the
demo, not the scale record, is the goal here; §5 costs both).

## 4. What the demo adds beyond the text basemap

- Bin previews become **thumbnail mosaics** (the pack's samples/snippets
  machinery with an image sidecar instead of text); point tap = full
  thumbnail + source link + caption.
- Teleport gets *visual* payoff: type "foggy harbor at dawn" → fly to a
  coast of actual foggy harbors. The browser stack is the proven one:
  transformers.js CLIP text tower (int8, ~60 MB) + the ONNX head.
- Corpus filter = continents toggle (museums / nature / products / web).
- Optional flourish: image-upload projection (embed client-side with the
  quantized image tower, ~90 MB more, explicit-load) — "drop a photo on
  the map."

## 5. Local work inventory

**Code (small — the program is nearly encoder-agnostic):**
- Trainer/graph/instruments/packs: input_dim 384→768 is config; host-int8
  encoder is per-row and dim-agnostic; collapse/fog/purity/FFR unchanged;
  cuML references fit to ~6M at 768-d (VRAM ceiling halves vs 384-d).
- New: image-embed pipeline (OpenCLIP inference wrapper in the
  latent-data-modal local-port style; ~1K img/s fp16 expected on the 5090
  → 25M images ≈ 7 h GPU); img2dataset download+resize jobs (bandwidth-
  bound, days, CPU); thumbnail sidecar in map_pack (offsets + webp blob —
  the text-sidecar pattern with bytes swapped) + viewer mosaic/preview
  rendering; LAION shard sampler (stream parquet+npy → our memmap layout).

**Disk (fits the new 4TB drive with headroom):**

| item | est. |
| --- | ---: |
| Layer-1 embeddings, 50M × 768 fp16 (+int8 copy) | ~77 + 38 GB |
| Layer-2 raw downloads @224–256px (25M) | ~500–700 GB |
| Layer-2 our embeddings (fp16) | ~38 GB |
| Thumbnails for packs, 25M @ ~12 KB webp | ~300 GB |
| Graph, checkpoints, packs, working space | ~200 GB |
| **total** | **~1.2–1.4 TB** |

**Sequencing (nothing here blocks the MiniLM program):**
1. Now (background): LAION-embedding availability audit + license-terms check for
   Unsplash/iNat demo display (CPU, while 100M trains).
2. Drive lands: Layer-2 downloads start (bandwidth-bound, runs for days
   unattended); LAION sample lands.
3. Sandbox: 2M CLIP rung — modality-gap arms A/B/C + kernel sanity (does
   the promoted recipe transfer? expect yes; verify, don't assume) +
   fresh instrument references for 768-d substrate.
4. Ladder per the standing protocol: 2M → 6.25M → 25M → 50M with
   pre-registered gates fit per family (this is a NEW family — no MiniLM
   floors carry over, per the calibration law).
5. Pack + demo + (if option C) the text-shore reveal.

## 6. Open questions (owner, at execution time)

- Substrate scale: 50M proposed; 100M possible if the LAION sample is
  clean and the drive holds (+~120 GB embeddings, +~10 GPU-h ×2-dose).
- English-only first pass vs multilingual sample from the start.
- Image-upload projection in v1 of the demo or deferred.
- Whether SigLIP2 basemap follows immediately (same Layer-2 corpus reused
  — only re-embedding + retraining, no re-download).
