# Part L, L3: places and names

**Why.** Containers (Leiden over centroids) cover every row but have unstable edges. J2's EVoC cores are stable and cover about half the rows. L3 lays the cores over the working builds as places, measures how compact they are on the map against containers, names them with a local model, and tests the names.

**Run.**
- **Passages and shapes** (CPU): 2026-11-17 7:40 PM to 2026-11-18 12:49 AM Eastern.
- **MONET contact sheets:** November 17, 7:38 PM.
- **Names:** after the crash, on 2026-11-19, 4:10 to 4:22 AM Eastern, the 150 level only.

Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/l3places.py`, lanes `l_cpu3.sh`, `l_cpu3b.sh`, `l_names.sh`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/l/l3/<space>/`.

**Not run:**
- **Names at the 2,048 level:** recovery decision D3, the 30 GPU-hour ceiling. The recovery instructions limited naming to the 150 level. At the measured rate (about 1.3 s per name), the 2,048 level for both text spaces would be about 1.6 GPU-hours of names plus about 0.5 of tests, which would have fit (Part L stands at 24.12 h).
- **The seed test at 2,048.**
- **Leaves for OpenAlex:** no Q9 leaf file exists for it.

Three earlier naming attempts on November 18 saved nothing. The code now checkpoints every 100 places.

## How much of each collection sits in places

A row is in a place when its Q10 centroid is a core centroid of that place.

| Space | Rows | Places at ~150 | Share of rows | Places at ~2,048 (with a parent at 150) | Share of rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM 84.7M | 84,674,573 | 83 | 54.7% | 2,747 (1,503) | 47.2% |
| OpenAlex 18.27M | 18,273,675 | 109 | 57.4% | 1,682 (943) | 49.0% |
| MONET 69.7M | 69,722,800 | 128 | 67.8% | 1,471 (959) | 57.3% |

## Shape on the map (working build; flat and network positions in `shape.json`)

The table uses hunt-lab's measures: hull purity (the share of rows inside a hull that belong to it) and the share of rows inside three or more hulls. It covers the hull of the densest 30% and the hull of all members, for places at 150 and for Leiden containers at the same grain (158 to 162). Each sample is 1.1 to 2M rows.

| Space | Places, densest 30%: purity / in 3+ hulls / in none | Containers, densest 30% | Places, all members: purity / in 3+ | Containers, all members |
| --- | --- | --- | --- | --- |
| MiniLM | **81.7%** / 0.0% / 60.1% | 64.3% / 5.0% / 39.7% | 1.3% / 98.2% | 0.7% / 99.2% |
| OpenAlex | **84.5%** / 0.9% / 64.2% | 70.1% / 2.0% / 52.2% | 1.6% / 97.2% | 1.0% / 98.5% |
| MONET | **91.1%** / 0.2% / 68.2% | 85.0% / 0.6% / 59.7% | 1.2% / 97.4% | 0.9% / 98.2% |

- **A place's dense hull is cleaner than a container's**, by 6 to 17 points of purity, and almost never overlaps two others. Whole memberships are not convex for either: hulls of all members contain mostly other rows.
- **Positions:**
  - The network's positions give the cleanest dense hulls: MiniLM 86.9 and 73.2, OpenAlex 86.0 and 71.2, MONET 94.1 and 88.3, for places and containers.
  - The flat fine file is in between (MiniLM 83.8, MONET 93.1 for places).
  - The working build is the least clean, by 1.5 to 5 points for places and 1 to 9 for containers.
- **Is a container's densest 30% its core?** Mostly.
  - The share of a container's densest 30% that lies in places (median over containers) is 71.1% on MiniLM, 69.8% on OpenAlex and 88.4% on MONET.
  - For a container's whole membership it is 55.8%, 57.0% and 68.2%.
- **Outline without a hull (Q9 centroid leaves):**
  - A leaf "belongs" to the place holding most of its rows.
  - At 150, a place keeps 71.1% (MiniLM) and 88.2% (MONET) of its rows in leaves it owns.
  - The median owned leaf is 85.7% and 98.8% that place's.
  - At 2,048: 55.3% and 78.8%; 79.4% and 92.9%.

## Names (MiniLM and OpenAlex, 150 level)

- **Method:** qwen2.5 32B (`qwen2.5:32b-instruct-q4_K_M`) on its own ollama server, with one slot and context 4,096. The whole 20.8 GB model was on the GPU (100% in VRAM), under the GPU lease. Temperature 0, seed 0. Each place gets 30 passages, 15 nearest its mean and 15 random, and the model returns a name of at most five words and one sentence.
- **Cost:** 83 names in 110 s and 109 in 82 s. With the tests, 404 s and 321 s: 0.20 GPU-hours in all.

| Test | MiniLM (83 places) | OpenAlex (109 places) |
| --- | ---: | ---: |
| **Membership accuracy** (10 held-out passages from the place and 10 from other places, shuffled; the model sees only the name and sentence) | **77.6%** | **82.8%** |
| Floor: the same test with a random other place's name | 50.7% | 48.9% |
| Seeds: a second name from a disjoint passage set (B), on the same test | 76.3% | 82.8% |
| OpenAlex: name or sentence shares a content word with the majority **field** | | 11.9% |
| OpenAlex: same, with the majority **subfield** | | 41.3% |

- Names are 27 to 32 points above the floor, so they carry the place.
- A second, independent name does as well as the first. The names are stable to the passage sample, measured by function rather than by string equality.
- **The OpenAlex word-overlap check is crude.** Fields are broad ("Physical Sciences", "Social Sciences"), and a 150-level place name rarely repeats the field word. Subfield words appear in 41%. This is not the review's kNN label scorer: the code compares content words, which `l3places.openalex_agree` documents. Read it as a floor on agreement, not an accuracy.
- **Examples:**
  - MiniLM: "Baseball News and Ruminations", "Simplified Algebraic Expressions", "College Sports Updates", "Hearing Technology & Awareness".
  - OpenAlex: "COVID-19 Research Insights", "Ophthalmic Research Studies", "Radiological Imaging and Therapy", "Higher Education Reform Studies". One weak catch-all: "Diverse Academic Explorations".

## MONET (no text)

128 contact sheets, one per 150-level place. Each has 36 thumbnails from the 19.3M pool, drawn from the place's pool rows. Files: `gsv:/data2/latent-basemap-research/ruler-20261109/l/l3/monet/sheets/place-<id>.webp` and `sheets.json`. They are for the owner to look at. No names.

## Export for hunt-lab

`gsv:/data2/latent-basemap-research/ruler-20261109/l/l3/<space>/places.json` holds:
- per place: id, level, parent, name and sentence, row count, core centroid ids, mean position and 2nd to 98th percentile extent on the working build, and Q9 leaves (`[leaf id, rows]`, up to 5,000);
- MiniLM: 2,830 places (79 MB), names on the 83 at 150;
- OpenAlex: 1,791 places (0.6 MB), names on the 109 at 150, no leaves;
- MONET: 1,599 places (32 MB), no names.

Nothing in `~/code/latent-hunt-lab` or `/data2/hunt-lab` was changed.

## For G11

- Places as they stand are ready to hand to hunt-lab at the 150 level: named, tested (78 to 83% membership against a 49 to 51% floor), and more compact on the map than containers.
- At 2,048 they exist and are exported without names. Naming them costs about 2 GPU-hours.
